"""Hypothesis and Specification Tests Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.econometrics.regression import regression_model
from financetoolkit.econometrics.testing import (
    hypothesis_testing_model,
    specification_tests_model,
)
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class TestingEconometrics:
    """
    Hypothesis tests (two-sample t, F, likelihood ratio, Wald, Hausman-Wu) and specification tests (Breusch-Pagan, White, Durbin-Watson, VIF, Ramsey RESET, Chow).
    """

    def _fit_ols_result(
        self,
        dependent_ticker: str,
        independent_tickers: str | list[str],
        period: str | None,
        column: str,
        add_constant: bool,
        sample_tickers: list[str] | None = None,
    ) -> dict:
        """
        Shared helper for the hypothesis-testing methods below -- fits an OLS model
        via `regression_model.get_ols` and returns the raw (unrounded) regression
        result dict, rather than the rounded coefficient table `get_ols` returns,
        since the F-test, Wald test and Likelihood Ratio test all operate directly
        on the result dict's residuals/coefficients/covariance matrix.

        Nested models are compared on the same dates: `sample_tickers` (the tickers of
        both models) sets the dates the fit uses to those every one of them has, so a
        regressor with gaps in only the unrestricted model does not give the two fits
        different rows.
        """
        period = period if period else "daily"
        independent_tickers = (
            [independent_tickers]
            if isinstance(independent_tickers, str)
            else independent_tickers
        )
        returns = self._get_series_column(
            period,
            column,
            [dependent_ticker, *independent_tickers, *(sample_tickers or [])],
        )

        return regression_model.get_ols(
            returns[dependent_ticker],
            returns[independent_tickers],
            add_constant=add_constant,
        )

    @handle_errors
    def get_two_sample_t_test(
        self,
        period: str | None = None,
        column: str = "Return",
        equal_variance: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        method: Literal[
            "t_test",
            "mann_whitney",
            "wilcoxon_signed_rank",
            "kolmogorov_smirnov",
            "levene",
            "brown_forsythe",
            "bartlett",
        ] = "t_test",
    ) -> pd.DataFrame:
        """
        Calculate a two-sample t-test for every pair of tickers: whether their means (of the
        returns by default) differ by more than chance explains, or a nonparametric test of
        their distributions or a test of equal variances.

        A two-sample test asks whether two samples, such as the daily returns of two assets, could come from the same
        distribution, or whether they differ by more than chance explains. The tests differ in what they compare: the
        means, the whole distribution, the differences paired by date, or the variances, and in what they assume about
        the shape of the returns, where fat tails break the normality that the classical tests rest on.

        The Two-Sample t-Test compares the means of two samples. Student (1908) derived the t-distribution for a mean
        estimated from a small sample; its two-sample form tests the null hypothesis that two samples come from
        distributions with the same mean, against the two-sided alternative that the means differ. Applied to returns it
        answers whether one asset has had a genuinely different average return than another. Welch (1947) dropped the
        assumption that the two samples share the same variance, and Welch's t-test is the
        version used by default; Student's pooled t-test assumes equal variances.

        The formula for the Two-Sample t-Test in Welch's version divides the difference of the means by its standard
        error from each sample's own variance, with the Welch-Satterthwaite degrees of freedom:

        - t = (bar(x_a) - bar(x_b)) / sqrt(s_a^2 / n_a + s_b^2 / n_b)
        - DF = (s_a^2 / n_a + s_b^2 / n_b)^2 / ((s_a^2 / n_a)^2 / (n_a - 1) + (s_b^2 / n_b)^2 / (n_b - 1))

        Student's version pools the two variances into one:

        - s_p^2 = ((n_a - 1) * s_a^2 + (n_b - 1) * s_b^2) / (n_a + n_b - 2)
        - t = (bar(x_a) - bar(x_b)) / (s_p * sqrt(1 / n_a + 1 / n_b))
        - DF = n_a + n_b - 2

        Where $$bar(x_a)$$ and $$bar(x_b)$$ are the means, $$s_a^2$$ and $$s_b^2$$ the sample variances (with $$n - 1$$
        in the denominator) and $$n_a$$ and $$n_b$$ the sizes of the two samples. $$t$$ follows the t-distribution with
        DF degrees of freedom under the null.

        A positive t means the first sample has the higher mean, and the equal means null is rejected when the two-sided
        p-value is below the significance level. When returns are volatile compared with their mean, even large
        differences in average return need many observations to be significant, and returns that are correlated over
        time or with each other make the p-value too small. Student's version is slightly more powerful but only valid
        when the variances are truly equal, so Welch's version is the safer default.

        The Mann-Whitney U Test of Mann and Whitney (1947), equivalent to the Wilcoxon rank-sum test, compares the two
        samples through their ranks instead of their values. It tests the null hypothesis that the two samples come from
        the same distribution against the alternative that one tends to give larger values than the other. Using ranks
        makes it robust to outliers and fat tails, where the t-test loses power.

        The formula for the Mann-Whitney U Test ranks the two samples together, ties at their average rank, and counts
        how often a value of the first sample exceeds one of the second through the sum of its ranks $$R_a$$:

        - U = R_a - n_a * (n_a + 1) / 2

        The statistic is standardised with its mean and a variance corrected for ties, with a continuity correction of
        0.5 towards the mean:

        - sigma_U^2 = n_a * n_b / 12 * ((n + 1) - sum(t^3 - t) / (n * (n - 1)))
        - z_U = (U - n_a * n_b / 2 - 0.5 * sign(U - n_a * n_b / 2)) / sigma_U

        Where $$n_a$$ and $$n_b$$ are the sizes of the two samples, $$n = n_a + n_b$$ and t the size of every group of
        tied values. $$z_U$$ is standard normal under the null.

        A $$z_U$$ above zero means the first sample tends to the larger values, and the equal distributions null is
        rejected when the two-sided p-value is below the significance level. The test detects a shift in location, not a
        difference in spread, so two samples with the same median but different volatility can pass it. Read it next to
        the t-test: a difference in means that this test misses is usually one driven by a few extreme values, which
        ranks cannot see.

        The Wilcoxon Signed-Rank Test of Wilcoxon (1945) compares two samples paired by date, through the ranks of their
        differences. It tests the null hypothesis that the differences are distributed symmetrically around zero against
        the alternative that one sample tends to be larger on the same dates. Pairing removes what both samples share,
        such as a common market move, which makes it more powerful than an unpaired test for two correlated assets.

        The formula for the Wilcoxon Signed-Rank Test takes the differences $$d_t$$ on the dates both samples have, drops
        the zeros, ranks their absolute values and sums the ranks of the positive differences into $$W_pos$$:

        - d_t = a_t - b_t
        - W_pos = sum(Rank(abs(d_t)) * max(sign(d_t), 0))

        The statistic is standardised with its mean and a variance corrected for ties:

        - sigma_W^2 = m * (m + 1) * (2 * m + 1) / 24 - sum(t^3 - t) / 48
        - z_W = (W_pos - m * (m + 1) / 4) / sigma_W

        Where $$a_t$$ and $$b_t$$ are the two samples on date t, m the number of non-zero differences and t the size of
        every group of tied absolute differences. $$Rank(abs(d_t))$$ is the rank of $$abs(d_t)$$ among the non-zero
        differences, with ties at their average rank, and the sum runs over those differences. $$z_W$$ is standard
        normal under the null.

        A $$z_W$$ above zero means the first sample tends to be the larger on the paired dates, and the null that the
        paired differences are centred on zero is rejected when the two-sided p-value is below the significance level.
        The signed ranks of the paired differences limit the influence of a few large gaps to their rank. Many zero or
        tied differences leave fewer informative dates and lower the power of the test, so check how many dates were
        dropped.

        The Kolmogorov-Smirnov Test, in its two-sample form of Smirnov (1948), compares the whole distributions of two
        samples. It tests the null hypothesis that the two samples come from the same continuous distribution against the
        alternative that the distributions differ anywhere, in location, spread or shape.

        The formula for the Kolmogorov-Smirnov Test takes the largest gap between the empirical distribution functions of
        the two samples:

        - D = max(abs(F_a(x) - F_b(x)))

        Where $$F_a(x)$$ and $$F_b(x)$$ are the shares of each sample at or below x. D lies between 0 and 1: the larger
        the gap, the stronger the evidence that the distributions differ. Its p-value comes from the Kolmogorov
        distribution for $$n_a * n_b / (n_a + n_b)$$ observations, with $$n_a$$ and $$n_b$$ the sizes of the samples, and
        the null is rejected when it is below the significance level. The test is most sensitive near the middle of the
        distributions and has little power against differences in the tails.

        The Levene Test of Levene (1960) asks whether two samples are equally dispersed: the null hypothesis is equal
        variances, the alternative that one sample is more volatile than the other. It runs an analysis of variance on
        the absolute deviations from each sample's mean, which makes it less sensitive to non-normal data than the
        Bartlett Test.

        The formula for the Levene Test takes the absolute deviations $$z_{i,j}$$ of every value from the mean of its
        sample:

        - z_{i,j} = abs(x_{i,j} - bar(x_i))

        It then compares the means of these deviations between the samples with their spread within them:

        - W = (n - 2) * sum(i=1..2, n_i * (bar(z_i) - bar(z))^2) / sum((z_{i,j} - bar(z_i))^2)

        Where $$x_{i,j}$$ is value j of sample i, $$bar(x_i)$$ the mean of sample i, $$n_i$$ its size, $$n = n_1 + n_2$$,
        $$bar(z_i)$$ the mean of the deviations in sample i and $$bar(z)$$ their overall mean. W is $$F(1, n - 2)$$
        distributed under the null: equal variances are rejected when the p-value is below the significance level. With
        fat tails the mean is a poor centre, and the test then rejects equal variances too often; the Brown-Forsythe Test
        corrects this.

        The Brown-Forsythe Test of Brown and Forsythe (1974) is the Levene Test centred on the median instead of the
        mean. The median is a robust centre for skewed and fat-tailed data, which keeps the test close to its nominal
        size for returns.

        The formula for the Brown-Forsythe Test takes the absolute deviations $$z_{i,j}$$ of every value from the median
        of its sample:

        - z_{i,j} = abs(x_{i,j} - Median_i)

        It then compares the means of these deviations between the samples with their spread within them:

        - W = (n - 2) * sum(i=1..2, n_i * (bar(z_i) - bar(z))^2) / sum((z_{i,j} - bar(z_i))^2)

        Where $$x_{i,j}$$ is value j of sample i, $$Median_i$$ the median of sample i, $$n_i$$ its size,
        $$n = n_1 + n_2$$, $$bar(z_i)$$ the mean of the deviations in sample i and $$bar(z)$$ their overall mean. W is
        $$F(1, n - 2)$$ distributed under the null: equal variances are rejected when the p-value is below the
        significance level, with the larger standard deviation pointing to the more volatile sample.

        The Bartlett Test of Bartlett (1937) asks whether two samples have equal variances by comparing the log of the
        pooled variance with the logs of the separate ones, the likelihood ratio test of equal variances for normal
        data. It is the most powerful of the tests of equal variances when the data are normal.

        The formula for the Bartlett Test compares the pooled variance $$s_p^2$$ with the sample variances $$s_i^2$$,
        corrected by C for small samples:

        - C = 1 + (sum(i=1..2, 1 / (n_i - 1)) - 1 / (n - 2)) / 3
        - T = ((n - 2) * ln(s_p^2) - sum(i=1..2, (n_i - 1) * ln(s_i^2))) / C

        Where $$n_i$$ is the size of sample i and $$n = n_1 + n_2$$. T is chi-squared distributed with 1 degree of freedom
        under the null: equal variances are rejected when the p-value is below the significance level. It assumes normal
        data and rejects far too often for fat-tailed returns, where the Levene Test or the Brown-Forsythe Test is the
        safer choice.

        For more information about the methods, see the following papers:

        - Two-Sample t-Test: Student (1908). "The Probable Error of a Mean." Biometrika, 6(1), 1-25.
        - Two-Sample t-Test: Welch, B.L. (1947). "The Generalization of 'Student's' Problem when Several
        Different Population Variances are Involved." Biometrika, 34(1/2), 28-35.
        - Mann-Whitney U Test: Mann, H.B. and Whitney, D.R. (1947). "On a Test of Whether One of Two Random
        Variables is Stochastically Larger than the Other." Annals of Mathematical Statistics, 18(1), 50-60.
        - Wilcoxon Signed-Rank Test: Wilcoxon, F. (1945). "Individual Comparisons by Ranking Methods." Biometrics
        Bulletin, 1(6), 80-83.
        - Kolmogorov-Smirnov Test: Smirnov, N. (1948). "Table for Estimating the Goodness of Fit of Empirical
        Distributions." Annals of Mathematical Statistics, 19(2), 279-281.
        - Levene Test: Levene, H. (1960). "Robust Tests for Equality of Variances." In Contributions to
        Probability and Statistics, Stanford University Press, 278-292.
        - Brown-Forsythe Test: Brown, M.B. and Forsythe, A.B. (1974). "Robust Tests for the Equality of Variances."
        Journal of the American Statistical Association, 69(346), 364-367.
        - Bartlett Test: Bartlett, M.S. (1937). "Properties of Sufficiency and Statistical Tests."
        Proceedings of the Royal Society A, 160(901), 268-282.

        Also known as:
        - Two-Sample t-Test: independent samples t-test, Welch's t-test, Student's t-test, unequal variances t-test
        - Mann-Whitney U Test: Mann-Whitney test, Wilcoxon rank-sum test, U test
        - Wilcoxon Signed-Rank Test: signed-rank test, paired Wilcoxon test
        - Kolmogorov-Smirnov Test: KS test, two-sample Kolmogorov-Smirnov test, Smirnov test
        - Levene Test: Levene's test
        - Brown-Forsythe Test: median Levene test, Brown-Forsythe test of equal variances
        - Bartlett Test: Bartlett's test

        Referenced against:
        - statsmodels, ttest_ind (Two-Sample t-Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.weightstats.ttest_ind.html
        - scipy, ttest_ind (Two-Sample t-Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html
        - scipy, mannwhitneyu (Mann-Whitney U Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html
        - scipy, wilcoxon (Wilcoxon Signed-Rank Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
        - scipy, ks_2samp (Kolmogorov-Smirnov Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
        - scipy, levene (Levene Test, Brown-Forsythe Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levene.html
        - scipy, bartlett (Bartlett Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bartlett.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to compare. Defaults to "Return".
            equal_variance (bool, optional): Whether to assume the two samples share a common
            variance (Student's pooled t-test) instead of Welch's (unequal-variance) t-test.
            Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The test. Options are: "t_test" (Two-Sample t-Test, Welch's or
            Student's), "mann_whitney" (Mann-Whitney U Test), "wilcoxon_signed_rank" (Wilcoxon
            Signed-Rank Test, paired by date), "kolmogorov_smirnov" (Kolmogorov-Smirnov Test),
            "levene" (Levene Test), "brown_forsythe" (Brown-Forsythe Test), "bartlett" (Bartlett
            Test). Defaults to "t_test".

        Returns:
            pd.DataFrame: One row per unordered `(Ticker A, Ticker B)` pair, with the t-statistic,
            degrees of freedom, its p-value, and the two sample means; for the nonparametric
            tests the statistic, its p-value and the two medians; for the tests of equal
            variances the statistic, its p-value and the two standard deviations.

        Notes:
        - The tests compare `column` (Return by default) of every pair of tickers. The Two-Sample
        t-Test is Welch's version by default and Student's pooled version with `equal_variance`.
        - The two return series are compared as independent samples (not paired by date) -- if a date-by-date, paired
        comparison is needed instead, take the difference of the two return series and run a one-sample test on it. The
        Wilcoxon Signed-Rank Test is the exception: it pairs the two series on the dates both have.
        - The Mann-Whitney U Test and the Wilcoxon Signed-Rank Test take their two-sided p-values from
        the normal approximation, and the Kolmogorov-Smirnov Test from the Kolmogorov distribution
        for $$n_a * n_b / (n_a + n_b)$$ observations, rounded to a whole number.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MSFT", "ORCL", "SAP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_two_sample_t_test()
        ```

        Which returns:

        |      |      |   t-Statistic |   Degrees of Freedom |   P-Value |   Mean A |   Mean B |
        |:-----|:-----|--------------:|---------------------:|----------:|---------:|---------:|
        | MSFT | ORCL |       -0.5252 |              2176.18 |    0.5995 |   0.0008 |   0.0012 |
        | MSFT | SAP  |        0.141  |              2504.08 |    0.8879 |   0.0008 |   0.0007 |
        | ORCL | SAP  |        0.6315 |              2210.58 |    0.5278 |   0.0012 |   0.0007 |
        """
        check_option("method", method, hypothesis_testing_model.TWO_SAMPLE_METHODS)

        period = period if period else "daily"
        returns = self._get_series_column(period, column)

        rows = {}
        for ticker_a, ticker_b in self._all_unordered_pairs(
            include_benchmark=include_benchmark
        ):
            if method == "t_test":
                rows[ticker_a, ticker_b] = (
                    hypothesis_testing_model.get_two_sample_t_test(
                        returns[ticker_a],
                        returns[ticker_b],
                        equal_variance=equal_variance,
                    )
                )
            elif method in ("levene", "brown_forsythe", "bartlett"):
                rows[ticker_a, ticker_b] = (
                    hypothesis_testing_model.get_two_sample_dispersion_test(
                        returns[ticker_a], returns[ticker_b], method=method
                    )
                )
            else:
                rows[ticker_a, ticker_b] = (
                    hypothesis_testing_model.get_two_sample_location_test(
                        returns[ticker_a], returns[ticker_b], method=method
                    )
                )

        # Transposing rows that mix numbers and a boolean leaves object columns, which
        # pandas does not round, so the numeric columns are restored first.
        result = pd.DataFrame(rows).T.infer_objects()
        result.index = result.index.set_names(["Ticker A", "Ticker B"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_f_test(
        self,
        dependent_ticker: str,
        restricted_independent_tickers: str | list[str],
        unrestricted_independent_tickers: str | list[str],
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a nested-model F-test: whether extra tickers jointly improve the fit of a
        regression of the dependent ticker on a smaller set of tickers.

        The nested-model F-test asks whether extra regressors jointly improve the fit of a regression: the null
        hypothesis is that the coefficients of the q extra regressors are all zero, so adding them does not explain
        the dependent variable any better, the alternative that at least one is not. It compares two regressions, a
        restricted one on a smaller set of regressors and an unrestricted one that adds the extra regressors, by how
        much the Residual Sum of Squares (RSS) drops when they are added.

        The formula for the F-test is as follows:

        - F = ((RSS_restricted - RSS_unrestricted) / q) / (RSS_unrestricted / (n - k_unrestricted))
        - q = k_unrestricted - k_restricted

        Where q is the number of added regressors, n the number of observations and $$k_unrestricted$$ and
        $$k_restricted$$ the numbers of parameters of the two models. Under the null, F follows an
        $$F(q, n - k_unrestricted)$$ distribution.

        A low p-value means the extra regressors meaningfully improve the fit as a group, even when none of them is
        significant individually.

        Also known as: nested F-test, partial F-test.

        Referenced against:
        - statsmodels, RegressionResults.compare_f_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html

        Args:
            dependent_ticker (str): The dependent (predicted) asset.
            restricted_independent_tickers (str | list[str]): The independent asset(s) in the
            restricted (smaller) model.
            unrestricted_independent_tickers (str | list[str]): The independent asset(s) in the
            unrestricted (larger) model -- must be a superset of `restricted_independent_tickers`.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in both models. Defaults
            to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The F-statistic, its numerator/denominator degrees of freedom, its p-value,
            and whether the added regressors are jointly significant at the 5% level.

        Notes:
        - Both models are OLS regressions of the dependent ticker's column (Return by default), with a constant when
          one is added; the restricted model uses `restricted_independent_tickers`.
        - Related measures: `get_likelihood_ratio_test`, `get_wald_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_f_test(
            "AAPL", "MSFT", ["MSFT", "Benchmark"], period="weekly"
        )
        ```

        Which returns:

        |                          |       0 |
        |:-------------------------|--------:|
        | F-Statistic              | 104.748 |
        | Df Numerator             |   1     |
        | Df Denominator           | 257     |
        | P-Value                  |   0     |
        | Reject Restrictions (5%) |   1     |
        """
        # Both models are fitted on the dates every ticker of either model has.
        sample_tickers = [
            ticker
            for tickers in (
                restricted_independent_tickers,
                unrestricted_independent_tickers,
            )
            for ticker in ([tickers] if isinstance(tickers, str) else tickers)
        ]
        restricted_result = self._fit_ols_result(
            dependent_ticker,
            restricted_independent_tickers,
            period=period,
            column=column,
            add_constant=add_constant,
            sample_tickers=sample_tickers,
        )
        unrestricted_result = self._fit_ols_result(
            dependent_ticker,
            unrestricted_independent_tickers,
            period=period,
            column=column,
            add_constant=add_constant,
            sample_tickers=sample_tickers,
        )

        result = hypothesis_testing_model.get_f_test(
            restricted_result, unrestricted_result
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_likelihood_ratio_test(
        self,
        dependent_ticker: str,
        restricted_independent_tickers: str | list[str],
        unrestricted_independent_tickers: str | list[str],
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a nested-model Likelihood Ratio (LR) test: whether extra tickers jointly raise
        the likelihood of a regression of the dependent ticker on a smaller set of tickers.

        The nested-model Likelihood Ratio (LR) test asks whether extra regressors jointly raise the likelihood of a
        regression: the null hypothesis is that the coefficients of the q extra regressors are all zero, the
        alternative that at least one is not. It is the Maximum Likelihood analogue of the nested F-test. Instead of
        an F-statistic, a restricted and an unrestricted model are compared through the ratio of their likelihoods,
        which for linear models with normal errors reduces to a function of the two Residual Sums of Squares (RSS).

        The formula for the Likelihood Ratio test is as follows:

        - LR = -2 * (ln(L_restricted) - ln(L_unrestricted))
        - LR = n * ln(RSS_restricted / RSS_unrestricted)

        Where L is the likelihood of each model and n the number of observations. Both models are OLS regressions, so
        the two lines are equal. Under the null the statistic is asymptotically chi-squared distributed with q degrees
        of freedom (Wilks, 1938).

        A low p-value means the extra regressors meaningfully improve the model. Where the F-test is exact in small
        samples under the classical assumptions, the LR test relies on a large-sample approximation: both agree for
        long return histories and can differ somewhat for short ones.

        For more information about the method, see the following paper:

        - Wilks, S.S. (1938). "The Large-Sample Distribution of the Likelihood Ratio for
        Testing Composite Hypotheses." Annals of Mathematical Statistics, 9(1), 60-62.

        Also known as: LR test, Wilks' likelihood ratio test.

        Referenced against:
        - statsmodels, RegressionResults.compare_lr_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_lr_test.html

        Args:
            dependent_ticker (str): The dependent (predicted) asset.
            restricted_independent_tickers (str | list[str]): The independent asset(s) in the
            restricted (smaller) model.
            unrestricted_independent_tickers (str | list[str]): The independent asset(s) in the
            unrestricted (larger) model -- must be a superset of `restricted_independent_tickers`.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in both models. Defaults
            to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The LR statistic, its degrees of freedom, its p-value, and whether the added
            regressors are jointly significant at the 5% level.

        Notes:
        - Both models are OLS regressions of the dependent ticker's column (Return by default), with a constant when
          one is added.
        - Related measures: `get_f_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_likelihood_ratio_test(
            "AAPL", "MSFT", ["MSFT", "Benchmark"], period="weekly"
        )
        ```

        Which returns:

        |                          |       0 |
        |:-------------------------|--------:|
        | LR Statistic             | 88.8863 |
        | Degrees of Freedom       |  1      |
        | P-Value                  |  0      |
        | Reject Restrictions (5%) |  1      |
        """
        # Both models are fitted on the dates every ticker of either model has.
        sample_tickers = [
            ticker
            for tickers in (
                restricted_independent_tickers,
                unrestricted_independent_tickers,
            )
            for ticker in ([tickers] if isinstance(tickers, str) else tickers)
        ]
        restricted_result = self._fit_ols_result(
            dependent_ticker,
            restricted_independent_tickers,
            period=period,
            column=column,
            add_constant=add_constant,
            sample_tickers=sample_tickers,
        )
        unrestricted_result = self._fit_ols_result(
            dependent_ticker,
            unrestricted_independent_tickers,
            period=period,
            column=column,
            add_constant=add_constant,
            sample_tickers=sample_tickers,
        )

        result = hypothesis_testing_model.get_likelihood_ratio_test(
            restricted_result, unrestricted_result
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_wald_test(
        self,
        restriction_matrix: pd.DataFrame | np.ndarray | list[list[float]],
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        restriction_values: pd.Series | np.ndarray | list[float] | None = None,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a Wald test: whether the coefficients of a regression of the dependent ticker
        on the independent tickers satisfy a set of linear restrictions, such as a beta of 1.

        The Wald test asks whether the coefficients of a regression satisfy a set of linear restrictions: the null
        hypothesis is $$R * beta = r$$, where R encodes q linear restrictions on the coefficients and r holds their
        hypothesised values (zero by default), the alternative that at least one restriction fails. This generalises
        the t-test reported for each coefficient to combinations of coefficients, for example that two coefficients
        are jointly zero, that a coefficient equals a specific value (such as a beta of exactly 1), or that two
        tickers have the same coefficient. It needs only the one unrestricted regression.

        The formula for the Wald test is as follows:

        - W = D' * (R * cov(hat(beta)) * R')^(-1) * D
        - D = R * hat(beta) - r
        - F = W / q
        - cov(hat(beta)) = hat(sigma)^2 * (X' * X)^(-1)

        Where $$hat(beta)$$ are the OLS coefficients, X the regressors, $$hat(sigma)^2$$ the residual variance and
        $$cov(hat(beta))$$ the classical covariance. W is asymptotically chi-squared distributed with q degrees of
        freedom, and $$F = W / q$$ is reported alongside it for small samples, F-distributed with q and $$n - k$$ degrees
        of freedom over n observations and k coefficients. For a single restriction F equals the squared t-statistic of
        that coefficient.

        A low p-value means the data reject the restrictions.

        For more information about the method, see the following paper:

        - Wald, A. (1943). "Tests of Statistical Hypotheses Concerning Several Parameters When
        the Number of Observations is Large." Transactions of the American Mathematical
        Society, 54(3), 426-482.

        Also known as: Wald chi-squared test.

        Referenced against:
        - statsmodels, RegressionResults.wald_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.wald_test.html

        Args:
            restriction_matrix (pd.DataFrame | np.ndarray | list[list[float]]): The `(q, k)`
            restriction matrix `R`, one row per restriction, one column per coefficient in the
            same order as `add_constant` (if True, "Intercept" first) followed by the
            independent ticker(s), e.g. [[0, 1, 0], [0, 0, 1]].
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s), in the order the restriction matrix's columns
            (after "Intercept", if `add_constant`) refer to them. Defaults to None,
            meaning every other ticker in the Toolkit instance besides
            `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            restriction_values (pd.Series | np.ndarray | list[float] | None, optional): The
            length-`q` vector of hypothesized values. Defaults to None, i.e. all restrictions
            equal zero.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Wald (chi-squared) statistic and its p-value, the small-sample F-statistic
            and its p-value, the number of restrictions, and whether they are rejected at the 5% level.

        Notes:
        - The regression is the OLS regression of the dependent ticker's column (Return by default), with a constant
          when one is added. R is `restriction_matrix` and r `restriction_values`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # H0: the coefficients on both MSFT and Benchmark are jointly zero.
        toolkit.econometrics.get_wald_test(
            restriction_matrix=[[0, 1, 0], [0, 0, 1]],
            independent_tickers=["MSFT", "Benchmark"],
            period="weekly",
        )
        ```

        Which returns:

        |                          |       0 |
        |:-------------------------|--------:|
        | Wald Statistic (Chi2)    | 269.191 |
        | Chi2 P-Value             |   0     |
        | F-Statistic              | 134.595 |
        | F P-Value                |   0     |
        | Restrictions (q)         |   2     |
        | Reject Restrictions (5%) |   1     |
        """
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )

        result = self._fit_ols_result(
            dependent_ticker,
            independent_tickers,
            period=period,
            column=column,
            add_constant=add_constant,
        )

        restriction_matrix_values = (
            restriction_matrix.to_numpy()
            if isinstance(restriction_matrix, pd.DataFrame)
            else np.asarray(restriction_matrix)
        )
        restriction_values_array = (
            restriction_values.to_numpy()
            if isinstance(restriction_values, pd.Series)
            else restriction_values
        )

        wald_result = hypothesis_testing_model.get_wald_test(
            result, restriction_matrix_values, restriction_values_array
        )

        return apply_rounding(
            wald_result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_hausman_wu_test(
        self,
        dependent_ticker: str,
        suspect_ticker: str,
        instrument_tickers: str | list[str],
        other_independent_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a regression-based Hausman-Wu test: whether a ticker is endogenous in a
        regression of the dependent ticker, correlated with its error term, so that OLS is biased
        and an instrumental-variables fit is needed.

        The regression-based Hausman-Wu test asks whether a regressor is endogenous: the null hypothesis is that it is
        uncorrelated with the error term (exogenous), the alternative that it is correlated with it. OLS requires
        every regressor to be uncorrelated with the error term. When that fails, for example because of an omitted
        common driver, reverse causality or measurement error, OLS is biased and an instrumental-variables approach
        such as Two-Stage Least Squares is needed. This test checks whether that is the case before committing to a
        full instrumental-variables fit.

        The test uses two auxiliary OLS regressions. The first regresses the suspect regressor on the instruments (and
        the other regressors, if given) and keeps the residuals: the part of the suspect regressor that the
        instruments do not explain. The second regresses the dependent variable on the suspect regressor, those
        residuals and the other regressors, and tests whether the coefficient on the residuals is zero. If the suspect
        regressor is exogenous the residuals add no information, so their coefficient should be statistically zero.

        The formula for the Hausman-Wu test is as follows:

        - X_t = pi_0 + pi' * Z_t + delta' * W_t + v_t
        - y_t = beta_0 + beta_1 * X_t + rho * hat(v_t) + gamma' * W_t + epsilon_t
        - t = hat(rho) / SE(hat(rho))

        Where X is the suspect regressor, Z the instruments, W the other regressors, $$hat(v_t)$$ the residuals of the
        first stage and y the dependent variable. t uses the classical OLS standard error and a Student-t distribution
        with $$n - k$$ degrees of freedom over n observations and k coefficients.

        Endogeneity is flagged when the p-value is below 0.05: the OLS estimate is then unreliable. The test is only
        as good as the instruments: they must be correlated with the suspect regressor but not with the error term.

        Durbin (1954) first compared an instrumental-variables slope with the OLS slope, Wu (1973) turned the
        comparison into tests of independence between regressor and error, and Hausman (1978) showed the same
        comparison can be run as this added-residual regression. The t-statistic on $$hat(v_t)$$ is the whole test: under
        exogeneity the OLS and Two-Stage Least Squares slopes estimate the same thing and the residuals carry nothing,
        while a significant rho says the two slopes differ and Two-Stage Least Squares is the one to trust. The sign
        of rho shows the direction of the problem: a positive rho means the part of the suspect ticker that the
        instruments miss moves with the dependent ticker beyond the slope, so OLS overstates $$beta_1$$.

        A non-rejection is not proof of exogeneity. With weak instruments, ones that explain little of the suspect
        ticker, $$hat(v_t)$$ is almost the suspect ticker itself, the test has little power and Two-Stage Least Squares
        itself is unreliable (Staiger and Stock, 1997), so it pays to check that the instruments clearly explain the
        suspect ticker in the first stage. A rejection, in turn, can come from invalid instruments rather than an
        endogenous regressor, as the test takes the instruments' exogeneity for granted: a peer that reacts to the
        same news as the dependent ticker fails that requirement. With several instruments the test does not check
        whether they agree with each other.

        For more information about the method, see the following papers:

        - Durbin, J. (1954). "Errors in Variables." Review of the International Statistical Institute,
          22(1/3), 23-32.
        - Staiger, D. and Stock, J.H. (1997). "Instrumental Variables Regression with Weak Instruments."
          Econometrica, 65(3), 557-586.

        - Wu, D-M. (1973). "Alternative Tests of Independence Between Stochastic Regressors
        and Disturbances." Econometrica, 41(4), 733-750.
        - Hausman, J.A. (1978). "Specification Tests in Econometrics." Econometrica, 46(6),
        1251-1271.

        Also known as: Durbin-Wu-Hausman test, DWH test, regression test for endogeneity.

        Shares similar logic:
        - linearmodels, IVResults.wu_hausman: https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.results.IVResults.wu_hausman.html

        Args:
            dependent_ticker (str): The dependent (predicted) asset.
            suspect_ticker (str): The (possibly endogenous) asset being tested.
            instrument_tickers (str | list[str]): One or more instrument asset(s) for
            `suspect_ticker` -- assets correlated with `suspect_ticker` but assumed uncorrelated
            with `dependent_ticker`'s error term.
            other_independent_tickers (str | list[str] | None, optional): Any other (assumed
            exogenous) independent asset(s) to include. Defaults to None.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The coefficient on the first-stage residuals, its t-statistic and p-value, and
            whether `suspect_ticker` is flagged as endogenous at the 5% level.

        Notes:
        - X is `suspect_ticker`, Z the instrument tickers, W `other_independent_tickers` and y `dependent_ticker`, all the
          tickers' column (Return by default); the first stage has a constant.
        - Related measures: `get_iv_2sls`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SMCI", "NVDA", "TSM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_hausman_wu_test(
            dependent_ticker="SMCI", suspect_ticker="NVDA", instrument_tickers="TSM"
        )
        ```

        Which returns:

        |                    |    Value |
        |:-------------------|---------:|
        | V-Hat Coefficient  |  -0.4013 |
        | Degrees of Freedom | 246      |
        | P-Value            |   0.0204 |
        | Endogenous (5%)    |   1      |
        """
        period = period if period else "daily"
        instrument_tickers = (
            [instrument_tickers]
            if isinstance(instrument_tickers, str)
            else instrument_tickers
        )
        other_independent_tickers = (
            [other_independent_tickers]
            if isinstance(other_independent_tickers, str)
            else other_independent_tickers
        )

        returns = self._get_series_column(
            period,
            column,
            [
                dependent_ticker,
                suspect_ticker,
                *instrument_tickers,
                *(other_independent_tickers or []),
            ],
        )

        result = hypothesis_testing_model.get_hausman_wu_test(
            returns[dependent_ticker],
            returns[suspect_ticker],
            returns[instrument_tickers],
            (
                returns[other_independent_tickers]
                if other_independent_tickers is not None
                else None
            ),
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    def _get_ols_result(
        self,
        dependent_ticker: str,
        independent_tickers: str | list[str],
        period: str | None,
        column: str,
        add_constant: bool,
    ) -> dict:
        """
        Shared helper that fits the OLS regression of `dependent_ticker` on
        `independent_tickers` used internally by every post-estimation diagnostic
        below (`get_heteroskedasticity_test`, `get_durbin_watson_test`,
        `get_ramsey_reset_test`, `get_chow_test`) -- each of these tests operates on
        an already-fitted regression result dict (see `specification_tests_model`),
        so the controller's job is simply to assemble that same fit `get_ols` itself
        produces before handing it off to the requested diagnostic.
        """
        period = period if period else "daily"
        independent_tickers = (
            [independent_tickers]
            if isinstance(independent_tickers, str)
            else independent_tickers
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        return regression_model.get_ols(
            returns[dependent_ticker],
            returns[independent_tickers],
            add_constant=add_constant,
        )

    @handle_errors
    def get_heteroskedasticity_test(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        method: Literal["breusch_pagan", "white", "goldfeld_quandt"] = "breusch_pagan",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a test for heteroskedasticity: whether the residual variance of a regression of
        the dependent ticker on the independent tickers moves with them or changes over time, with
        the Breusch-Pagan test, White's test or the Goldfeld-Quandt test.

        The Breusch-Pagan test, White's test and the Goldfeld-Quandt test are tests for heteroskedasticity: they ask
        whether the residual variance of a regression is constant (homoskedasticity), the null hypothesis, or moves with
        the regressors or over time, the alternative. OLS standard errors assume that the residual variance is constant.
        When it is not, the coefficients stay unbiased, but the standard errors, t-statistics and p-values of the
        regression are unreliable. In returns it can move: errors grow when the market moves more, and volatility
        clusters in turbulent periods. A rejection calls for a robust (heteroskedasticity-consistent) covariance or
        weighted least squares.

        The Breusch-Pagan Test of Breusch and Pagan (1979) regresses the squared residuals on the regressors and asks
        whether they explain any of the residual variance. Koenker (1981) studentized the statistic, so that it no longer
        assumes normally distributed errors, which matters for fat-tailed returns; that form is the one used here.

        The formula for the Breusch-Pagan Test regresses the squared OLS residuals $$e_t^2$$ on the regressors $$x_t$$ by
        OLS:

        - e_t^2 = a_0 + a' * x_t + v_t

        The statistic is the number of observations times the R-squared of that auxiliary regression:

        - LM = n * R_aux^2

        Where $$e_t$$ are the residuals of the regression, $$x_t$$ the regressors, $$a_0$$ and a the coefficients and
        $$v_t$$ the error of the auxiliary regression, n the number of observations and $$R_aux^2$$ its R-squared. LM is
        asymptotically chi-squared with $$k - 1$$ degrees of freedom under the null, with k the number of parameters of
        the auxiliary regression: homoskedasticity is rejected when the p-value is below the significance level, the
        larger LM the more of the residual variance the regressors explain. It only detects a variance that moves linearly
        with the regressors.

        The White Test of White (1980) generalises the Breusch-Pagan Test: its auxiliary regression adds the squares and
        cross-products of the regressors, so it also detects a residual variance that moves non-linearly with them,
        without specifying the form of the heteroskedasticity. White introduced it together with the
        heteroskedasticity-consistent covariance that corrects for it.

        The formula for the White Test regresses the squared OLS residuals on the regressors, their squares and their
        cross-products by OLS:

        - e_t^2 = a_0 + sum(a_i * x_{i,t}) + sum(b_i * x_{i,t}^2) + sum(c_{i,j} * x_{i,t} * x_{j,t}) + v_t

        The statistic is the number of observations times the R-squared of that auxiliary regression:

        - LM = n * R_aux^2

        Where $$e_t$$ are the residuals of the regression, $$x_{i,t}$$ regressor i, $$a_i$$, $$b_i$$ and $$c_{i,j}$$ the
        coefficients (the cross-products over $$i < j$$), $$v_t$$ the error of the auxiliary regression, n the number of
        observations and $$R_aux^2$$ its R-squared. LM is chi-squared with as many degrees of freedom as the auxiliary
        regression has terms besides $$a_0$$: homoskedasticity is rejected when the p-value is below the significance
        level. It makes fewer assumptions than the Breusch-Pagan Test, at the cost of power with many regressors, as the
        number of auxiliary terms grows quadratically; a rejection can also come from a misspecified mean instead of
        heteroskedasticity.

        The Goldfeld-Quandt Test of Goldfeld and Quandt (1965) splits the sample in time: it fits the regression
        separately on the first and on the second half and compares their residual variances, so it detects a variance
        that rose or fell over the sample, a calmer or a more turbulent period.

        The formula for the Goldfeld-Quandt Test splits the n observations into a first part of $$n_1$$ and a second part
        of $$n_2$$:

        - n_1 = floor(n / 2)
        - n_2 = n - n_1

        It fits the regression on each part by OLS and takes the ratio of their residual variances:

        - F = (SSR_2 / (n_2 - k)) / (SSR_1 / (n_1 - k))

        Where $$SSR_1$$ and $$SSR_2$$ are the residual sums of squares of the two fits and k the number of parameters. F
        is F-distributed with $$n_2 - k$$ and $$n_1 - k$$ degrees of freedom under the null: homoskedasticity is rejected
        when the two-sided p-value, twice the smaller tail probability, is below the significance level. F above 1 means
        the second half was more volatile, below 1 the first. It only detects a variance that differs between the two
        halves, and a change in the coefficients between them also moves it.

        For more information about the methods, see the following papers:

        - Breusch-Pagan Test: Breusch, T.S., & Pagan, A.R. (1979). "A Simple Test for Heteroscedasticity and
        Random Coefficient Variation." Econometrica, 47(5), 1287-1294.
        - Breusch-Pagan Test: Koenker, R. (1981). "A Note on Studentizing a Test for Heteroscedasticity."
        Journal of Econometrics, 17(1), 107-112.
        - White Test: White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator and a
        Direct Test for Heteroskedasticity." Econometrica, 48(4), 817-838.
        - Goldfeld-Quandt Test: Goldfeld, S.M. and Quandt, R.E. (1965). "Some Tests for Homoscedasticity." Journal of
        the American Statistical Association, 60(310), 539-547.

        Also known as:
        - Breusch-Pagan Test: BP test, Breusch-Pagan-Godfrey test, Koenker test, studentized Breusch-Pagan test
        - White Test: White's test, White's general test
        - Goldfeld-Quandt Test: GQ test, split-sample variance test

        Referenced against:
        - statsmodels, het_breuschpagan (Breusch-Pagan Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_breuschpagan.html
        - statsmodels, het_white (White Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_white.html
        - statsmodels, het_goldfeldquandt (Goldfeld-Quandt Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_goldfeldquandt.html

        Args:
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in the underlying
            regression. Defaults to True.
            method (str, optional): The test. Options are: "breusch_pagan" (Breusch-Pagan Test, in
            Koenker's studentized form), "white" (White Test), "goldfeld_quandt" (Goldfeld-Quandt
            Test). Defaults to "breusch_pagan".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The statistic ("Breusch-Pagan Statistic", "White Statistic" or
            "Goldfeld-Quandt F-Statistic"), its p-value, and whether homoskedasticity is rejected at
            the 5% level.

        Notes:
        - The regression is that of the dependent ticker's `column` (Return by default) on the
        independent tickers' `column`, with a constant unless `add_constant` is False. The auxiliary
        regressions always include a constant.
        - The Goldfeld-Quandt Test splits the sample into two halves without dropping central
        observations, and its p-value is two-sided.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CAT", "DE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        # CAT (the first ticker) is dependent; DE is independent
        toolkit.econometrics.get_heteroskedasticity_test()
        ```

        Which returns:

        |                              |   Value |
        |:-----------------------------|--------:|
        | Breusch-Pagan Statistic      |  0.0129 |
        | P-Value                      |  0.9096 |
        | Reject Homoskedasticity (5%) |  0      |
        """
        check_option("method", method, ("breusch_pagan", "white", "goldfeld_quandt"))

        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )

        result = self._get_ols_result(
            dependent_ticker, independent_tickers, period, column, add_constant
        )

        if method == "white":
            test_result = specification_tests_model.get_white_test(result)
        elif method == "goldfeld_quandt":
            test_result = specification_tests_model.get_goldfeld_quandt_test(result)
        else:
            test_result = specification_tests_model.get_breusch_pagan_test(result)

        return apply_rounding(
            test_result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_durbin_watson_test(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        method: Literal["durbin_watson", "breusch_godfrey"] = "durbin_watson",
        lags: int = 1,
    ) -> pd.Series:
        """
        Calculate the Durbin-Watson statistic: whether consecutive residuals of a regression of
        the dependent ticker on the independent tickers are correlated (first-order
        autocorrelation), or the Breusch-Godfrey test of autocorrelation up to a number of
        lags.

        The Durbin-Watson statistic and the Breusch-Godfrey test are tests of autocorrelation: they ask whether the
        residuals of a regression are uncorrelated over time, the null hypothesis, or correlated with their own past,
        the alternative. OLS standard errors assume that the residuals of consecutive periods are uncorrelated. When
        they are autocorrelated, the coefficients stay unbiased but the standard errors are unreliable, and positive
        autocorrelation in the residuals can signal an omitted trend or lagged effect. A rejection calls for a HAC
        (heteroskedasticity and autocorrelation consistent) covariance or generalised least squares with autocorrelated
        errors.

        The Durbin-Watson Test of Durbin and Watson (1950, 1951) is the classical test of first-order autocorrelation in
        the residuals of a regression: it compares each residual with the one before it.

        The formula for the Durbin-Watson Test divides the sum of the squared changes of the residuals by the sum of the
        squared residuals:

        - DW = sum(t=2..n, (e_t - e(t-1))^2) / sum(t=1..n, e_t^2)

        Where $$e_t$$ are the OLS residuals and n the number of observations. DW lies between 0 and 4 and is close to
        $$2 * (1 - r)$$, with r the first-order autocorrelation of the residuals: a value near 2 means no first-order
        autocorrelation, values below 2 point to positive autocorrelation (consecutive residuals tend to share the same
        sign) and values above 2 to negative autocorrelation (residuals tend to alternate in sign). Its exact distribution
        depends on the regressors, so Durbin and Watson (1951) tabulated a lower and an upper bound of its critical
        values: below the lower bound positive autocorrelation is significant, above the upper bound it is not, and in
        between the test is inconclusive. It only looks at the first lag, has no exact p-value and is biased towards 2,
        and therefore invalid, when the regressors include lagged values of the dependent series.

        The Breusch-Godfrey Test of Breusch (1978) and Godfrey (1978) is a Lagrange multiplier test of autocorrelation up
        to any number of lags p, which stays valid when the regressors include lagged values of the dependent series. It
        regresses the residuals on the original regressors and their own lags and asks whether the lags explain them.

        The formula for the Breusch-Godfrey Test regresses the OLS residuals on the regressors and p lagged residuals,
        with the residuals before the sample set to 0:

        - e_t = x_t' * a + sum(j=1..p, rho_j * e(t-j)) + v_t

        The LM statistic is the number of observations times the R-squared of this auxiliary regression:

        - R^2 = 1 - SSR / sum((e_t - bar(e))^2)
        - LM = n * R^2

        Its F form compares the fit with and without the lagged residuals:

        - F = ((SSR_0 - SSR) / p) / (SSR / (n - k - p))

        Where $$e_t$$ are the residuals of the regression, $$x_t$$ the regressors, a and $$rho_j$$ the coefficients and
        $$v_t$$ the error of the auxiliary regression, SSR its residual sum of squares, $$SSR_0$$ that of the fit without
        the lags (the sum of $$e_t^2$$ when the regression has a constant), n the number of observations and k the number
        of regressors. LM is chi-squared with p degrees of freedom and F is $$F(p, n - k - p)$$ distributed under the
        null: no autocorrelation is rejected when the p-value is below the significance level. The test says that the
        residuals are autocorrelated, not at which lag; with too few lags it misses autocorrelation at longer lags, and
        too many lags cost power.

        For more information about the methods, see the following papers:

        - Durbin-Watson Test: Durbin, J., & Watson, G.S. (1950). "Testing for Serial Correlation in Least Squares
        Regression I." Biometrika, 37(3/4), 409-428.
        - Durbin-Watson Test: Durbin, J. and Watson, G.S. (1951). "Testing for Serial Correlation in Least Squares
        Regression II." Biometrika, 38(1/2), 159-177.
        - Breusch-Godfrey Test: Breusch, T.S. (1978). "Testing for Autocorrelation in Dynamic Linear Models."
        Australian Economic Papers, 17(31), 334-355.
        - Breusch-Godfrey Test: Godfrey, L.G. (1978). "Testing Against General Autoregressive and Moving Average
        Error Models when the Regressors Include Lagged Dependent Variables." Econometrica, 46(6), 1293-1301.

        Also known as:
        - Durbin-Watson Test: DW statistic, Durbin-Watson statistic, d statistic
        - Breusch-Godfrey Test: BG test, serial correlation LM test, Godfrey test

        Referenced against:
        - statsmodels, durbin_watson (Durbin-Watson Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.durbin_watson.html
        - statsmodels, acorr_breusch_godfrey (Breusch-Godfrey Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_breusch_godfrey.html

        Args:
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in the underlying
            regression. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The test. Options are: "durbin_watson" (Durbin-Watson
            Test), "breusch_godfrey" (Breusch-Godfrey Test). Defaults to "durbin_watson".
            lags (int, optional): The number of lagged residuals p of the Breusch-Godfrey test.
            Defaults to 1.

        Returns:
            pd.Series: The Durbin-Watson statistic and an approximate interpretation flag, or
            the Breusch-Godfrey LM statistic and its p-value, the F-statistic and its p-value
            and whether no serial correlation is rejected at the 5% level (by the LM test).

        Notes:
        - The regression is that of the dependent ticker's `column` (Return by default) on the
        independent tickers' `column`, with a constant unless `add_constant` is False. `lags` sets the
        lagged residuals p of the Breusch-Godfrey Test (1 by default), whose rejection flag follows
        the LM test.
        - Unlike the other tests in this module, the Durbin-Watson statistic does not carry a formal p-value/reject flag at a
        stated significance level -- see `specification_tests_model.get_durbin_watson_test` for why.
        Its interpretation flag reads below 1.5 as likely positive and above 2.5 as likely
        negative autocorrelation.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["HD", "LOW"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        # HD (the first ticker) is dependent; LOW is independent
        toolkit.econometrics.get_durbin_watson_test()
        ```

        Which returns:

        |                         | Value              |
        |:------------------------|:-------------------|
        | Durbin-Watson Statistic | 1.8584             |
        | Interpretation          | No Strong Evidence |
        """
        check_option("method", method, ("durbin_watson", "breusch_godfrey"))

        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )

        result = self._get_ols_result(
            dependent_ticker, independent_tickers, period, column, add_constant
        )

        if method == "breusch_godfrey":
            return apply_rounding(
                specification_tests_model.get_breusch_godfrey_test(result, lags=lags),
                rounding if rounding is not None else self._rounding,
            )

        test_result = specification_tests_model.get_durbin_watson_test(result)

        # The 'Interpretation' entry is a string, so only the statistic is rounded.
        rounding_value = rounding if rounding is not None else self._rounding
        if rounding_value is not None:
            test_result["Durbin-Watson Statistic"] = round(
                test_result["Durbin-Watson Statistic"], rounding_value
            )

        return test_result

    @handle_errors
    def get_non_nested_test(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        other_independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        method: Literal["j_test", "encompassing", "cox"] = "j_test",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a test between two non-nested regressions of the dependent ticker: whether
        the regression on the independent tickers (model A) or the one on the alternative
        tickers (model B) explains it, when neither is a special case of the other.

        A non-nested test compares two explanations of the same returns, such as a sector ETF against the market, or one
        factor set against another, when neither model is a special case of the other: the models are non-nested, so
        they cannot be compared with an F-test. The test takes one model as the null hypothesis and asks whether the
        other model explains something it misses, the alternative. Each test is run both ways, model A against model B
        and model B against model A. Rejecting one and not the other favours the one not rejected; rejecting both says
        each misses something the other has, and rejecting neither says the data cannot tell them apart. Unlike an
        information criterion, the tests can reject both models.

        The J Test of Davidson and MacKinnon (1981) adds the fitted values of the rival model to the tested model as one
        extra regressor: if the tested model is right, the rival's predictions should add nothing to it. It turns the
        comparison into a single t-test.

        The formula for the J Test regresses the dependent series on the regressors of model A and the fitted values of
        model B by OLS:

        - y = X_A * a + delta * hat(y_B) + u

        The statistic is the t-statistic of the weight on model B's fitted values:

        - t = hat(delta) / SE(hat(delta))

        Where y is the dependent series, $$X_A$$ the regressors of model A with a constant, a their coefficients,
        $$hat(y_B)$$ the fitted values of model B, u the error and SE the standard error. Under the null that model A is
        right, t is asymptotically standard normal and here taken as Student-t with the regression's degrees of freedom:
        model A is rejected when the two-sided p-value is below the significance level, as model B's fit adds to it. In
        small samples the test rejects a correct model too often, most of all when the rival has many regressors or the
        models fit poorly.

        The Encompassing Test, following the encompassing principle of Mizon and Richard (1986), asks whether the tested
        model encompasses the rival: whether it explains everything the rival does. It adds the rival's own regressors
        that the tested model lacks and tests them jointly with an F-test, against an artificial model that nests both.

        The formula for the Encompassing Test regresses the dependent series on the regressors of model A and those of
        model B that model A does not have, by OLS:

        - y = X_A * a + Z_B * b + u

        The statistic is the F-statistic of the added regressors, comparing the residual sum of squares of model A alone
        with that of the combined model:

        - F = ((SSR_A - SSR) / q) / (SSR / (n - k))

        Where y is the dependent series, $$X_A$$ the regressors of model A with a constant, $$Z_B$$ the regressors of
        model B that model A does not have, a and b their coefficients, u the error, $$SSR_A$$ and SSR the residual sums
        of squares of model A and of the combined model, q the number of columns of $$Z_B$$, n the number of observations
        and k the number of parameters of the combined model. F is $$F(q, n - k)$$ distributed under the null that model A
        encompasses model B: model A is rejected when the p-value is below the significance level. With many added
        regressors it spends more degrees of freedom than the J Test, which adds only one.

        The Cox Test of Cox (1961, 1962), in the form of Pesaran (1974) for linear regressions, compares the
        log-likelihoods of the two models with the difference expected if the tested model were right. It is the
        original non-nested test, built on the likelihood ratio.

        The formula for the Cox Test starts from the residual variances of the two models fitted by OLS and the projection
        $$M_B$$ on the residual space of model B:

        - hat(sigma_A)^2 = SSR_A / n
        - hat(sigma_B)^2 = SSR_B / n
        - M_B = I - X_B * (X_B' * X_B)^(-1) * X_B'

        It then estimates the residual variance that model B would have if model A were right, and compares it with
        model B's actual residual variance:

        - hat(sigma_BA)^2 = hat(sigma_A)^2 + hat(beta_A)' * X_A' * M_B * X_A * hat(beta_A) / n
        - c = (n / 2) * ln(hat(sigma_B)^2 / hat(sigma_BA)^2)

        The statistic standardises that difference by its variance:

        - v = (hat(sigma_A)^2 / hat(sigma_BA)^4) * hat(beta_A)' * X_A' * M_B * M_A * M_B * X_A * hat(beta_A)
        - q = c / sqrt(v)

        Where $$SSR_A$$ and $$SSR_B$$ are the residual sums of squares of the two models, n the number of observations,
        $$X_A$$ and $$X_B$$ their regressors with a constant, $$hat(beta_A)$$ the coefficients of model A, $$M_A$$ the
        projection on the residual space of model A and I the identity matrix. q is asymptotically standard normal under
        the null that model A is right: model A is rejected when the two-sided p-value is below the significance level.
        Like the J Test it rejects a correct model too often in small samples.

        For more information about the methods, see the following papers:

        - J Test: Davidson, R. and MacKinnon, J.G. (1981). "Several Tests for Model Specification in the
        Presence of Alternative Hypotheses." Econometrica, 49(3), 781-793.
        - Encompassing Test: Mizon, G.E. and Richard, J.-F. (1986). "The Encompassing Principle and its Application
        to Testing Non-Nested Hypotheses." Econometrica, 54(3), 657-678.
        - Cox Test: Cox, D.R. (1961). "Tests of Separate Families of Hypotheses." Proceedings of the
        Fourth Berkeley Symposium on Mathematical Statistics and Probability, 1, 105-123.
        - Cox Test: Cox, D.R. (1962). "Further Results on Tests of Separate Families of Hypotheses." Journal of the
        Royal Statistical Society, Series B, 24(2), 406-424.
        - Cox Test: Pesaran, M.H. (1974). "On the General Problem of Model Selection." Review of Economic
        Studies, 41(2), 153-171.
        - J Test, Cox Test: Godfrey, L.G. and Pesaran, M.H. (1983). "Tests of Non-Nested Regression Models: Small
        Sample Adjustments and Monte Carlo Evidence." Journal of Econometrics, 21(1), 133-154.

        Also known as:
        - J Test: Davidson-MacKinnon J test
        - Encompassing Test: encompassing F-test, artificial nesting test
        - Cox Test: Cox-Pesaran test, Cox likelihood ratio test

        Referenced against:
        - statsmodels, compare_j (J Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_j.html
        - statsmodels, compare_encompassing (Encompassing Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_encompassing.html
        - statsmodels, compare_cox (Cox Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_cox.html

        Args:
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The regressors of model A.
            Defaults to None, meaning every other ticker in the Toolkit instance besides
            `dependent_ticker` and the other independent tickers.
            other_independent_tickers (str | list[str] | None, optional): The regressors of model B.
            Defaults to None, meaning "Benchmark".
            include_benchmark (bool, optional): Whether to include "Benchmark" in the default
            independent ticker(s) of model A. Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            method (str, optional): The test. Options are: "j_test" (J Test), "encompassing"
            (Encompassing Test), "cox" (Cox Test). Defaults to "j_test".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Two rows, model A against model B and model B against model A, with the
            statistic, its p-value and whether the tested model is rejected at the 5% level.

        Notes:
        - Model A regresses the dependent ticker's `column` (Return by default) on
        `independent_tickers`, model B on `other_independent_tickers` (the benchmark by default);
        every model has a constant.
        - The J Test takes its p-value from the Student-t distribution with the degrees of freedom of
        the augmented regression, the Cox Test from the standard normal distribution.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "XLE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        # XOM explained by XLE (model A) or by the benchmark SPY (model B)
        toolkit.econometrics.get_non_nested_test()
        ```

        Which returns:

        |                         |   J t-Statistic |   P-Value | Reject Tested Model (5%)   |
        |:------------------------|----------------:|----------:|:---------------------------|
        | Model A against Model B |         -7.3058 |         0 | True                       |
        | Model B against Model A |         33.215  |         0 | True                       |
        """
        check_option("method", method, ("j_test", "encompassing", "cox"))

        other_independent_tickers = (
            ["Benchmark"]
            if other_independent_tickers is None
            else (
                [other_independent_tickers]
                if isinstance(other_independent_tickers, str)
                else list(other_independent_tickers)
            )
        )
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        independent_tickers = [
            ticker
            for ticker in independent_tickers
            if ticker not in other_independent_tickers
        ]
        if not independent_tickers:
            raise InvalidArgumentError(
                "Model A has no regressors left after the other independent tickers of model B; "
                "pass independent_tickers and other_independent_tickers that differ."
            )

        period = period if period else "daily"
        tickers = list(
            dict.fromkeys(
                [dependent_ticker, *independent_tickers, *other_independent_tickers]
            )
        )
        returns = self._get_series_column(period, column, tickers)
        target = returns[dependent_ticker].to_numpy(dtype=float)
        constant = np.ones((len(target), 1))
        design_a = np.column_stack([constant, returns[independent_tickers].to_numpy()])
        design_b = np.column_stack(
            [constant, returns[other_independent_tickers].to_numpy()]
        )

        rows = {
            "Model A against Model B": specification_tests_model.get_non_nested_test(
                target, design_a, design_b, method=method
            ),
            "Model B against Model A": specification_tests_model.get_non_nested_test(
                target, design_b, design_a, method=method
            ),
        }
        result = pd.DataFrame(rows).T.infer_objects()
        result = result.rename(
            columns={"Reject Model A (5%)": "Reject Tested Model (5%)"}
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_vif(
        self,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Variance Inflation Factor (VIF) of every ticker: how much its correlation
        with the other tickers (multicollinearity) inflates the variance of its coefficient when
        they are regressors together.

        The Variance Inflation Factor (VIF) measures multicollinearity: how much the correlation of a regressor with
        the other regressors inflates the variance of its coefficient. Multicollinearity, where one regressor can
        (nearly) be predicted from the others, does not bias regression coefficients but inflates their standard
        errors. Individual coefficients can then look insignificant, and swing wildly between samples, even when the
        regressors jointly explain the dependent variable well. The VIF measures this for each regressor by regressing
        it on all the others.

        The formula for the Variance Inflation Factor is as follows:

        - VIF_i = 1 / (1 - R_i^2)

        Where $$R_i^2$$ is the R-squared of the OLS regression of regressor i on a constant and every other regressor.

        A VIF of 1 means the regressor is uncorrelated with the others; a VIF of V means the variance of its
        coefficient is V times larger than it would be without multicollinearity. Marquardt (1970) treats a VIF above
        10 as a sign of harmful multicollinearity. Assets that move closely together, such as several stocks from the
        same sector, have high VIFs, which is worth checking before using them together as independent tickers in a
        regression.

        For more information, see the following paper:

        - Marquardt, D.W. (1970). "Generalized Inverses, Ridge Regression, Biased Linear Estimation, and Nonlinear
        Estimation." Technometrics, 12(3), 591-612.

        Also known as: VIF.

        Referenced against:
        - statsmodels, variance_inflation_factor: https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            regressors tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The VIF of each asset, indexed by ticker.

        Notes:
        - Unlike the other methods in this module, `get_vif` has no `dependent_ticker` -- VIF is a
        property of the regressors alone, independent of any particular dependent variable.
        - `VIF > 10` is the threshold of Marquardt (1970) for harmful multicollinearity.
        - Every regressor is a ticker's column (Return by default).
        - Related measures: `get_ols`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GOOGL", "META", "AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_vif()
        ```

        Which returns:

        |       |    VIF |
        |:------|-------:|
        | GOOGL | 1.4431 |
        | META  | 1.8234 |
        | AMZN  | 2.0804 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        test_result = specification_tests_model.get_vif(returns[tickers])

        return apply_rounding(
            test_result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_ramsey_reset_test(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        method: Literal["reset", "rainbow", "harvey_collier"] = "reset",
        power: int = 3,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate a test of the functional form: whether a linear regression of the dependent
        ticker on the independent tickers misses a non-linear term, with Ramsey's RESET test, the
        Rainbow test or the Harvey-Collier test.

        Ramsey's RESET test, the Rainbow test and the Harvey-Collier test are tests of the functional form: they ask
        whether a linear regression describes the relation correctly, the null hypothesis, or misses a non-linear term,
        a transformation or a relevant variable, the alternative. A misspecified form biases the coefficients and leaves
        structure in the residuals. The tests say that something is missing, not what: a rejection is a signal to
        reconsider the specification, for example with a squared or interaction term or a log transformation, not a
        prescription.

        The Ramsey RESET Test (regression equation specification error test) of Ramsey (1969) uses the fact that the
        fitted values of a misspecified linear regression still carry information about the missing piece. It adds
        powers of the fitted values to the regression and checks whether they are jointly significant, comparing the
        original (restricted) with the augmented (unrestricted) model.

        The formula for the Ramsey RESET Test fits the augmented regression by OLS, with the powers of the fitted values
        of the original regression from 2 up to P:

        - y_t = x_t' * beta + sum(j=2..P, gamma_j * hat(y_t)^j) + u_t

        The statistic is the F-statistic of the added powers, comparing the residual sums of squares of both models:

        - F = ((RSS_r - RSS_u) / q) / (RSS_u / (n - k_u))

        Where $$y_t$$ is the dependent series, $$x_t$$ the regressors and $$beta$$ their coefficients, $$hat(y_t)$$ the
        fitted values of the original regression, $$gamma_j$$ the coefficients of their powers, P the highest power (3 by
        default), $$u_t$$ the error, $$RSS_r$$ and $$RSS_u$$ the residual sums of squares of the original and the
        augmented model, $$q = P - 1$$ the number of added terms, n the number of observations and $$k_u$$ the number of
        parameters of the augmented model. F follows an $$F(q, n - k_u)$$ distribution under the null: the linear form is
        rejected when the p-value is below the significance level. The powers of the fitted values are strongly correlated
        with each other, so higher powers add little, and heteroskedasticity can also lead the test to reject.

        The Rainbow Test of Utts (1982) fits the regression on the central half of the sample and asks whether that fit
        describes the outer observations as well. A non-linear relation, or one that changes, is approximated better by a
        straight line over a narrow range than over the whole sample, so the outer observations fit worse.

        The formula for the Rainbow Test takes the central $$n_c$$ observations, from Start on:

        - Start = ceil(n / 4)
        - n_c = floor(n / 2)

        It compares the residual sum of squares of the full sample with that of the central fit:

        - F = ((SSR - SSR_c) / (n - n_c)) / (SSR_c / (n_c - k))

        Where n is the number of observations, SSR and $$SSR_c$$ the residual sums of squares of the regression fitted on
        the full sample and on the central part, and k the number of parameters. F follows an $$F(n - n_c, n_c - k)$$
        distribution under the null: the linear form is rejected when the p-value is below the significance level. Here
        the centre is a span of time, so the test also rejects when the relation changed over the sample, and a variance
        that is higher at the ends moves it too.

        The Harvey-Collier Test of Harvey and Collier (1977) uses the recursive residuals, the one-step-ahead forecast
        errors of the regression fitted on everything before each date. When the linear form is right these are
        independent with mean zero; a missing non-linear term makes them drift to one side, so their mean moves away
        from zero.

        The formula for the Harvey-Collier Test computes the recursive residual $$w_t$$ of every date from the regression
        fitted on the observations before it, scaled to the same variance:

        - w_t = (y_t - x_t' * hat(b(t-1))) / sqrt(1 + x_t' * (X(t-1)' * X(t-1))^(-1) * x_t)

        The statistic is the t-statistic of the mean of these residuals:

        - m = n - k
        - t = sqrt(m) * bar(w) / s_w

        Where $$y_t$$ is the dependent series, $$x_t$$ the regressors on date t, $$hat(b(t-1))$$ the OLS fit on the first
        $$t - 1$$ observations $$X(t-1)$$, n the number of observations, k the number of parameters, m the number of
        recursive residuals (for $$t = k + 1$$, ..., n), $$bar(w)$$ their mean and $$s_w$$ their standard deviation. t is
        Student-t with $$m - 1$$ degrees of freedom under the null: the linear form is rejected when the two-sided p-value
        is below the significance level. The order of the observations matters: it detects a misspecification that shows
        up along the time order of the sample, such as a curve in a trending regressor or a drifting relation.

        For more information about the methods, see the following papers:

        - Ramsey RESET Test: Ramsey, J.B. (1969). "Tests for Specification Errors in Classical Linear
        Least-Squares Regression Analysis." Journal of the Royal Statistical Society, Series B, 31(2), 350-371.
        - Rainbow Test: Utts, J.M. (1982). "The Rainbow Test for Lack of Fit in Regression." Communications in
        Statistics - Theory and Methods, 11(24), 2801-2815.
        - Harvey-Collier Test: Harvey, A.C. and Collier, P. (1977). "Testing for Functional Misspecification in
        Regression Analysis." Journal of Econometrics, 6(1), 103-119.

        Also known as:
        - Ramsey RESET Test: RESET test, Ramsey RESET, regression specification error test
        - Rainbow Test: Utts test, Utts rainbow test
        - Harvey-Collier Test: recursive residuals test, Harvey-Collier t-test

        Referenced against:
        - statsmodels, linear_reset (Ramsey RESET Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_reset.html
        - statsmodels, linear_rainbow (Rainbow Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_rainbow.html
        - statsmodels, linear_harvey_collier (Harvey-Collier Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_harvey_collier.html

        Args:
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in the underlying
            regression. Defaults to True.
            method (str, optional): The test. Options are: "reset" (Ramsey RESET Test), "rainbow"
            (Rainbow Test), "harvey_collier" (Harvey-Collier Test). Defaults to "reset".
            power (int, optional): The highest power of the fitted values to add, for "reset" only.
            Defaults to 3.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The statistic ("RESET F-Statistic", "Rainbow F-Statistic" or "Harvey-Collier
            t-Statistic"), its p-value, and whether correct specification is rejected at the 5%
            level.

        Notes:
        - The regression is that of the dependent ticker's `column` (Return by default) on the
        independent tickers' `column`, with a constant unless `add_constant` is False.
        - `power` sets the highest power P of the fitted values of the Ramsey RESET Test (3 by
        default); its F-statistic uses the classical covariance.
        - The Rainbow Test takes the central half of the sample in time order, as statsmodels'
        `linear_rainbow` does by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NKE", "ADS.DE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        # NKE (the first ticker) is dependent; ADS.DE is independent
        toolkit.econometrics.get_ramsey_reset_test()
        ```

        Which returns:

        |                                   |   Value |
        |:----------------------------------|--------:|
        | RESET F-Statistic                 |  1.4847 |
        | P-Value                           |  0.2285 |
        | Reject Correct Specification (5%) |  0      |
        """
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )

        result = self._get_ols_result(
            dependent_ticker, independent_tickers, period, column, add_constant
        )

        check_option("method", method, ("reset", "rainbow", "harvey_collier"))

        if method == "rainbow":
            test_result = specification_tests_model.get_rainbow_test(result)
        elif method == "harvey_collier":
            test_result = specification_tests_model.get_harvey_collier_test(result)
        else:
            test_result = specification_tests_model.get_ramsey_reset_test(
                result, power=power
            )

        return apply_rounding(
            test_result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_chow_test(
        self,
        break_date: str | None = None,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        method: Literal["chow", "quandt_andrews"] = "chow",
        trim: float = 0.15,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Chow test: whether the coefficients of a regression of the dependent ticker
        on the independent tickers changed at a given break date (a structural break), or the
        Quandt-Andrews test when the date is unknown.

        The Chow test and the Quandt-Andrews test are tests for a structural break: they ask whether the coefficients of
        a regression stayed the same throughout the sample, the null hypothesis, or changed at some date, the
        alternative: an asset's beta shifting after a merger, a regulatory change or a market regime change. A single
        regression over a sample with a break is misspecified, as its coefficients average two different relations.

        The Chow Test of Chow (1960) checks for a break at a date chosen in advance. It splits the sample at that date
        into a period before and a period after, fits the regression on each part and on the full sample, and asks with
        an F-test whether letting the coefficients differ between the two periods reduces the residual sum of squares by
        more than chance explains.

        The formula for the Chow Test compares the residual sum of squares of the full-sample regression with the sum of
        those of the two sub-periods:

        - F = ((RSS_pooled - (RSS_1 + RSS_2)) / k) / ((RSS_1 + RSS_2) / (n - 2 * k))

        Where $$RSS_pooled$$ is the residual sum of squares of the full-sample regression, $$RSS_1$$ and $$RSS_2$$ those
        of the regressions before and after the break date, k the number of parameters (including the constant) and n the
        total number of observations. F follows an $$F(k, n - 2 * k)$$ distribution under the null of no break: a break at
        the date is found when the p-value is below the significance level. The date must be chosen before looking at the
        data; testing many candidate dates and keeping the most significant overstates the evidence, which is what the
        Quandt-Andrews Test corrects. The test also assumes the same residual variance in both periods, and a change in
        variance alone can lead it to reject.

        The Quandt-Andrews Test is the Chow Test for a break at an unknown date. Quandt (1960) proposed taking the
        largest Chow statistic over all candidate dates; Andrews (1993) derived the distribution of that maximum, which
        lies well above the F-distribution, because the date was searched for.

        The formula for the Quandt-Andrews Test computes the Chow F-statistic for a break at every candidate date $$tau$$
        and takes the largest, whose date estimates the break:

        - Sup F = max(F(tau))

        The p-value approximates the tail of the supremum of a squared Bessel process of order k (Andrews, 1993), from the
        sup-Wald statistic c and the trimming fraction $$pi_0$$:

        - c = k * Sup F
        - lambda = (1 - pi_0)^2 / pi_0^2
        - P Value = min(1, c^(k / 2) * exp(-c / 2) / (2^(k / 2) * Gamma(k / 2)) * ((1 - k / c) * ln(lambda) + 2 / c))

        Where $$F(tau)$$ is the Chow F-statistic with the break at date $$tau$$, searched over every date outside the
        first and last $$pi_0$$ of the sample (0.15 by default), k the number of parameters and $$Gamma$$ the gamma
        function. No break is rejected when the p-value is below the significance level, or Sup F above the critical
        values of Andrews (1993), which depend on k and $$pi_0$$. The test cannot find a break close to the ends of the
        sample, and with several breaks it points to one of them only.

        For more information about the methods, see the following papers:

        - Chow Test: Chow, G.C. (1960). "Tests of Equality Between Sets of Coefficients in Two Linear
        Regressions." Econometrica, 28(3), 591-605.
        - Quandt-Andrews Test: Quandt, R.E. (1960). "Tests of the Hypothesis that a Linear Regression System Obeys
        Two Separate Regimes." Journal of the American Statistical Association, 55(290), 324-330.
        - Quandt-Andrews Test: Andrews, D.W.K. (1993). "Tests for Parameter Instability and Structural Change with
        Unknown Change Point." Econometrica, 61(4), 821-856.

        Also known as:
        - Chow Test: Chow breakpoint test
        - Quandt-Andrews Test: sup-F test, Quandt likelihood ratio test, QLR test, Andrews test

        Args:
            break_date (str | None, optional): The date (e.g. "2021-06-30") at which to split the
            sample for "chow" -- all periods ending on or after this date, the period that contains
            it included, form the "after" sub-sample, everything before it forms the "before"
            sub-sample. Required for "chow", not used by "quandt_andrews". Defaults to None.
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in the underlying
            regression(s). Defaults to True.
            method (str, optional): The test. Options are: "chow" (Chow Test, at `break_date`),
            "quandt_andrews" (Quandt-Andrews Test, for an unknown break date). Defaults to "chow".
            trim (float, optional): The share of the sample left out of the break search at each
            end, for "quandt_andrews" only. Defaults to 0.15.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Chow F-statistic (or the Sup-F statistic with its "Break Date"), its
            p-value, and whether no structural break is rejected at the 5% level.

        Raises:
            ValueError: If `break_date` does not leave enough observations on either side of the
            split to estimate the regression's parameters.

        Notes:
        - The regression is that of the dependent ticker's `column` (Return by default) on the
        independent tickers' `column`, with a constant unless `add_constant` is False. The Chow Test
        splits the sample at `break_date`: the second sub-period starts at the first period that ends
        on or after it (the date itself with daily data, the month that contains it with monthly
        data). The Quandt-Andrews Test leaves out the first and last `trim` (0.15 by default) of the
        sample.
        - The Quandt-Andrews p-value is the asymptotic tail approximation, accurate for the small
        p-values that decide the test (5.1% at Andrews' 5% critical value of 8.68 for one
        coefficient) and too large for large p-values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # NVDA is dependent and the Benchmark independent, with a break at the launch of ChatGPT
        toolkit.econometrics.get_chow_test(break_date="2022-11-30", include_benchmark=True)
        ```

        Which returns:

        |                                 |   Value |
        |:--------------------------------|--------:|
        | Chow F-Statistic                |  0.8161 |
        | P-Value                         |  0.4424 |
        | Reject No Structural Break (5%) |  0      |
        """
        check_option("method", method, ("chow", "quandt_andrews"))
        if method == "chow" and break_date is None:
            raise InvalidArgumentError(
                "The Chow test needs a break_date such as '2021-06-30'; pass "
                "method='quandt_andrews' to search for an unknown break date."
            )

        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )

        period = period if period else "daily"
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        if method == "quandt_andrews":
            result_full = regression_model.get_ols(
                returns[dependent_ticker],
                returns[independent_tickers],
                add_constant=add_constant,
            )
            test_result = specification_tests_model.get_quandt_andrews_test(
                result_full["fitted_values"] + result_full["residuals"],
                result_full["design_matrix"],
                trim=trim,
            )
            # The returns hold only the dates every ticker has, which are the rows of the fit.
            break_index = int(test_result.pop("Break Index"))
            test_result["Break Date"] = str(returns.index[break_index])

            return apply_rounding(
                test_result, rounding if rounding is not None else self._rounding
            )

        result_full = regression_model.get_ols(
            returns[dependent_ticker],
            returns[independent_tickers],
            add_constant=add_constant,
        )

        index = returns.index
        # A period is placed by its last day, so the month (or quarter, year) that contains
        # the break date belongs to the "after" sample, as the day itself does with daily data.
        timestamps = (
            index.to_timestamp(how="end").normalize()
            if isinstance(index, pd.PeriodIndex)
            else pd.DatetimeIndex(index)
        )
        break_index = int(
            timestamps.searchsorted(pd.Timestamp(break_date).to_datetime64())
        )

        test_result = specification_tests_model.get_chow_test(
            result_full,
            returns[independent_tickers],
            returns[dependent_ticker],
            break_index=break_index,
            add_constant=add_constant,
        )

        return apply_rounding(
            test_result, rounding if rounding is not None else self._rounding
        )
