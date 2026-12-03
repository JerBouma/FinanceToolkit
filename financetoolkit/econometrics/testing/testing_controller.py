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

        The test checks the null hypothesis that two samples come from distributions with
        the same mean, against the two-sided alternative that the means differ. Applied to
        returns it answers whether one asset has had a genuinely different average return
        than another, or whether the difference could be down to chance. By default this is
        Welch's t-test, which does not assume the two tickers have the same variance.

        The formula is as follows:

        - t = (bar(x_a) - bar(x_b)) / sqrt(s_a^2 / n_a + s_b^2 / n_b)
        - DF = (s_a^2 / n_a + s_b^2 / n_b)^2 / ((s_a^2 / n_a)^2 / (n_a - 1) + (s_b^2 / n_b)^2 / (n_b - 1))
        - t = (bar(x_a) - bar(x_b)) / (s_p * sqrt(1 / n_a + 1 / n_b))
        - s_p^2 = ((n_a - 1) * s_a^2 + (n_b - 1) * s_b^2) / (n_a + n_b - 2)
        - DF = n_a + n_b - 2

        The first two lines are the Welch test (the default) with the Welch-Satterthwaite
        degrees of freedom, the last three the Student test (equal variances). s_a^2 and s_b^2
        are the sample variances (ddof=1) of the two tickers' `column` (Return by default),
        with a two-sided p-value.

        The nonparametric tests drop the assumption of normal returns, which matters for fat
        tails:

        - Mann-Whitney: U = R_a - n_a(n_a + 1) / 2, with R_a the sum of the ranks of ticker A in the
          pooled sample, and z = (U - n_a·n_b / 2 ± 0.5) / σ_U with the tie-corrected
          σ_U² = n_a·n_b / 12·((n + 1) - Σ(t³ - t) / (n(n - 1))), n = n_a + n_b
        - Wilcoxon signed-rank (paired by date): dₜ = aₜ - bₜ without zeros, W⁺ the sum of the ranks of
          |dₜ| over the positive dₜ, and z = (W⁺ - m(m + 1) / 4) / σ_W with
          σ_W² = m(m + 1)(2m + 1) / 24 - Σ(t³ - t) / 48 over the m differences
        - Kolmogorov-Smirnov: D = max |F_a(x) - F_b(x)|, the largest gap between the two empirical
          distribution functions, with the Kolmogorov p-value for n_a·n_b / (n_a + n_b) observations

        The tests of equal variances ask whether the two tickers are equally volatile:

        - Levene: zᵢⱼ = |xᵢⱼ - mean of ticker i| and W = (n - 2)·Σᵢ nᵢ(z̄ᵢ - z̄)² / Σᵢⱼ (zᵢⱼ - z̄ᵢ)²,
          F(1, n - 2) distributed; Brown-Forsythe centres on the median instead, which keeps it
          valid for fat tails
        - Bartlett: T = ((n - 2)·ln s_p² - Σᵢ (nᵢ - 1)·ln sᵢ²) / (1 + (Σᵢ 1 / (nᵢ - 1) - 1 / (n - 2)) / 3),
          chi-squared with 1 degree of freedom; it assumes normal returns and rejects too often
          for fat-tailed ones

        Student's t-test pools the two variances instead, which is slightly more powerful but
        only valid when the variances are truly equal. Welch's version is the safer default
        since assets rarely share the same volatility. A low p-value (e.g. below 0.05) means the
        difference in means is statistically significant.

        For more information about the method, see the following papers:

        - Student (1908). "The Probable Error of a Mean." Biometrika, 6(1), 1-25.
        - Welch, B.L. (1947). "The Generalization of 'Student's' Problem when Several
        Different Population Variances are Involved." Biometrika, 34(1/2), 28-35.
        - Mann, H.B. and Whitney, D.R. (1947). "On a Test of Whether One of Two Random
        Variables is Stochastically Larger than the Other." Annals of Mathematical Statistics,
        18(1), 50-60.
        - Wilcoxon, F. (1945). "Individual Comparisons by Ranking Methods." Biometrics
        Bulletin, 1(6), 80-83.
        - Smirnov, N. (1948). "Table for Estimating the Goodness of Fit of Empirical
        Distributions." Annals of Mathematical Statistics, 19(2), 279-281.
        - Levene, H. (1960). "Robust Tests for Equality of Variances." In Contributions to
        Probability and Statistics, Stanford University Press, 278-292.
        - Brown, M.B. and Forsythe, A.B. (1974). "Robust Tests for the Equality of Variances."
        Journal of the American Statistical Association, 69(346), 364-367.
        - Bartlett, M.S. (1937). "Properties of Sufficiency and Statistical Tests."
        Proceedings of the Royal Society A, 160(901), 268-282.

        Also known as: independent samples t-test, Welch's t-test (default), Student's
        t-test (equal variances), Mann-Whitney U test, Wilcoxon rank-sum test, Wilcoxon
        signed-rank test, two-sample Kolmogorov-Smirnov test, Levene test, Brown-Forsythe test,
        Bartlett test, equal variance test.

        Referenced against:
        - statsmodels, ttest_ind: https://www.statsmodels.org/stable/generated/statsmodels.stats.weightstats.ttest_ind.html
        - scipy, ttest_ind: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html
        - scipy, mannwhitneyu (Mann-Whitney test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html
        - scipy, wilcoxon (Wilcoxon signed-rank test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
        - scipy, ks_2samp (Kolmogorov-Smirnov test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
        - scipy, levene (Levene and Brown-Forsythe tests): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levene.html
        - scipy, bartlett (Bartlett test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bartlett.html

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
            method (str, optional): The test. Options are: "t_test" (Welch's or Student's
            t-test), "mann_whitney" (Mann-Whitney U test), "wilcoxon_signed_rank" (Wilcoxon
            signed-rank test, paired by date), "kolmogorov_smirnov" (two-sample
            Kolmogorov-Smirnov test), "levene" (Levene test), "brown_forsythe" (Brown-Forsythe
            test), "bartlett" (Bartlett test). Defaults to "t_test".

        Returns:
            pd.DataFrame: One row per unordered `(Ticker A, Ticker B)` pair, with the t-statistic,
            degrees of freedom, its p-value, and the two sample means; for the nonparametric
            tests the statistic, its p-value and the two medians; for the tests of equal
            variances the statistic, its p-value and the two standard deviations.

        Notes:
        - The two return series are compared as independent samples (not paired by date), which is
        the standard use of a two-sample t-test -- if a date-by-date, paired comparison is needed
        instead, take the difference of the two return series and run a one-sample test on it.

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

        |                  |   t-Statistic |   Degrees of Freedom |   P-Value |   Mean A |   Mean B |
        |:-----------------|--------------:|---------------------:|----------:|---------:|---------:|
        | ('MSFT', 'ORCL') |       -0.5252 |              2176.18 |    0.5995 |   0.0008 |   0.0012 |
        | ('MSFT', 'SAP')  |        0.141  |              2504.08 |    0.8879 |   0.0008 |   0.0007 |
        | ('ORCL', 'SAP')  |        0.6315 |              2210.58 |    0.5278 |   0.0012 |   0.0007 |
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

        Two OLS regressions of `dependent_ticker` are fitted internally: a "restricted" one on
        `restricted_independent_tickers` and an "unrestricted" one that adds the extra
        tickers. The test checks the null hypothesis that the `q` extra tickers are jointly
        zero, i.e. that adding them does not explain the dependent ticker any better, by
        comparing how much the Residual Sum of Squares (RSS) drops when they are added.

        The formula is as follows:

        - F = ((RSS_restricted - RSS_unrestricted) / q) / (RSS_unrestricted / (n - k_unrestricted))
        - q = k_unrestricted - k_restricted

        Both models are OLS regressions of the dependent ticker's `column` (Return by default),
        with a constant when one is added. Where q is the number of added regressors, `n` the
        number of observations and `k_unrestricted` the number of parameters of the larger
        model. Under the null, `F` follows an F(q, n - k_unrestricted) distribution. A low
        p-value means the extra tickers meaningfully improve the fit as a group, even when
        none of them is significant individually. `get_likelihood_ratio_test` is the
        asymptotic Maximum Likelihood counterpart.

        Also known as: nested F-test, restricted vs. unrestricted F-test, partial F-test.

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

        The test is the Maximum Likelihood analogue of the F-test of `get_f_test`.

        As with `get_f_test`, a "restricted" and an "unrestricted" OLS regression of
        `dependent_ticker` are fitted internally and the null hypothesis is that the `q` extra
        tickers are jointly zero. Instead of an F-statistic, the two models are compared
        through the ratio of their likelihoods, which for linear models with normal errors
        reduces to a function of the two Residual Sums of Squares (RSS).

        The formula is as follows:

        - LR = -2 * (ln(L_restricted) - ln(L_unrestricted))
        - LR = n * ln(RSS_restricted / RSS_unrestricted)

        Both models are OLS regressions of the dependent ticker's `column` (Return by default),
        with a constant when one is added, so the two lines are equal.

        Under the null this is asymptotically chi-squared distributed with `q` degrees of
        freedom. Where the F-test is exact in small samples under the classical assumptions,
        the LR test relies on a large-sample approximation: both agree for long return
        histories and can differ somewhat for short ones. A low p-value means the extra
        tickers meaningfully improve the model.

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

        A single OLS regression is fitted internally and the test checks the null hypothesis
        `H0: R @ beta = r`, where `R` (`restriction_matrix`) encodes `q` linear restrictions
        on the coefficients and `r` (`restriction_values`) holds their hypothesised values
        (zero by default). This generalises the t-test reported for each coefficient to
        combinations of coefficients, for example that two coefficients are jointly zero,
        that a coefficient equals a specific value (such as a beta of exactly 1), or that two
        tickers have the same coefficient.

        The formula is as follows:

        - W = D' * (R * cov(hat(beta)) * R')^(-1) * D
        - where D = R * hat(beta) - r
        - F = W / q
        - cov(hat(beta)) = hat(sigma)^2 * (X' * X)^(-1)

        F is F-distributed with q and n - k degrees of freedom. hat(beta) and its classical
        covariance come from the OLS regression of the dependent ticker's `column` (Return by
        default), with a constant when one is added.

        Which is asymptotically chi-squared distributed with `q` degrees of freedom. `W / q`
        is reported alongside it as an F-statistic for small samples; for a single
        restriction it equals the squared t-statistic of that coefficient. A low p-value
        means the data reject the restriction(s).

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

        OLS requires every regressor to be uncorrelated with the error term. When that fails,
        for example because of an omitted common driver, reverse causality or measurement
        error, the regressor is "endogenous" and OLS is biased; an instrumental-variables
        approach such as `get_iv_2sls` is then needed. This test checks whether that is the
        case before committing to a full IV fit, using two auxiliary OLS regressions:

        1. Regress `suspect_ticker` on the instruments (and the other tickers, if given) and
        keep the residuals: the part of `suspect_ticker` that the instruments do not explain.
        2. Regress `dependent_ticker` on `suspect_ticker`, those residuals (and the other
        tickers) and test whether the coefficient on the residuals is zero.

        If `suspect_ticker` is exogenous the residuals add no information, so their coefficient
        should be statistically zero. A low p-value is evidence that `suspect_ticker` is
        endogenous and that the OLS estimate is unreliable. The test is only as good as the
        instruments: they must be correlated with `suspect_ticker` but not with the error term.

        The formula is as follows:

        - X_t = pi_0 + pi' * Z_t + delta' * W_t + v_t
        - y_t = beta_0 + beta_1 * X_t + rho * hat(v_t) + gamma' * W_t + epsilon_t
        - t = hat(rho) / SE(hat(rho))

        The first stage is the OLS regression of `suspect_ticker` (X) on a constant, the
        instruments (Z) and `other_independent_tickers` (W), keeping the residuals hat(v_t); the
        second the OLS regression of `dependent_ticker` (y). t uses the classical OLS standard
        error and a Student-t distribution with n - k degrees of freedom; endogeneity is
        flagged when the p-value is below 0.05. All variables are the tickers' `column` (Return
        by default).

        For more information about the method, see the following papers:

        - Wu, D-M. (1973). "Alternative Tests of Independence Between Stochastic Regressors
        and Disturbances." Econometrica, 41(4), 733-750.
        - Hausman, J.A. (1978). "Specification Tests in Econometrics." Econometrica, 46(6),
        1251-1271.

        Also known as: Hausman test, Durbin-Wu-Hausman test, regression test for
        endogeneity.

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

        OLS standard errors assume that the residual variance is constant
        (homoskedasticity). Both tests regress the squared residuals of the regression on
        functions of the independent tickers and check whether they explain any of the residual
        variance, by testing whether the R-squared of that auxiliary regression is
        significantly different from zero. The Breusch-Pagan test uses only the original
        independent tickers. White's test is the more general version: its auxiliary regression
        uses each ticker, its square and every pairwise cross-product, so it also catches
        non-linear forms of heteroskedasticity.

        The formula for the Breusch-Pagan test is as follows:

        - e_t^2 = a_0 + a' * x_t + v_t
        - LM = n * R_aux^2

        with the auxiliary regression of e_t, the OLS residuals, on x_t, the independent
        tickers' `column` (Return by default), and R_aux^2 its R-squared (Koenker's studentized
        form, the statsmodels default).

        The formula for White's test is as follows:

        - e_t^2 = a_0 + sum(a_i * x_{i,t}) + sum(b_i * x_{i,t}^2) + sum(c_{i,j} * x_{i,t} * x_{j,t}) + v_t
        - LM = n * R_aux^2

        with e_t the OLS residuals, x_{i,t} the independent tickers' `column` (Return by
        default), the cross products over i < j and R_aux^2 the R-squared of the auxiliary
        regression. LM is chi-squared with as many degrees of freedom as the auxiliary
        regression has terms besides a_0.

        The Goldfeld-Quandt test instead splits the sample in time: it fits the regression again on
        the first and on the second half and compares their residual variances, so it detects a
        variance that rose or fell over the sample (a calmer or more turbulent period).

        The formula for the Goldfeld-Quandt test is as follows:

        - n_1 = floor(n / 2)
        - n_2 = n - n_1
        - F = (SSR_2 / (n_2 - k)) / (SSR_1 / (n_1 - k))

        with the regression fitted on the first n_1 and on the last n_2 observations. F is
        F-distributed with n_2 - k and n_1 - k degrees of freedom; the p-value is two-sided,
        twice the smaller tail probability.

        The Breusch-Pagan statistic is the studentized statistic of Koenker (1981), which does not
        assume normally distributed errors. It is asymptotically chi-squared distributed with `k - 1`
        degrees of freedom under the null hypothesis of homoskedasticity, where `k` is the number of
        parameters of the auxiliary regression. For both tests a low p-value means the residual
        variance moves with the independent tickers (for example, errors grow when the market moves
        more), so the regression's standard errors, t-statistics and p-values are unreliable even
        though the coefficients themselves remain unbiased. Remedies are a robust covariance in
        `get_ols` or `get_wls`. Because it also detects non-linear patterns in the residual variance,
        White's test makes fewer assumptions than Breusch-Pagan, at the cost of power when there are
        many independent tickers, since the number of auxiliary terms grows quadratically.

        For more information about the method, see the following papers:

        - Breusch, T.S., & Pagan, A.R. (1979). "A Simple Test for Heteroscedasticity and
        Random Coefficient Variation." Econometrica, 47(5), 1287-1294.
        - Koenker, R. (1981). "A Note on Studentizing a Test for Heteroscedasticity."
        Journal of Econometrics, 17(1), 107-112.
        - White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator and a
        Direct Test for Heteroskedasticity." Econometrica, 48(4), 817-838.
        - Goldfeld, S.M. and Quandt, R.E. (1965). "Some Tests for Homoscedasticity." Journal of
        the American Statistical Association, 60(310), 539-547.

        Also known as: BP test, Breusch-Pagan test, Breusch-Pagan-Godfrey test, White test, White's
        general test, Goldfeld-Quandt test, GQ test, heteroscedasticity test.

        Referenced against:
        - statsmodels, het_breuschpagan (Breusch-Pagan test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_breuschpagan.html
        - statsmodels, het_white (White's test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_white.html
        - statsmodels, het_goldfeldquandt (Goldfeld-Quandt test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_goldfeldquandt.html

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
            method (str, optional): The test. Options are: "breusch_pagan" (Breusch-Pagan test, in
            Koenker's studentized form), "white" (White's test), "goldfeld_quandt" (Goldfeld-Quandt
            test). Defaults to "breusch_pagan".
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

        OLS standard errors assume that the residuals of consecutive periods are
        uncorrelated. The Durbin-Watson statistic compares each residual with the one before
        it.

        The formula is as follows:

        - DW = sum(t=2..n, (e_t - e(t-1))^2) / sum(t=1..n, e_t^2)

        with e_t the residuals of the OLS regression of the dependent ticker's `column` (Return
        by default) on the independent tickers' `column`. A DW below 1.5 makes positive
        autocorrelation likely, above 2.5 negative autocorrelation; in between there is no
        strong evidence.

        The Durbin-Watson statistic only looks at the first lag, has no exact p-value and is
        invalid when the regressors include lagged values of the dependent series. The
        Breusch-Godfrey test handles any number of lags and stays valid in that case:

        - eₜ = x'ₜ·a + Σ(j=1..p) ρⱼ·eₜ₋ⱼ + vₜ, with p = `lags` and the residuals before the sample set to 0
        - LM = n·R² of this auxiliary regression, χ² with p degrees of freedom
        - F = ((SSR₀ - SSR) / p) / (SSR / (n - k - p)), F(p, n - k - p) distributed, with SSR₀ the fit
          without the lags (Σeₜ² with a constant) and k the regressors of the original regression

        The statistic ranges from 0 to 4. A value near 2 means no first-order
        autocorrelation; values below 2 point to positive autocorrelation (consecutive
        residuals tend to share the same sign, often a sign of an omitted trend or lagged
        effect) and values above 2 to negative autocorrelation (residuals tend to alternate in
        sign). Like heteroskedasticity, autocorrelation leaves the coefficients unbiased but
        makes the standard errors unreliable; a HAC covariance in `get_ols`, or `get_gls`
        with an AR(1) error covariance, are common remedies. There is no exact p-value: the returned
        interpretation is a rule of thumb (below 1.5 is likely positive, above 2.5 likely
        negative autocorrelation).

        For more information about the methods, see the following papers:

        - Durbin, J., & Watson, G.S. (1950). "Testing for Serial Correlation in Least Squares
        Regression I." Biometrika, 37(3/4), 409-428.
        - Breusch, T.S. (1978). "Testing for Autocorrelation in Dynamic Linear Models."
        Australian Economic Papers, 17(31), 334-355.
        - Godfrey, L.G. (1978). "Testing Against General Autoregressive and Moving Average
        Error Models when the Regressors Include Lagged Dependent Variables." Econometrica,
        46(6), 1293-1301.

        Also known as: DW statistic, Breusch-Godfrey test, BG test, serial correlation LM test,
        autocorrelation test of residuals.

        Referenced against:
        - statsmodels, durbin_watson: https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.durbin_watson.html
        - statsmodels, acorr_breusch_godfrey (Breusch-Godfrey test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_breusch_godfrey.html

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
            statistic), "breusch_godfrey" (Breusch-Godfrey test). Defaults to "durbin_watson".
            lags (int, optional): The number of lagged residuals p of the Breusch-Godfrey test.
            Defaults to 1.

        Returns:
            pd.Series: The Durbin-Watson statistic and an approximate interpretation flag, or
            the Breusch-Godfrey LM statistic and its p-value, the F-statistic and its p-value
            and whether no serial correlation is rejected at the 5% level (by the LM test).

        Notes:
        - Unlike the other tests in this module, the Durbin-Watson statistic does not carry a formal p-value/reject flag at a
        stated significance level -- see `specification_tests_model.get_durbin_watson_test` for why.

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

        Two explanations of the same returns, such as a sector ETF against the market, or one
        factor set against another, cannot be compared with an F-test because neither model
        nests the other. Each test is run both ways: model A against B and model B against A.
        Rejecting one and not the other favours the one not rejected; rejecting both says each
        misses something the other has, and rejecting neither says the data cannot tell them
        apart.

        The formula for the J test is as follows:

        - y = X_A * a + delta * hat(y_B) + u
        - t = hat(delta) / SE(hat(delta))

        fitted by OLS, with hat(y_B) the fitted values of model B: model A is rejected when
        model B's fit adds to it.

        The formula for the encompassing test is as follows:

        - y = X_A * a + Z_B * b + u
        - F = ((SSR_A - SSR) / q) / (SSR / (n - k))

        fitted by OLS, with Z_B the regressors of model B that model A does not have and q the
        columns of Z_B.

        The formula for the Cox test is as follows:

        - hat(sigma_A)^2 = SSR_A / n
        - hat(sigma_B)^2 = SSR_B / n
        - M_B = I - X_B * (X_B' * X_B)^(-1) * X_B'
        - hat(sigma_BA)^2 = hat(sigma_A)^2 + hat(beta_A)' * X_A' * M_B * X_A * hat(beta_A) / n
        - c = (n / 2) * ln(hat(sigma_B)^2 / hat(sigma_BA)^2)
        - v = (hat(sigma_A)^2 / hat(sigma_BA)^4) * hat(beta_A)' * X_A' * M_B * M_A * M_B * X_A * hat(beta_A)
        - q = c / sqrt(v)

        with q standard normal.

        y is the dependent ticker's `column` (Return by default); every model has a constant.

        For more information about the methods, see the following papers:

        - Davidson, R. and MacKinnon, J.G. (1981). "Several Tests for Model Specification in the
        Presence of Alternative Hypotheses." Econometrica, 49(3), 781-793.
        - Cox, D.R. (1961). "Tests of Separate Families of Hypotheses." Proceedings of the
        Fourth Berkeley Symposium on Mathematical Statistics and Probability, 1, 105-123.
        - Pesaran, M.H. (1974). "On the General Problem of Model Selection." Review of Economic
        Studies, 41(2), 153-171.
        - Mizon, G.E. and Richard, J.-F. (1986). "The Encompassing Principle and its Application
        to Testing Non-Nested Hypotheses." Econometrica, 54(3), 657-678.

        Also known as: J test, Davidson-MacKinnon J test, Cox test, Cox-Pesaran test,
        encompassing test, non-nested model test, model comparison test.

        Referenced against:
        - statsmodels, compare_j (J test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_j.html
        - statsmodels, compare_encompassing (encompassing test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_encompassing.html
        - statsmodels, compare_cox (Cox test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_cox.html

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
            method (str, optional): The test. Options are: "j_test" (J test), "encompassing"
            (encompassing test), "cox" (Cox test). Defaults to "j_test".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Two rows, model A against model B and model B against model A, with the
            statistic, its p-value and whether the tested model is rejected at the 5% level.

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

        Multicollinearity, where one regressor can (nearly) be predicted from the others, does
        not bias regression coefficients but inflates their standard errors. Individual
        coefficients can then look insignificant, and swing wildly between samples, even when
        the regressors jointly explain the dependent variable well. VIF measures this for
        each ticker by regressing it on all the other tickers.

        The formula is as follows:

        - VIF_i = 1 / (1 - R_i^2)

        Where R_i^2 is the R-squared of the OLS regression of ticker i's `column` (Return by
        default) on a constant and every other ticker's `column`. A VIF of
        1 means the ticker is uncorrelated with the others; a VIF of `V` means the variance of
        its coefficient is `V` times larger than it would be without multicollinearity. As a
        rule of thumb, a VIF above 10 (or above 5 for a stricter cutoff) signals problematic
        multicollinearity. This is common with assets that move closely together, such as
        several stocks from the same sector, and is worth checking before using them together
        as independent tickers in `get_ols` or the other regression methods.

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
        - `VIF > 10` is the conventional rule-of-thumb threshold for concerning multicollinearity.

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

        If the true relationship is non-linear, or a relevant transformation or variable is
        missing, the fitted values of a linear regression still carry information about that
        missing piece. RESET tests for this by adding powers of the fitted values (`fitted^2`,
        ..., `fitted^power`) to the regression and checking whether they are jointly
        significant with an F-test that compares the original (restricted) and augmented
        (unrestricted) model.

        The formula is as follows:

        - y_t = x_t' * beta + sum(j=2..`power`, gamma_j * hat(y_t)^j) + u_t
        - F = ((RSS_r - RSS_u) / q) / (RSS_u / (n - k_u))

        with the augmented model first, hat(y_t) the fitted values of the original OLS
        regression and `power` = 3 by default.

        Where `RSS_r` and `RSS_u` are the residual sums of squares of both models, `q` is the
        number of added terms (`power - 1`), `n` the number of observations and `k_u` the
        number of parameters of the augmented model. Under the null hypothesis that the linear
        form is correct, `F` follows an F(q, n - k_u) distribution. A low p-value suggests the
        model is missing something, for example a squared or interaction term or a log
        transformation, without saying what; it is a signal to reconsider the specification,
        not a prescription.

        The Rainbow test fits the regression on the central half of the sample and asks whether
        that fit describes the outer observations as well; a non-linear relation (or one that
        changes) fits the middle better than the ends. The Harvey-Collier test uses the
        recursive residuals, the one-step-ahead forecast errors of the regression fitted on
        everything before each date, whose mean is zero when the linear form is right.

        The formula for the Rainbow test is as follows:

        - Start = ceil(n / 4)
        - n_c = floor(n / 2)
        - F = ((SSR - SSR_c) / (n - n_c)) / (SSR_c / (n_c - k))

        with the central fit on the n_c observations from Start on, and F F(n - n_c, n_c - k)
        distributed.

        The formula for the Harvey-Collier test is as follows:

        - w_t = (y_t - x_t' * hat(b(t-1))) / sqrt(1 + x_t' * (X(t-1)' * X(t-1))^(-1) * x_t)
        - t = sqrt(m) * bar(w) / s_w
        - m = n - k

        with w_t the recursive residuals for t = k + 1, ..., n, hat(b(t-1)) the OLS fit on the
        first t - 1 observations X(t-1) and s_w the standard deviation of w_t; t is Student-t
        with m - 1 degrees of freedom.

        For more information about the method, see the following paper:

        - Ramsey, J.B. (1969). "Tests for Specification Errors in Classical Linear
        Least-Squares Regression Analysis." Journal of the Royal Statistical Society, Series
        B, 31(2), 350-371.
        - Utts, J.M. (1982). "The Rainbow Test for Lack of Fit in Regression." Communications in
        Statistics - Theory and Methods, 11(24), 2801-2815.
        - Harvey, A.C. and Collier, P. (1977). "Testing for Functional Misspecification in
        Regression Analysis." Journal of Econometrics, 6(1), 103-119.

        Also known as: RESET test, Ramsey RESET, Rainbow test, Utts test, Harvey-Collier test,
        linearity test, functional form test.

        Referenced against:
        - statsmodels, linear_reset (RESET test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_reset.html
        - statsmodels, linear_rainbow (Rainbow test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_rainbow.html
        - statsmodels, linear_harvey_collier (Harvey-Collier test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_harvey_collier.html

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
            method (str, optional): The test. Options are: "reset" (Ramsey's RESET test), "rainbow"
            (Rainbow test), "harvey_collier" (Harvey-Collier test). Defaults to "reset".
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

        The sample is split at `break_date` into a "before" and "after" period, a regression
        is fitted on each part separately and on the full sample, and an F-test checks whether
        allowing the coefficients to differ between the two periods significantly reduces the
        residual sum of squares.

        The formula is as follows:

        - F = ((RSS_pooled - (RSS_1 + RSS_2)) / k) / ((RSS_1 + RSS_2) / (n - 2 * k))

        The second sub-period starts at the first period that ends on or after `break_date` (the
        date itself with daily data, the month that contains it with monthly data), and k
        includes the constant when one is added.

        Where `RSS_pooled` is the residual sum of squares of the full-sample regression,
        `RSS_1` and `RSS_2` those of the two sub-periods, `k` the number of parameters and `n`
        the total number of observations. Under the null hypothesis of no structural break
        (the same coefficients apply throughout), `F` follows an F(k, n - 2k) distribution. A
        low p-value means the relationship changed at `break_date`, for example an asset's
        beta shifting after a merger, a regulatory change or a market regime change, so a
        single regression over the full sample is misspecified. The break date must be chosen
        in advance; testing many candidate dates and keeping the most significant overstates
        the evidence.

        The Quandt-Andrews test is the Chow test for a break at an unknown date: it computes the
        Chow statistic at every date outside the first and last `trim` of the sample and takes
        the largest, which has its own (larger) critical values because the date was searched
        for.

        The formula for the Quandt-Andrews test is as follows:

        - Sup F = max(F(tau))
        - lambda = (1 - pi_0)^2 / pi_0^2
        - pi_0 = `trim`
        - c = k * Sup F
        - P Value = min(1, c^(k / 2) * exp(-c / 2) / (2^(k / 2) * Gamma(k / 2)) * ((1 - k / c) * ln(lambda) + 2 / c))

        with F(tau) the Chow F-statistic with the break at tau, for every tau / n from `trim` to
        1 - `trim` (0.15 by default), and the date of the maximum the estimated break. c is the
        sup-Wald statistic and the P Value approximates the tail of the supremum of a squared
        Bessel process of order k (Andrews, 1993), with Gamma the gamma function.

        For more information about the methods, see the following papers:

        - Chow, G.C. (1960). "Tests of Equality Between Sets of Coefficients in Two Linear
        Regressions." Econometrica, 28(3), 591-605.
        - Quandt, R.E. (1960). "Tests of the Hypothesis that a Linear Regression System Obeys
        Two Separate Regimes." Journal of the American Statistical Association, 55(290),
        324-330.
        - Andrews, D.W.K. (1993). "Tests for Parameter Instability and Structural Change with
        Unknown Change Point." Econometrica, 61(4), 821-856.

        Also known as: Chow breakpoint test, Quandt-Andrews test, sup-F test, Quandt likelihood
        ratio test, QLR test, unknown break date test.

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
            method (str, optional): The test. Options are: "chow" (Chow test at `break_date`),
            "quandt_andrews" (Quandt-Andrews test for an unknown break date). Defaults to "chow".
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
