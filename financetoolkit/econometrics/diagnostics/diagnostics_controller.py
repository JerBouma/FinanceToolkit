"""Diagnostic Tests Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.econometrics.diagnostics import (
    diagnostics_model,
    independence_model,
    normality_model,
)
from financetoolkit.helpers import calculate_each, handle_portfolio
from financetoolkit.risk.volatility import garch_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    get_returns_between_shared_dates,
)

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class DiagnosticsEconometrics:
    """
    Diagnostic tests of a series: ARCH-LM, Jarque-Bera and the other normality tests, Ljung-Box, the runs and BDS tests, the variance ratio and CUSUM, and of a GARCH model: the sign bias, adjusted Pearson goodness of fit and GMM orthogonality tests of its residuals and the Nyblom test of the stability of its parameters.
    """

    @handle_portfolio
    @handle_errors
    def get_arch_lm_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        lags: int = 5,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        weighted: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate Engle's ARCH-LM test: whether the volatility of every asset's returns clusters,
        with large squared returns following large ones, or the weighted portmanteau ARCH test of it.

        The ARCH-LM test asks whether the volatility of a return series clusters, with large squared returns following
        large ones: the null hypothesis is that there is no autoregressive conditional heteroskedasticity (ARCH), so
        the squared returns are not autocorrelated, and the alternative is that they are. Engle (1982) introduced it
        with the ARCH model, and it shows whether a model of time-varying volatility, such as one of the GARCH family,
        is needed at all.

        The Lagrange Multiplier (LM) test regresses the squared, demeaned returns on q lags of themselves and tests
        whether the R-squared of that regression is significantly different from zero. The weighted test of Fisher and
        Gallagher (2012) works from the autocorrelations of the squared returns instead and gives the first lags the
        most weight, so a test over many lags is not diluted by the later ones and keeps its power.

        The formula for the ARCH-LM test is as follows:

        - epsilon_t^2 = a_0 + sum(i=1..q, a_i * epsilon(t-i)^2) + u_t
        - ARCH-LM = (T - q) * R^2
        - Q_W = T * sum(k=1..q, ((q - k + 1) / q) * rho_k^2)
        - Shape = 3 * (q + 1)^2 * q / (4 * (2 * q^2 + 3 * q + 1))
        - Scale = 2 * (2 * q^2 + 3 * q + 1) / (3 * q * (q + 1))

        Where $$r_t$$ are the returns, $$epsilon_t$$ the returns demeaned by their sample mean, q the number of lags,
        $$T - q$$ the number of observations in the auxiliary regression and $$R^2$$ its R-squared. ARCH-LM is chi-squared
        with q degrees of freedom, which gives its p-value $$p_LM$$. $$Q_W$$ is the weighted test, with $$rho_k$$ the
        autocorrelation of $$epsilon_t^2$$ at lag k; its p-value $$p_W$$ is 1 less the distribution function of the Gamma
        distribution with this Shape and Scale, which give it the mean and variance of $$Q_W$$.

        A significant result (low p-value) indicates that the returns exhibit volatility clustering, and a
        GARCH-family model is an appropriate choice for them. A high p-value only means that the test finds
        no volatility clustering at these lags, not that the volatility is constant: the test may lack the power to
        detect it, and a GARCH model may still be worth checking on a longer sample.

        For more information about the method, see the following papers:

        - Engle, R.F. (1982). "Autoregressive Conditional Heteroscedasticity with
        Estimates of the Variance of United Kingdom Inflation." Econometrica, 50(4),
        987-1008.
        - Fisher, T.J. and Gallagher, C.M. (2012). "New Weighted Portmanteau Statistics for
        Time Series Goodness of Fit Testing." Journal of the American Statistical
        Association, 107(498), 777-787.

        Also known as: ARCH-LM test, Engle's ARCH test, weighted ARCH-LM test.

        Referenced against:
        - statsmodels, het_arch: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
        - rugarch (R), Weighted.LM.test: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L1172

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            lags (int, optional): The number of lags to test for ARCH effects. Defaults to 5.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            weighted (bool, optional): Whether to calculate the weighted portmanteau test of
                Fisher and Gallagher (2012) instead of Engle's regression. Defaults to False.

        Returns:
            pd.DataFrame: The ARCH-LM (or weighted ARCH-LM) statistic and its p-value per asset.

        Notes:
        - q is the number of lags (5 by default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "^GSPC", "EURUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_arch_lm_test()
        ```

        Which returns:

        |                   |   BTCUSD |   ^GSPC |   EURUSD |
        |:------------------|---------:|--------:|---------:|
        | ARCH-LM Statistic |  55.2237 | 143.561 |    82.99 |
        | P-Value           |   0      |   0     |     0    |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = diagnostics_model.get_arch_lm_test(
            returns, lags=lags, weighted=weighted
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_jarque_bera_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Jarque-Bera test: whether every asset's returns are normally distributed,
        judged by their skewness and kurtosis.

        The Jarque-Bera test asks whether returns are normally distributed: the null hypothesis is that they are, the
        alternative that they are not. It judges this by two moments only, as a normal distribution has a skewness of
        0 and a kurtosis of 3. Whether returns are normal matters when choosing between, for example, a Gaussian and a
        Student-t based Value at Risk model.

        The test combines the sample skewness and the excess kurtosis into a single statistic.

        The formula for the Jarque-Bera test is as follows:

        - JB = (n / 6) * (S^2 + (K - 3)^2 / 4)
        - S = m_3 / m_2^(3 / 2)
        - K = m_4 / m_2^2

        Where n is the number of returns $$r_t$$, S their skewness, K their kurtosis and $$m_k$$ their (biased) k-th
        central moment, the mean of $$(r_t - mean(r))^k$$ over the n returns. Under the null hypothesis JB is chi-squared
        with 2 degrees of freedom.

        A significant result (low p-value) indicates that the returns are not normally distributed. The skewness and
        the kurtosis show which of the two departures drives it.

        For more information about the method, see the following paper:

        - Jarque, C.M. and Bera, A.K. (1987). "A Test for Normality of Observations
        and Regression Residuals." International Statistical Review, 55(2), 163-172.

        Also known as: JB test.

        Referenced against:
        - statsmodels, jarque_bera: https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.jarque_bera.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Jarque-Bera statistic and its p-value per asset.

        Notes:
        - Related measures: `get_normality_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "BTCUSD", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_jarque_bera_test(period="monthly")
        ```

        Which returns:

        |                       |   ^GSPC |   BTCUSD |    TLT |
        |:----------------------|--------:|---------:|-------:|
        | Jarque-Bera Statistic |  2.7207 |   1.0825 | 0.7939 |
        | P-Value               |  0.2566 |   0.582  | 0.6724 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = diagnostics_model.get_jarque_bera_test(returns)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_normality_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        method: Literal[
            "shapiro_wilk", "anderson_darling", "lilliefors", "dagostino_pearson"
        ] = "shapiro_wilk",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a normality test of every asset's returns: whether they are normally
        distributed, by the Shapiro-Wilk, Anderson-Darling, Lilliefors or D'Agostino-Pearson test.

        A normality test asks whether a sample could come from a normal distribution: the null hypothesis is that it
        does, the alternative that it comes from any other distribution. The question matters because the Gaussian Value
        at Risk, the Black-Scholes model and many statistical tests assume normally distributed returns, while returns
        can be skewed and fat-tailed. The tests differ in the departure from normality they are most sensitive to.
        Every one of them reads the same way: a p-value below the chosen significance level (such as 0.05) rejects
        normality, while a higher p-value only means the sample gives no evidence against it, not that the returns are
        normal. In a long sample a test rejects even a departure too small to matter, and in a short one it misses a
        large one.

        The Shapiro-Wilk Test (Shapiro and Wilk, 1965) compares the sorted returns with the values a normal sample of
        the same size is expected to have at each rank: it is the share of the variance of the returns that a straight
        line through the normal quantile plot explains. It is built for normality with an unknown mean and variance.

        The formula for the Shapiro-Wilk Test starts from the returns sorted from small to large, $$y_1$$ to $$y_n$$, and
        weights $$a_i$$ that Royston (1992) approximates from the normal quantiles at $$(i - 3/8) / (n + 1/4)$$. The
        statistic W divides the square of the weighted sum of the sorted returns by the sum of the squared deviations of
        the n returns $$r_i$$ from their mean:

        - W = sum(i=1..n, a_i * y_i)^2 / sum(i=1..n, (r_i - mean(r))^2)

        W lies between 0 and 1 and is close to 1 for a normal sample. Royston's (1992) normalizing transformation for 12
        or more observations turns $$ln(1 - W)$$ into a standard normal variable z, with $$mu_n$$ and $$sigma_n$$ his
        functions of the sample size n, and the p-value is its upper tail, with $$Phi$$ the standard normal distribution
        function:

        - z = (ln(1 - W) - mu_n) / sigma_n
        - P Value = 1 - Phi(z)

        A W well below 1, with a p-value below the significance level, rejects normality. The test says that the returns
        are not normal, not how: the skewness and kurtosis show which departure drives it.

        The Anderson-Darling Test (Anderson and Darling, 1952 and 1954) measures the distance between the empirical
        distribution of the standardized returns and the normal distribution, with weights that grow towards the tails.
        It improves on the Kolmogorov-Smirnov test, which only looks at the largest gap between the two distributions
        and is least sensitive in the tails.

        The formula for the Anderson-Darling Test first standardizes the sorted returns $$y_1$$ to $$y_n$$ with the mean
        of the returns r and their sample standard deviation s (with $$n - 1$$ in the denominator):

        - z_i = (y_i - mean(r)) / s

        The statistic then sums the logarithms of the normal distribution function $$Phi$$ at the standardized returns,
        pairing the i-th smallest with the i-th largest so that both tails count:

        - A^2 = -n - sum(i=1..n, (2 * i - 1) * (ln(Phi(z_i)) + ln(1 - Phi(z_{n+1-i})))) / n

        As the mean and the standard deviation are estimated from the same returns, D'Agostino and Stephens (1986)
        adjust the statistic for the sample size n:

        - A_adj = A^2 * (1 + 0.75 / n + 2.25 / n^2)

        They give the p-value of the adjusted statistic in four pieces by its size; the piece for an adjusted statistic
        of at least 0.6 is:

        - P Value = exp(1.2937 - 5.709 * A_adj + 0.0186 * A_adj^2) if A_adj >= 0.6

        A large statistic, with a p-value below the significance level, rejects normality. Its weight on the tails makes
        it react to fat tails, so a few extreme returns can decide it.

        The Lilliefors Test (Lilliefors, 1967) is the Kolmogorov-Smirnov test for normality when the mean and the
        variance are estimated from the sample. The Kolmogorov-Smirnov test assumes a fully specified distribution; with
        estimated parameters the fitted normal lies closer to the data than the true one, its critical values are far
        too large and it rarely rejects. Lilliefors tabulated the distribution of the statistic for this case by
        simulation.

        The formula for the Lilliefors Test standardizes the sorted returns $$y_1$$ to $$y_n$$ with the mean of the
        returns r and their sample standard deviation s (with $$n - 1$$ in the denominator):

        - z_i = (y_i - mean(r)) / s

        The statistic D is the largest gap between the empirical distribution function, which steps from $$(i - 1) / n$$
        to $$i / n$$ at the i-th smallest return, and the normal distribution function $$Phi$$:

        - D = max(max(i / n - Phi(z_i)), max(Phi(z_i) - (i - 1) / n))

        A large D, with a p-value below the significance level, rejects normality. The p-value comes from the
        approximation of Dallal and Wilkinson (1986) where that is at most 0.10 and from simulated normal samples
        otherwise. The largest gap tends to lie in the middle of the distribution, so the test gives fat tails no extra
        weight.

        The D'Agostino-Pearson Test (D'Agostino and Pearson, 1973) combines the skewness and the kurtosis of the returns
        into one omnibus statistic. Like the Jarque-Bera test it asks whether the returns are as symmetric and as
        thin-tailed as a normal sample, but it first transforms each moment into a standard normal variable, so it stays
        valid in small samples where the chi-squared approximation of the Jarque-Bera test does not.

        The formula for the D'Agostino-Pearson Test starts from the sample skewness $$sqrt(b_1)$$ and the sample kurtosis
        $$b_2$$, with $$m_k$$ the k-th central moment of the returns (with n in the denominator):

        - sqrt(b_1) = m_3 / m_2^(3 / 2)
        - b_2 = m_4 / m_2^2

        Each moment is then turned into a standard normal variable under normality: the skewness into $$Z_1$$ by the
        transformation of D'Agostino (1970) and the kurtosis into $$Z_2$$ by that of Anscombe and Glynn (1983). The
        statistic $$K^2$$ sums their squares:

        - K^2 = Z_1^2 + Z_2^2

        Under normality $$K^2$$ is chi-squared with 2 degrees of freedom. A large $$K^2$$, with a p-value below the
        significance level, rejects normality, and $$Z_1$$ and $$Z_2$$ show whether the skewness or the tails cause it. A
        distribution with the skewness and kurtosis of the normal but another shape passes the test.

        For more information about the methods, see the following papers:

        - Shapiro-Wilk Test: Shapiro, S.S. and Wilk, M.B. (1965). "An Analysis of Variance Test for Normality (Complete
        Samples)." Biometrika, 52(3/4), 591-611.
        - Shapiro-Wilk Test: Royston, P. (1992). "Approximating the Shapiro-Wilk W-test for non-normality." Statistics
        and Computing, 2(3), 117-119.
        - Shapiro-Wilk Test: Royston, P. (1995). "Remark AS R94: A Remark on Algorithm AS 181: The W-test for
        Normality." Journal of the Royal Statistical Society, Series C (Applied Statistics), 44(4), 547-551.
        - Anderson-Darling Test: Anderson, T.W. and Darling, D.A. (1952). "Asymptotic Theory of Certain 'Goodness of
        Fit' Criteria Based on Stochastic Processes." Annals of Mathematical Statistics, 23(2), 193-212.
        - Anderson-Darling Test: Anderson, T.W. and Darling, D.A. (1954). "A Test of Goodness of Fit." Journal of the
        American Statistical Association, 49(268), 765-769.
        - Anderson-Darling Test: D'Agostino, R.B. and Stephens, M.A. (1986). "Goodness-of-Fit Techniques." Marcel
        Dekker, New York.
        - Lilliefors Test: Lilliefors, H.W. (1967). "On the Kolmogorov-Smirnov Test for Normality with Mean and Variance
        Unknown." Journal of the American Statistical Association, 62(318), 399-402.
        - Lilliefors Test: Dallal, G.E. and Wilkinson, L. (1986). "An Analytic Approximation to the Distribution of
        Lilliefors's Test Statistic for Normality." The American Statistician, 40(4), 294-296.
        - D'Agostino-Pearson Test: D'Agostino, R.B. and Pearson, E.S. (1973). "Tests for Departure from Normality.
        Empirical Results for the Distributions of b₂ and √b₁." Biometrika, 60(3), 613-622.
        - D'Agostino-Pearson Test: D'Agostino, R.B. (1970). "Transformation to Normality of the Null Distribution of
        g1." Biometrika, 57(3), 679-681.
        - D'Agostino-Pearson Test: Anscombe, F.J. and Glynn, W.J. (1983). "Distribution of the Kurtosis Statistic b₂ for
        Normal Samples." Biometrika, 70(1), 227-234.

        Also known as:
        - Shapiro-Wilk Test: Shapiro-Wilk W test, SW test
        - Anderson-Darling Test: AD test, Anderson-Darling A-squared test
        - Lilliefors Test: Kolmogorov-Smirnov normality test, KS normality test
        - D'Agostino-Pearson Test: D'Agostino K-squared test, omnibus normality test

        Referenced against:
        - scipy, shapiro (Shapiro-Wilk Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html
        - statsmodels, normal_ad (Anderson-Darling Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.normal_ad.html
        - scipy, anderson (Anderson-Darling Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson.html
        - statsmodels, lilliefors (Lilliefors Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.lilliefors.html
        - scipy, normaltest (D'Agostino-Pearson Test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.normaltest.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            method (str, optional): The test. Options are: "shapiro_wilk" (Shapiro-Wilk Test),
                "anderson_darling" (Anderson-Darling Test), "lilliefors" (Lilliefors Test),
                "dagostino_pearson" (D'Agostino-Pearson Test). Defaults to "shapiro_wilk".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The statistic of the test and its p-value per asset, and for the
            D'Agostino-Pearson test the skewness and kurtosis z-scores.

        Notes:
        - Each asset is tested on its own returns. The Shapiro-Wilk p-value is Royston's
        approximation, which he validated up to 5,000 observations; the Lilliefors p-values above
        0.10 are simulated with a fixed seed, so they repeat exactly but carry a simulation error
        of about 0.005.
        - The Jarque-Bera test is `get_jarque_bera_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "BTCUSD", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_normality_test(period="monthly", method="anderson_darling")
        ```

        Which returns:

        |                            |   ^GSPC |   BTCUSD |    TLT |
        |:---------------------------|--------:|---------:|-------:|
        | Anderson-Darling Statistic |  0.6091 |   0.5914 | 0.2218 |
        | P-Value                    |  0.1083 |   0.1174 | 0.8223 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = normality_model.get_normality_test(returns, method=method)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_runs_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        cutoff: str = "mean",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Wald-Wolfowitz runs test of every asset's returns: whether returns above
        and below their mean (or median, or zero) follow each other at random.

        The runs test of Wald and Wolfowitz asks whether returns above and below a cutoff, such as their mean, their
        median or zero, follow each other at random: the null hypothesis is that their order is random, the
        alternative that it is not. A run is a stretch of consecutive returns on the same side of the cutoff. Unlike
        the Ljung-Box test, the runs test only looks at the side of each return, not its size, so a few large returns
        do not drive it.

        The test compares the number of runs with the number a random order of the same returns is expected to give.

        The formula for the runs test is as follows:

        - n = n_1 + n_2
        - E(R) = 2 * n_1 * n_2 / n + 1
        - var(R) = 2 * n_1 * n_2 * (2 * n_1 * n_2 - n) / (n^2 * (n - 1))
        - Z = (R - E(R)) / sqrt(var(R))
        - P Value = 2 * (1 - Phi(abs(Z)))

        Where $$n_1$$ and $$n_2$$ are the numbers of returns above and below the cutoff (returns equal to it are left out)
        and R is the number of runs. Z is standard normal under the null hypothesis, with $$Phi$$ its distribution
        function.

        Fewer runs than expected (a negative Z) mean that returns stay on one side for a while (momentum, trends),
        more runs (a positive Z) that they alternate (mean reversion). A p-value below the chosen significance level
        rejects a random order.

        For more information about the method, see the following paper:

        - Wald, A. and Wolfowitz, J. (1940). "On a Test Whether Two Samples are from the Same
        Population." The Annals of Mathematical Statistics, 11(2), 147-162.

        Also known as: Wald-Wolfowitz test, runs test for randomness, sign runs test.

        Referenced against:
        - statsmodels, runstest_1samp: https://www.statsmodels.org/stable/generated/statsmodels.sandbox.stats.runs.runstest_1samp.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            cutoff (str, optional): The value that splits the returns. Options are: "mean" (the
                mean return), "median" (the median return), "zero" (up and down moves). Defaults to
                "mean".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The runs, the expected runs, the Z-statistic, its p-value and the returns
            above and below the cutoff per asset.

        Notes:
        - The statistic has no continuity correction, as R's tseries runs.test; statsmodels
        applies one below 50 observations by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "BTCUSD", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_runs_test(cutoff="zero")
        ```

        Which returns:

        |                    |    ^GSPC |   BTCUSD |     TLT |
        |:-------------------|---------:|---------:|--------:|
        | Runs               | 632      | 974      | 647     |
        | Expected Runs      | 624.325  | 913.487  | 626.324 |
        | Z-Statistic        |   0.4362 |   2.8338 |   1.17  |
        | P-Value            |   0.6627 |   0.0046 |   0.242 |
        | Observations Above | 675      | 909      | 615     |
        | Observations Below | 579      | 916      | 636     |
        """
        check_option("cutoff", cutoff, independence_model.RUNS_CUTOFFS)
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = independence_model.get_runs_test(returns, cutoff=cutoff)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_bds_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        dimension: int = 2,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the BDS test of every asset's returns: whether they are independent and
        identically distributed, against any kind of dependence, linear or nonlinear.

        The BDS test of Brock, Dechert, Scheinkman and LeBaron asks whether returns are independent and identically
        distributed: the null hypothesis is that they are, the alternative is any kind of dependence, linear or
        nonlinear. Tests of autocorrelation only see linear dependence, and returns with no autocorrelation can still
        fail this test through volatility clustering, which makes calm and turbulent stretches resemble each other.

        The test counts how often two stretches of m consecutive returns are close to each other and compares that
        with what independent returns would give.

        The formula for the BDS test is as follows:

        - C_m = 2 / (n_m * (n_m - 1)) * sum(prod(j=0..m-1, I_{s+j,t+j}))
        - K = sum(t=1..n, c_t^2 - c_t) / (n * (n - 1) * (n - 2))
        - sigma_m^2 = 4 * (K^m + 2 * sum(j=1..m-1, K^(m - j) * C^(2 * j)) + (m - 1)^2 * C^(2 * m) - m^2 * K * C^(2 * m - 2))
        - W = sqrt(n_m) * (C_m - C_{1,m}^m) / sigma_m
        - P Value = 2 * (1 - Phi(abs(W)))

        Where r are the n returns and m is the embedding dimension, with $$n_m = n - m + 1$$ stretches of m returns.
        $$I_{s,t}$$ is 1 when $$abs(r_s - r_t) < epsilon$$ and 0 otherwise, so it marks two returns closer than the
        distance $$epsilon$$, which is 1.5 times their standard deviation (with $$n - 1$$ in the denominator), the middle
        of the 0.5 to 2 BDS recommend. The sum of $$C_m$$ runs over all pairs $$s < t$$, and $$c_t$$ is the number of
        returns within $$epsilon$$ of $$r_t$$, the sum of $$I_{s,t}$$ over every s other than t. $$C_{1,m}$$ is $$C_m$$
        for single returns ($$m = 1$$) over the last $$n_m$$ returns and C is $$C_1$$ over all n returns. W is standard
        normal under independence, with $$Phi$$ its distribution function.

        A large W (low p-value) rejects independence. Applied to the standardized residuals of a GARCH model, a pass
        means the model captured the dependence.

        For more information about the method, see the following papers:

        - Brock, W.A., Dechert, W.D., Scheinkman, J.A. and LeBaron, B. (1996). "A Test for
        Independence Based on the Correlation Dimension." Econometric Reviews, 15(3), 197-235.
        - Kanzler, L. (1999). "Very Fast and Correctly Sized Estimation of the BDS Statistic."
        Working paper, University of Oxford.

        Also known as: Brock-Dechert-Scheinkman test, BDS independence test.

        Referenced against:
        - statsmodels, bds: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.bds.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            dimension (int, optional): The embedding dimension m, the length of the stretches
                compared, at least 2. Defaults to 2.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The BDS statistic, its p-value, the correlation integrals of dimension m
            and 1 and ε per asset.

        Notes:
        - The test compares every pair of returns, so its memory and time grow with the square of
        the number of returns: ten years of daily returns make about 3 million pairs.
        - `independence_model.get_bds_test` takes another distance ε.
        - The normal approximation needs a few hundred observations; with fewer, the test rejects
        too often.
        - m is the dimension (2 by default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "BTCUSD", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_bds_test(dimension=3)
        ```

        Which returns:

        |                                    |   ^GSPC |   BTCUSD |    TLT |
        |:-----------------------------------|--------:|---------:|-------:|
        | BDS Statistic                      |  7.7837 |   5.9472 | 5.1111 |
        | P-Value                            |  0      |   0      | 0      |
        | Correlation Integral               |  0.4695 |   0.4688 | 0.3911 |
        | Correlation Integral (Dimension 1) |  0.7604 |   0.7646 | 0.7211 |
        | Epsilon                            |  0.016  |   0.0462 | 0.0152 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = independence_model.get_bds_test(returns, dimension=dimension)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_ljung_box_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        lags: int = 10,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        weighted: bool = False,
        method: Literal["ljung_box", "box_pierce"] = "ljung_box",
    ) -> pd.DataFrame:
        """
        Calculate the Ljung-Box test: whether every asset's returns are autocorrelated up to a
        number of lags, the Box-Pierce test it refines, or their weighted versions of Fisher and
        Gallagher (2012).

        The Ljung-Box Test (Ljung and Box, 1978) is a portmanteau test: it asks whether a series is autocorrelated at
        any of the first h lags at once. The null hypothesis is that every autocorrelation up to lag h is zero, the
        alternative that at least one is not. Testing the lags one by one would find a significant one by chance among
        many; a portmanteau test sums the squared autocorrelations into one statistic instead. Such a test serves both
        as a test of predictability (whether past returns say anything about the next one, as they would not for a
        random walk) and as a check of a fitted model, whose residuals should no longer be autocorrelated. A p-value
        below the chosen significance level (such as 0.05) rejects the absence of autocorrelation; a higher p-value
        means no autocorrelation is found up to that lag.

        The Ljung-Box Test refines the Box-Pierce Test, whose statistic is too small in short samples, so that it
        rejects too rarely: scaling each lag brings the distribution of the statistic close to its chi-squared limit in
        moderate samples.

        The formula for the Ljung-Box Test starts from the sample autocorrelation $$rho_k$$ of the n returns $$r_t$$ at
        lag k, the covariance of each return with the one k periods earlier divided by the variance:

        - rho_k = sum(t=k+1..n, (r_t - mean(r)) * (r(t-k) - mean(r))) / sum(t=1..n, (r_t - mean(r))^2)

        The statistic Q sums the squared autocorrelations up to lag h, each scaled by $$(n + 2) / (n - k)$$:

        - Q = n * (n + 2) * sum(k=1..h, rho_k^2 / (n - k))
        - p_Q = 1 - ChiSquaredCDF(Q, h)

        Under the null hypothesis Q is chi-squared with h degrees of freedom, which gives its p-value $$p_Q$$. The
        weighted version of Fisher and Gallagher (2012) gives lag k the weight $$(h - k + 1) / h$$, so the first lags
        count most and a test over many lags is not diluted by the later ones:

        - Q_W = n * (n + 2) * sum(k=1..h, ((h - k + 1) / h) * rho_k^2 / (n - k))
        - p_W = 1 - GammaCDF(Q_W, Shape, Scale)
        - Shape = 3 * (h + 1)^2 * h / (4 * (2 * h^2 + 3 * h + 1))
        - Scale = 2 * (2 * h^2 + 3 * h + 1) / (3 * h * (h + 1))

        Where $$p_W$$ is the p-value of $$Q_W$$ from the Gamma distribution, whose Shape and Scale give it the mean and
        the variance of $$Q_W$$.

        A large Q, with a p-value below the significance level, means the returns are autocorrelated. The result depends
        on h:
        a few lags miss a slow pattern and many lags dilute a short one, which the weighted version counters. The test
        only sees linear dependence: returns without autocorrelation can still cluster in volatility, which shows in the
        test on squared returns or the ARCH LM test.

        The Box-Pierce Test (Box and Pierce, 1970) is the original portmanteau test, introduced to check the residuals
        of ARIMA models: if the model has captured the dependence, the residual autocorrelations are small and their
        squared sum behaves like a chi-squared variable.

        The formula for the Box-Pierce Test starts from the sample autocorrelation $$rho_k$$ of the n returns $$r_t$$ at
        lag k, the covariance of each return with the one k periods earlier divided by the variance:

        - rho_k = sum(t=k+1..n, (r_t - mean(r)) * (r(t-k) - mean(r))) / sum(t=1..n, (r_t - mean(r))^2)

        The statistic $$Q_BP$$ is n times the sum of the squared autocorrelations up to lag h:

        - Q_BP = n * sum(k=1..h, rho_k^2)
        - p_BP = 1 - ChiSquaredCDF(Q_BP, h)

        Under the null hypothesis $$Q_BP$$ is chi-squared with h degrees of freedom, which gives its p-value $$p_BP$$. The
        weighted version of Fisher and Gallagher (2012) gives lag k the weight $$(h - k + 1) / h$$, so the first lags
        count most:

        - Q_{BP,W} = n * sum(k=1..h, ((h - k + 1) / h) * rho_k^2)
        - p_{BP,W} = 1 - GammaCDF(Q_{BP,W}, Shape, Scale)
        - Shape = 3 * (h + 1)^2 * h / (4 * (2 * h^2 + 3 * h + 1))
        - Scale = 2 * (2 * h^2 + 3 * h + 1) / (3 * h * (h + 1))

        Where $$p_{BP,W}$$ is the p-value of $$Q_{BP,W}$$ from the Gamma distribution, whose Shape and Scale give it the
        mean and the variance of $$Q_{BP,W}$$.

        A large $$Q_BP$$, with a p-value below the significance level, means the returns are autocorrelated. In short
        samples the statistic is smaller than its chi-squared distribution assumes, so the test rejects too rarely; the
        Ljung-Box Test corrects that and gives nearly the same value in long samples.

        For more information about the methods, see the following papers:

        - Ljung-Box Test: Ljung, G.M., & Box, G.E.P. (1978). "On a Measure of Lack of Fit in Time Series Models."
        Biometrika, 65(2), 297-303.
        - Box-Pierce Test: Box, G.E.P. and Pierce, D.A. (1970). "Distribution of Residual Autocorrelations in
        Autoregressive-Integrated Moving Average Time Series Models." Journal of the American Statistical Association,
        65(332), 1509-1526.
        - Ljung-Box Test, Box-Pierce Test: Fisher, T.J. and Gallagher, C.M. (2012). "New Weighted Portmanteau Statistics
        for Time Series Goodness of Fit Testing." Journal of the American Statistical Association, 107(498), 777-787.

        Also known as:
        - Ljung-Box Test: Ljung-Box Q test, LB test, Q statistic, portmanteau test, weighted Ljung-Box test
        - Box-Pierce Test: Box-Pierce Q test, weighted Box-Pierce test

        Referenced against:
        - statsmodels, acorr_ljungbox (Ljung-Box Test, Box-Pierce Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
        - rugarch (R), Weighted.Box.test (Ljung-Box Test): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L1056

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            lags (int, optional): The number of lags to test for autocorrelation up to. Defaults to 10.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            weighted (bool, optional): Whether to calculate the weighted test of Fisher and
                Gallagher (2012). Defaults to False.
            method (str, optional): The statistic. Options are: "ljung_box" (Ljung-Box Test),
                "box_pierce" (Box-Pierce Test). Defaults to "ljung_box".

        Returns:
            pd.DataFrame: The Ljung-Box or Box-Pierce statistic (weighted or not) and its p-value
            per asset.

        Notes:
        - The weighted Ljung-Box test is the one R's rugarch reports for a fitted GARCH model, and h is
        `lags` (10 by default). The degrees of freedom are not reduced for estimated parameters, as the
        test runs on the returns rather than on the residuals of a fitted model.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["WMT", "COST", "TGT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_ljung_box_test()
        ```

        Which returns:

        |                     |     WMT |    COST |     TGT |
        |:--------------------|--------:|--------:|--------:|
        | Ljung-Box Statistic | 12.9146 | 10.9639 | 12.0004 |
        | P-Value             |  0.2285 |  0.3603 |  0.285  |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        check_option("method", method, ("ljung_box", "box_pierce"))

        result = diagnostics_model.get_ljung_box_test(
            returns, lags=lags, weighted=weighted, method=method
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_variance_ratio_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        q: int = 2,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        method: Literal[
            "lo_mackinlay",
            "chow_denning",
            "wright_rank",
            "wright_rank_score",
            "wright_sign",
        ] = "lo_mackinlay",
    ) -> pd.DataFrame:
        """
        Calculate the Lo-MacKinlay Variance Ratio test: whether every asset's returns follow a
        random walk, or trend (momentum) or mean-revert over several periods, or its
        multiple-horizon (Chow-Denning) and rank and sign (Wright) versions.

        A variance ratio test asks whether prices follow a random walk: if returns are uncorrelated, the variance of
        returns over q periods is q times the variance of single-period returns, and their ratio is 1. The null
        hypothesis is that random walk, the alternative that returns are autocorrelated over the horizon. A ratio above
        1 means that moves tend to continue (momentum, trending), a ratio below 1 that they tend to reverse (mean
        reversion). The ratio sums up the autocorrelations of all lags up to q in one number, which makes it more
        powerful against slow, persistent patterns than a test of a single autocorrelation. A p-value below the chosen
        significance level (such as 0.05) rejects the random walk; a higher p-value means the returns are consistent
        with it at that horizon.

        The Lo-MacKinlay Variance Ratio Test (Lo and MacKinlay, 1988) compares the variance of overlapping q-period
        returns with q times the variance of single-period returns. Lo and MacKinlay use overlapping sums, which keep
        more observations than adding up non-overlapping blocks, and give a statistic that stays valid when volatility
        changes over time, where earlier tests of the random walk assumed a constant variance.

        The formula for the Lo-MacKinlay Variance Ratio Test starts from the variance of the n single-period returns
        $$r_t$$ around their mean $$mu$$:

        - sigma_1^2 = sum(t=1..n, (r_t - mu)^2) / (n - 1)

        It then takes the variance of the overlapping q-period returns, the sums of q consecutive returns, around q
        times the mean, with the unbiased divisor m of Lo and MacKinlay:

        - sigma_q^2 = sum(t=q..n, (sum(j=0..q-1, r(t-j)) - q * mu)^2) / m
        - m = q * (n - q + 1) * (1 - q / n)

        The variance ratio divides the two:

        - VR(q) = sigma_q^2 / sigma_1^2

        Under a constant volatility the statistic $$z(q)$$ divides the distance of the ratio from 1 by its asymptotic
        standard deviation $$sqrt(phi(q))$$:

        - z(q) = (VR(q) - 1) / sqrt(phi(q))
        - phi(q) = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)

        The heteroskedasticity-robust statistic z*(q), written $$z_het(q)$$, estimates the variance of each
        autocorrelation at the lags k below q from the products of squared deviations, $$delta(k)$$, and weighs them into
        $$theta(q)$$, so that it stays valid when volatility clusters:

        - delta(k) = n * sum(t=k+1..n, (r_t - mu)^2 * (r(t-k) - mu)^2) / (sum(t=1..n, (r_t - mu)^2))^2
        - theta(q) = sum(k=1..q-1, 4 * (1 - k / q)^2 * delta(k))
        - z_het(q) = sqrt(n) * (VR(q) - 1) / sqrt(theta(q))

        Both statistics are standard normal under the null hypothesis, and each p-value is two-sided, with $$Phi$$ the
        standard normal distribution function and z either statistic:

        - P Value = 2 * (1 - Phi(abs(z)))

        A ratio above 1 with a p-value below the significance level points to momentum, a ratio below 1 to mean
        reversion. When returns cluster in volatility, $$z(q)$$ rejects the random walk too often; the robust
        z*(q) is the safer reading for returns. The answer depends on q: returns can be close to a random walk at one
        horizon and not at another.

        The Chow-Denning Test (Chow and Denning, 1993) tests the variance ratios of several horizons at once. Running
        the Lo-MacKinlay Variance Ratio Test at many horizons and keeping the most significant one overstates the
        evidence, as one of many tests rejects by chance. The Chow-Denning Test controls for that search: its null
        hypothesis is that the variance ratio is 1 at every horizon, its alternative that it differs from 1 at one or
        more of them.

        The formula for the Chow-Denning Test takes the heteroskedasticity-robust Lo-MacKinlay statistic $$z_het(q)$$ at
        the horizons q of 2, 4, 8 and 16 periods, where $$z_het(q)$$ is the distance from 1 of the ratio of the variance
        of q-period returns to q times the variance of single-period returns, divided by its heteroskedasticity-robust
        standard deviation. The statistic CD is the largest in absolute value:

        - CD = max(abs(z_het(2)), abs(z_het(4)), abs(z_het(8)), abs(z_het(16)))

        Its p-value comes from the studentized maximum modulus distribution of Chow and Denning (1993) over the four
        horizons. The horizons overlap, so their statistics are correlated: the correlation comes from the same
        autocorrelations of the squared deviations that make up the robust statistics (Lo and MacKinlay, 1988). The
        p-value is one minus the probability that all four statistics lie within plus or minus CD, computed exactly for
        the multivariate normal distribution with that correlation.

        A p-value below the significance level rejects the random walk at one or more of the horizons; the horizon with
        the largest statistic shows where, and the sign of its variance ratio whether it is momentum or mean reversion.

        The Wright Rank Test (R1) of Wright (2000) is the variance ratio test on the ranks of the returns instead of the
        returns themselves. The Lo-MacKinlay Variance Ratio Test relies on a normal approximation that can be poor in
        small samples and with fat tails. Under independence every ordering of the ranks is equally likely, so the
        distribution of the statistic is known exactly in any sample, and a few extreme returns cannot dominate it.

        The formula for the Wright Rank Test first replaces each of the n returns $$r_t$$ by its rank among them,
        $$Rank(r_t)$$, from 1 for the smallest to n for the largest, and standardizes the ranks to a mean of 0 and a
        variance of 1:

        - x_t = (Rank(r_t) - (n + 1) / 2) / sqrt((n - 1) * (n + 1) / 12)

        The statistic $$R_1$$ is the variance ratio of these standardized ranks: the variance of the sums of q consecutive
        values over q times the variance of a single value, minus 1 and divided by its standard deviation
        $$sqrt(phi(q))$$:

        - R_1 = (sum(t=q..n, sum(j=0..q-1, x(t-j))^2) / m / (sum(t=1..n, x_t^2) / (n - 1)) - 1) / sqrt(phi(q))
        - m = q * (n - q + 1) * (1 - q / n)
        - phi(q) = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)

        The variance ratio of the ranks is $$1 + R_1 * sqrt(phi(q))$$. The p-value is two-sided and comes from the exact
        distribution of $$R_1$$ under independence, simulated by ordering the ranks at random. A positive statistic with a
        p-value below the significance level points to momentum, a negative one to mean reversion. The ranks keep the
        order of the returns but not their size, so the test is exact only for independent returns with a constant
        distribution: volatility clustering on its own can lead it to reject.

        The Wright Rank Score Test (R2) of Wright (2000) is the variance ratio test on the normal scores of the ranks of
        the returns: each rank is mapped to the normal quantile at its position. Like the Wright Rank Test it has an
        exact distribution in any sample and is robust to extreme returns, and the normal scores make it close to the
        Lo-MacKinlay Variance Ratio Test in power when returns are close to normal.

        The formula for the Wright Rank Score Test first replaces each of the n returns $$r_t$$ by its rank among them,
        $$Rank(r_t)$$, from 1 for the smallest to n for the largest, and maps it to the standard normal quantile at that
        position, with InverseNormal the inverse of the standard normal distribution function:

        - x_t = InverseNormal(Rank(r_t) / (n + 1))

        The statistic $$R_2$$ is the variance ratio of these scores: the variance of the sums of q consecutive values over
        q times the variance of a single value, minus 1 and divided by its standard deviation $$sqrt(phi(q))$$:

        - R_2 = (sum(t=q..n, sum(j=0..q-1, x(t-j))^2) / m / (sum(t=1..n, x_t^2) / (n - 1)) - 1) / sqrt(phi(q))
        - m = q * (n - q + 1) * (1 - q / n)
        - phi(q) = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)

        The variance ratio of the scores is $$1 + R_2 * sqrt(phi(q))$$. The p-value is two-sided and comes from the exact
        distribution of $$R_2$$ under independence, simulated by ordering the scores at random. A positive statistic with
        a p-value below the significance level points to momentum, a negative one to mean reversion. Like the Wright Rank
        Test, it assumes independent returns with a constant distribution, so volatility clustering on its own can lead it
        to reject.

        The Wright Sign Test (S1) of Wright (2000) is the variance ratio test on the signs of the returns. A sign is +1
        or -1 whatever the size of the return, so the test is exact in any sample and, unlike the rank tests, stays
        valid when volatility clusters: it only needs returns that are as likely to rise as to fall, whatever their
        past.

        The formula for the Wright Sign Test first replaces each return $$r_t$$ by its sign:

        - s_t = sign(r_t - m_r)

        Where $$m_r$$ is the median of the returns; a return equal to the median counts as -1.

        The statistic $$S_1$$ is the variance ratio of the signs over the n periods: the variance of the sums of q
        consecutive signs over q times the variance of a single sign, minus 1 and divided by its standard deviation
        $$sqrt(phi(q))$$:

        - S_1 = (sum(t=q..n, sum(j=0..q-1, s(t-j))^2) / m / (sum(t=1..n, s_t^2) / (n - 1)) - 1) / sqrt(phi(q))
        - m = q * (n - q + 1) * (1 - q / n), with the signs centred on their mean
        - phi(q) = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)

        The variance ratio of the signs is $$1 + S_1 * sqrt(phi(q))$$. The p-value is two-sided and comes from the exact
        distribution of $$S_1$$ when every sign is +1 or -1 with equal probability, simulated with random signs. A
        positive statistic with a p-value below the significance level means rises follow rises and falls follow falls
        more often than chance. The signs ignore the size of the returns, which costs power. Measuring them against
        the median keeps a drift from making rises more likely than falls.

        For more information about the methods, see the following papers:

        - Lo-MacKinlay Variance Ratio Test, Chow-Denning Test: Lo, A.W., & MacKinlay, A.C. (1988). "Stock Market Prices
        Do Not Follow Random Walks: Evidence from a Simple Specification Test." Review of Financial Studies, 1(1),
        41-66.
        - Chow-Denning Test: Chow, K.V. and Denning, K.C. (1993). "A Simple Multiple Variance Ratio Test." Journal of
        Econometrics, 58(3), 385-401.
        - Wright Rank Test, Wright Rank Score Test, Wright Sign Test: Wright, J.H. (2000). "Alternative Variance-Ratio
        Tests Using Ranks and Signs." Journal of Business & Economic Statistics, 18(1), 1-9.

        Also known as:
        - Lo-MacKinlay Variance Ratio Test: VR test, Lo-MacKinlay test
        - Chow-Denning Test: Chow-Denning multiple variance ratio test, multiple variance ratio test, CD test
        - Wright Rank Test: R1 test, Wright's rank test, rank variance ratio test
        - Wright Rank Score Test: R2 test, Wright's rank score test
        - Wright Sign Test: S1 test, Wright's sign test, sign variance ratio test

        Referenced against:
        - arch, VarianceRatio (Lo-MacKinlay Variance Ratio Test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.VarianceRatio.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            q (int, optional): The number of periods to sum returns over (not used by the
                Chow-Denning test). Defaults to 2.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The test. Options are: "lo_mackinlay" (Lo-MacKinlay Variance Ratio
                Test), "chow_denning" (Chow-Denning Test, the horizons 2, 4, 8 and 16 at once), "wright_rank"
                (Wright Rank Test, R1), "wright_rank_score" (Wright Rank Score Test, R2), "wright_sign" (Wright
                Sign Test, S1). Defaults to "lo_mackinlay".

        Returns:
            pd.DataFrame: The Variance Ratio, the homoskedastic test statistic and its p-value,
            and the heteroskedasticity-robust test statistic and its p-value per asset; the
            Chow-Denning statistic, its p-value and the horizon behind it; or Wright's variance
            ratio, statistic and p-value.

        Notes:
        - q is `q` (2 by default); the Chow-Denning Test always uses the horizons 2, 4, 8 and 16.
        - The p-values of the Wright tests are simulated with 2,000 random orderings of the ranks (or random
        signs) with a fixed seed, so they repeat exactly.
        - `get_arch_lm_test` shows whether a series has the volatility clustering under which the
        homoskedastic statistic rejects too often.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLE", "XLF", "XLK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_variance_ratio_test()
        ```

        Which returns:

        |                                 |    XLE |    XLF |     XLK |
        |:--------------------------------|-------:|-------:|--------:|
        | Variance Ratio                  | 1.0251 | 1.0249 |  0.961  |
        | Variance Ratio Statistic        | 0.8888 | 0.8803 | -1.3798 |
        | P-Value                         | 0.3741 | 0.3787 |  0.1677 |
        | Robust Variance Ratio Statistic | 0.6243 | 0.6249 | -0.9691 |
        | Robust P-Value                  | 0.5325 | 0.532  |  0.3325 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        check_option(
            "method",
            method,
            (
                "lo_mackinlay",
                "chow_denning",
                "wright_rank",
                "wright_rank_score",
                "wright_sign",
            ),
        )

        result = diagnostics_model.get_variance_ratio_test(returns, q=q, method=method)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_cusum_test(
        self,
        period: str | None = None,
        within_period: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        method: Literal[
            "ols", "recursive", "chu_stinchcombe_white", "cusum_of_squares"
        ] = "ols",
        time_series: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate a CUSUM test: whether the mean of every asset's returns stayed stable over time
        or broke at some point.

        A CUSUM test asks whether a series stayed stable over time: the null hypothesis is that its mean (or its
        variance) did not change over the sample, the alternative that it changed at some date that is not known in
        advance. A test at a given date, such as the Chow test, needs that date; a CUSUM test cumulates the deviations
        from the stable model instead, and a break makes the cumulative sum drift away from where it would stay without
        one. A break in the mean return, from a change of regime, a merger or a new policy, makes any model fitted over
        the whole sample describe neither part well.

        The OLS-CUSUM Test (Ploberger and Krämer, 1992) cumulates the residuals of the model fitted on the whole sample,
        here the deviations of the returns from their mean. The CUSUM test of Brown, Durbin and Evans (1975) was built
        on recursive residuals; Ploberger and Krämer showed that the ordinary least squares residuals give a valid test
        as well, with the supremum of a Brownian bridge as its limit.

        The formula for the OLS-CUSUM Test starts from the residuals of the n returns $$r_t$$ around their mean and their
        standard deviation, with $$n - 1$$ in the denominator for the one estimated mean:

        - hat(e_t) = r_t - mean(r)
        - hat(sigma)^2 = sum(t=1..n, hat(e_t)^2) / (n - 1)

        The statistic is the largest absolute value, over the dates j, of the cumulative sum of the residuals up to j,
        scaled by $$hat(sigma) * sqrt(n)$$:

        - CUSUM_OLS = max(abs(sum(t=1..j, hat(e_t)))) / (hat(sigma) * sqrt(n))

        Under a stable mean the scaled path behaves like a Brownian bridge, which starts and ends at zero, and the
        p-value is the probability that the largest absolute value of a Brownian bridge exceeds the statistic (the
        Kolmogorov distribution):

        - P Value = 2 * sum(k=1..Infinity, (-1)^(k-1) * exp(-2 * k^2 * CUSUM_OLS^2))

        A p-value below the chosen significance level (such as 0.05) rejects a stable mean; so does a statistic above
        the critical values Ploberger and Krämer (1992) tabulate, 1.63 at 1%, 1.36 at 5% and 1.22 at 10%. The date of
        the largest deviation points to where the mean shifted. The path returns to zero at the end of the sample, so a
        break close to the start or the end leaves little trace.

        The Recursive CUSUM Test (Brown, Durbin and Evans, 1975) cumulates the recursive residuals: the one-step-ahead
        forecast errors of the mean return, each made from the returns before it only. Under a stable mean these errors
        are independent with a constant variance, so their cumulative sum behaves like a Brownian motion; after a break
        the errors share a sign and the path drifts out of two lines that widen with time. It reacts to a break late in
        the sample better than the OLS-CUSUM Test, which compares every return with the mean of the whole sample.

        The formula for the Recursive CUSUM Test starts from the recursive residual $$w_t$$ of every return $$r_t$$ from
        the second on: its distance from $$M(t-1)$$, the mean of the $$t - 1$$ returns before it, scaled by the standard
        error of that forecast:

        - w_t = (r_t - M(t-1)) / sqrt(1 + 1 / (t - 1))

        The path $$W_j$$ cumulates the residuals up to date j and divides them by their standard deviation
        $$hat(sigma_w)$$ over the $$n - 1$$ residuals:

        - hat(sigma_w)^2 = sum(t=2..n, w_t^2) / (n - 1)
        - W_j = sum(t=2..j, w_t) / hat(sigma_w)

        The statistic is the largest multiple of the boundary $$sqrt(n - 1) + 2 * (j - 1) / sqrt(n - 1)$$, two lines that
        widen with time, that the path reaches:

        - CUSUM_Rec = max(abs(W_j) / (sqrt(n - 1) + 2 * (j - 1) / sqrt(n - 1)))

        The p-value is the probability that a Brownian motion crosses the boundary at that multiple, with $$Phi$$ the
        standard normal distribution function:

        - P Value = 2 * (1 - Phi(3 * CUSUM_Rec) + exp(-4 * CUSUM_Rec^2) * Phi(CUSUM_Rec))

        A p-value below the significance level rejects a stable mean; so does a statistic above the critical values of
        Brown, Durbin and Evans (1975), 1.143 at 1%, 0.948 at 5% and 0.850 at 10%. The first recursive residuals rest on
        few returns, so the path is noisy at the start of the sample.

        The Chu-Stinchcombe-White Test (Chu, Stinchcombe and White, 1996) monitors a series for a structural change as
        new observations arrive. In the form López de Prado (2018) uses on prices, it asks whether the log price has
        risen by more since an earlier date than a random walk with the volatility up to now allows. It is one-sided, a
        test for a rise such as a breakout or a bubble, and as every date only uses the returns up to it, it can be run
        date by date without look-ahead.

        The formula for the Chu-Stinchcombe-White Test starts from the log price $$y_t$$, the cumulative sum of the log
        returns up to date t, with $$r_i$$ the returns:

        - y_t = sum(i=1..t, ln(1 + r_i))

        It compares the rise of the log price since each earlier date n with the rise a random walk would show over the
        $$t - n$$ periods in between, with $$hat(sigma_t)^2$$ the mean of the squared changes of y up to t:

        - S_{n,t} = (y_t - y_n) / (hat(sigma_t) * sqrt(t - n))

        The statistic at date t is the largest over the earlier dates n:

        - CUSUM_CSW = max(S_{n,t})

        It is compared with the 5% critical value of Homm and Breitung (2012), which grows slowly with the distance t -
        n from the earlier date n that gives the maximum:

        - Critical Value_CSW = sqrt(4.6 + ln(t - n))

        A statistic above the critical value rejects stability: the log price has risen faster than a random walk
        allows. The test has no p-value. The 5% holds for each date on its own, so over many dates some cross the
        critical value by chance.

        The CUSUM of Squares Test (Brown, Durbin and Evans, 1975) asks whether the variance, not the mean, stayed
        stable: the cumulative sum of the squared recursive residuals grows in a straight line when the variance is
        constant and bends away from it when the variance changes. Brown, Durbin and Evans scale the deviation from that
        line for normal errors; for fat-tailed returns that version rejects far too often, and the scaling of Sansó,
        Aragó and Carrion (2004) by the variance of the squared residuals keeps it valid.

        The formula for the CUSUM of Squares Test starts from the recursive residual $$w_t$$ of every return $$r_t$$ from
        the second on: its distance from $$M(t-1)$$, the mean of the $$t - 1$$ returns before it, scaled by the standard
        error of that forecast, which leaves $$m = n - 1$$ residuals:

        - w_t = (r_t - M(t-1)) / sqrt(1 + 1 / (t - 1))

        The variance of the squared residuals, $$hat(eta)^2$$, sets the scale:

        - hat(eta)^2 = sum(t=2..n, w_t^4) / m - (sum(t=2..n, w_t^2) / m)^2

        The statistic is the largest distance between the cumulative sum of the squared residuals up to the j-th
        residual and the straight line $$j / m$$ of their total:

        - CUSUM_Sq = max(abs(sum(i=2..j+1, w_i^2) - (j / m) * sum(i=2..n, w_i^2))) / sqrt(m * hat(eta)^2)

        Under a constant variance the scaled path behaves like a Brownian bridge, and the p-value is the probability
        that the largest absolute value of a Brownian bridge exceeds the statistic:

        - P Value = 2 * sum(k=1..Infinity, (-1)^(k-1) * exp(-2 * k^2 * CUSUM_Sq^2))

        A p-value below the significance level rejects a constant variance, and the date of the largest distance points
        to where it changed. The scaling allows for fat tails but not for volatility clustering, which can still make
        the test reject more often than the significance level says.

        For more information about the methods, see the following papers:

        - OLS-CUSUM Test: Ploberger, W., & Kramer, W. (1992). "The CUSUM Test with OLS Residuals." Econometrica, 60(2),
        271-285.
        - Recursive CUSUM Test, CUSUM of Squares Test: Brown, R.L., Durbin, J. and Evans, J.M. (1975). "Techniques for
        Testing the Constancy of Regression Relationships over Time." Journal of the Royal Statistical Society, Series
        B, 37(2), 149-192.
        - Chu-Stinchcombe-White Test: Chu, C.-S.J., Stinchcombe, M. and White, H. (1996). "Monitoring Structural
        Change." Econometrica, 64(5), 1045-1065.
        - CUSUM of Squares Test: Sansó, A., Aragó, V. and Carrion, J.L. (2004). "Testing for Changes in the
        Unconditional Variance of Financial Time Series." Revista de Economía Financiera, 4, 32-53.
        - Chu-Stinchcombe-White Test: Homm, U. and Breitung, J. (2012). "Testing for Speculative Bubbles in Stock
        Markets: A Comparison of Alternative Methods." Journal of Financial Econometrics, 10(1), 198-231.
        - Chu-Stinchcombe-White Test: López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley,
        section 17.3 (17.3.2 for the Chu-Stinchcombe-White test).

        Also known as:
        - OLS-CUSUM Test: CUSUM test, CUSUM of OLS residuals test, Ploberger-Kramer test
        - Recursive CUSUM Test: CUSUM of recursive residuals, Brown-Durbin-Evans test, recursive CUSUM test
        - Chu-Stinchcombe-White Test: CSW CUSUM, CSW test
        - CUSUM of Squares Test: CUSUMSQ, CUSUM of squares

        Referenced against:
        - statsmodels, breaks_cusumolsresid (OLS-CUSUM Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.breaks_cusumolsresid.html

        Shares similar logic:
        - statsmodels, recursive_olsresiduals (Recursive CUSUM Test): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.recursive_olsresiduals.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The CUSUM test.
                Options are: "ols" (OLS-CUSUM Test, the OLS residuals), "recursive" (Recursive CUSUM Test,
                the recursive residuals), "chu_stinchcombe_white" (Chu-Stinchcombe-White Test, the log
                price), "cusum_of_squares" (CUSUM of Squares Test, the variance). Defaults to "ols".
            time_series (bool, optional): Whether to return the statistic, its critical value and
                whether stability is rejected per date (method="chu_stinchcombe_white" only, as the
                other two scale their path with the whole sample). Defaults to False.

        Returns:
            pd.DataFrame: The CUSUM statistic, its p-value, the number of observations used, the
            1%/5%/10% critical values, and whether stability is rejected at the 5% level, per
            asset; for the Chu-Stinchcombe-White CUSUM the statistic, its 5% critical value, the
            observations and the verdict at the last date, or per date. An
            asset with fewer than 10 observations has NaN values.

        Notes:
        - Unlike statsmodels' `recursive_olsresiduals`, which scales the recursive path with the
        standard deviation of the recursive residuals around their mean, the path here uses the
        residual variance of the full-sample fit, as Brown, Durbin and Evans (1975) do. The Chu-Stinchcombe-White
        statistic divides by the volatility σ̂ₜ and σ̂ₜ² averages the t - 1 squared changes, as in
        López de Prado (2018, section 17.3.2).
        - The critical value of the Chu-Stinchcombe-White test is the 5% value Homm and Breitung
        (2012) simulated; it has no p-value.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BA", "AIR.PA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # The critical values are the asymptotic Brownian Bridge boundaries, so they
        # are the same constants for every asset.
        toolkit.econometrics.get_cusum_test()
        ```

        Which returns:

        |                       |        BA |    AIR.PA |
        |:----------------------|----------:|----------:|
        | CUSUM Statistic       |    0.6789 |    0.4439 |
        | P-Value               |    0.746  |    0.9892 |
        | Observations          | 1254      | 1280      |
        | Critical Value 1%     |    1.63   |    1.63   |
        | Critical Value 5%     |    1.36   |    1.36   |
        | Critical Value 10%    |    1.22   |    1.22   |
        | Reject Stability (5%) |    0      |    0      |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._filter_benchmark(
            self._get_returns(period, within_period),
            include_benchmark=include_benchmark,
        )

        result = diagnostics_model.get_cusum_test(
            returns, method=method, time_series=time_series
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_sign_bias_test(
        self,
        period: str | None = None,
        method: str = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the sign bias test of Engle and Ng (1993): whether a fall raises the volatility
        of every asset by more than its GARCH-family model expects (sign bias), and whether large
        falls or large rises do (negative and positive size bias).

        The sign bias test of Engle and Ng (1993) asks whether a fitted volatility model responds correctly to falls
        and rises: the null hypothesis is that the squared standardized residuals do not depend on the sign or the
        size of the shock before them, the alternative that they do. A symmetric GARCH(1, 1) lets a fall and a rise of
        the same size raise the volatility equally. In equity returns falls tend to raise it by more (the leverage
        effect), so after a fall the squared standardized residuals stay larger than the model expects.

        The test regresses the squared standardized residuals on the sign and the size of the shock before them.

        The formula for the sign bias test is as follows:

        - z_t = e_t / sigma_t
        - z_t^2 = c_0 + c_1 * S_neg(t-1) + c_2 * S_neg(t-1) * e(t-1) + c_3 * S_pos(t-1) * e(t-1) + u_t
        - S_neg(t-1) = 1 if e(t-1) < 0
        - S_neg(t-1) = 0 if e(t-1) >= 0
        - S_pos(t-1) = 1 - S_neg(t-1)
        - Joint Statistic = n * R^2

        Where $$e_t$$ are the residuals of the mean model, $$sigma_t$$ the volatility of the GARCH-family model, $$z_t$$
        the standardized residuals, $$S_neg$$ and $$S_pos$$ mark a negative and a non-negative shock, and n is the number
        of observations of the regression, which is fitted by OLS. The Sign Bias, Negative Size Bias and Positive Size
        Bias are the t-statistics of $$c_1$$, $$c_2$$ and $$c_3$$, with two-sided p-values from the t-distribution with
        $$n - 4$$ degrees of freedom. The Joint Statistic is chi-squared with 3 degrees of freedom.

        A significant sign or negative size bias says the model misses the asymmetry, and an asymmetric model, such as
        GJR-GARCH or APARCH, fits better.

        For more information about the method, see the following paper:

        - Engle, R.F. and Ng, V.K. (1993). "Measuring and Testing the Impact of News on
        Volatility." The Journal of Finance, 48(5), 1749-1778.

        Also known as: Engle-Ng test, Engle-Ng sign bias test.

        Referenced against:
        - rugarch (R), signbias: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L195

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            method (str, optional): The GARCH-family model fitted to the returns, as in
                `toolkit.risk.get_garch`. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch"
                (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
                (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            distribution (str, optional): The innovation distribution of the model. Options are:
                "normal" (normal), "t" (Student-t), "skewt" (skewed Student-t of Hansen),
                "skewt_fernandez_steel" (skewed Student-t of Fernández and Steel), "ged" (generalized
                error distribution), "johnson_su" (Johnson SU). Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (the returns themselves are
                the shocks), "constant" (constant mean), "arma" (ARMA(1, 1)), "in_mean"
                (GARCH-in-mean). Defaults to "zero".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The t-statistic and p-value of the sign bias, negative size bias and
            positive size bias, the joint statistic and its p-value, and the observations of the
            regression, per asset.

        Notes:
        - Every asset is fitted on its own returns, as in `toolkit.risk.get_garch`; the
          fit takes a second or more per asset of daily returns.
        - The t-statistics reproduce those of the rugarch vignette.
        - Unlike rugarch, which reports the absolute t-statistics and a Wald statistic as the joint
          test, the signed t-statistics show the direction (a negative size bias is negative when
          larger falls raise the volatility by more) and the joint statistic is the n·R² of
          Engle and Ng (1993).
        - The model is the chosen GARCH-family model (GARCH(1, 1) by default) with the chosen mean model, fitted to
          the returns of the period.
        - Related measures: `toolkit.risk.get_garch`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_sign_bias_test()
        ```

        Which returns:

        |                                |     ^GSPC |       GLD |
        |:-------------------------------|----------:|----------:|
        | Sign Bias t-Statistic          |    3.9432 |    0.6116 |
        | Sign Bias P-Value              |    0.0001 |    0.5409 |
        | Negative Size Bias t-Statistic |   -0.0422 |    1.864  |
        | Negative Size Bias P-Value     |    0.9663 |    0.0624 |
        | Positive Size Bias t-Statistic |   -0.0965 |    0.066  |
        | Positive Size Bias P-Value     |    0.9231 |    0.9474 |
        | Joint Statistic                |   27.044  |    3.8098 |
        | Joint P-Value                  |    0      |    0.2827 |
        | Observations                   | 2512      | 2512      |
        """
        returns = self._filter_benchmark(
            self._get_returns(period if period else "daily", within_period=False),
            include_benchmark=include_benchmark,
        )
        residuals, standardized_residuals, _ = self._get_garch_residuals(
            returns, method, distribution, mean
        )

        result = diagnostics_model.get_sign_bias_test(residuals, standardized_residuals)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_pearson_goodness_of_fit_test(
        self,
        period: str | None = None,
        bins: int = 20,
        method: str = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the adjusted Pearson goodness of fit test of Palm (1996) and Vlaar and Palm
        (1993): whether the standardized residuals of every asset's GARCH-family model follow the
        innovation distribution the model assumes.

        The adjusted Pearson goodness of fit test of Palm (1996) and Vlaar and Palm (1993) asks whether the
        standardized residuals of a GARCH-family model follow the innovation distribution the model assumes: the null
        hypothesis is that they do, the alternative that they do not. A model can capture the clustering of volatility
        and still assume the wrong distribution for the shocks, and with it the wrong probability of large moves.

        Each standardized residual is turned into the probability of a value at most as large under the fitted
        distribution, which is uniform between 0 and 1 when the distribution fits. The probabilities are counted in
        equally wide bins and the counts compared with the equal number every bin should hold.

        The formula for the adjusted Pearson goodness of fit test is as follows:

        - u_t = F(z_t)
        - Pearson Statistic = sum(i=1..g, (n_i - n / g)^2 / (n / g))

        Where $$z_t$$ are the standardized residuals, F the distribution function of the fitted standardized innovation
        distribution (with its fitted Shape and Skew), n the number of residuals, $$n_i$$ the number of $$u_t$$ in the bin
        from $$(i - 1) / g$$ (included) to $$i / g$$ (excluded) and g the number of bins. The statistic is chi-squared
        with $$g - 1$$ degrees of freedom.

        A large statistic (low p-value) rejects the assumed distribution. When returns have fatter tails than a GARCH
        model with normal innovations allows, the test rejects the normal distribution; a Student-t or
        skewed Student-t fits better when its p-value is larger.

        For more information about the method, see the following papers:

        - Palm, F.C. (1996). "GARCH Models of Volatility." In Handbook of Statistics, Vol.
        14, Elsevier, 209-240.
        - Vlaar, P.J.G. and Palm, F.C. (1993). "The Message in Weekly Exchange Rates in the
        European Monetary System: Mean Reversion, Conditional Heteroscedasticity, and
        Jumps." Journal of Business & Economic Statistics, 11(3), 351-360.

        Also known as: adjusted Pearson goodness of fit test, chi-squared goodness of fit test.

        Referenced against:
        - rugarch (R), gof: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L223

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            bins (int, optional): The number of equally wide bins of the probabilities. Defaults to 20.
            method (str, optional): The GARCH-family model fitted to the returns, as in
                `toolkit.risk.get_garch`. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch"
                (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
                (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            distribution (str, optional): The innovation distribution of the model and of the test.
                Options are: "normal" (normal), "t" (Student-t), "skewt" (skewed
                Student-t of Hansen), "skewt_fernandez_steel" (skewed Student-t of Fernández and
                Steel), "ged" (generalized error distribution), "johnson_su" (Johnson SU). Defaults
                to "normal".
            mean (str, optional): The mean model. Options are: "zero" (the returns themselves are
                the shocks), "constant" (constant mean), "arma" (ARMA(1, 1)), "in_mean"
                (GARCH-in-mean). Defaults to "zero".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Pearson statistic, its p-value, the number of bins and the
            observations, per asset.

        Notes:
        - Every asset is fitted on its own returns, as in `toolkit.risk.get_garch`; the
          fit takes a second or more per asset of daily returns.
        - The parameters of the distribution are estimated with the model, which makes the
          chi-squared p-value somewhat too large (Palm, 1996); read it as a guide.
        - rugarch reports the test for 20, 30, 40 and 50 bins.
        - Unlike rugarch, which leaves the empty bins above the highest occupied bin out of the
          sum, every empty bin counts here.
        - The model is the chosen GARCH-family model (GARCH(1, 1) by default) with the chosen distribution and mean
          model, fitted to the returns of the period, and g is the number of bins (20 by default).
        - Related measures: `toolkit.risk.get_garch`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_pearson_goodness_of_fit_test(distribution="t")
        ```

        Which returns:

        |                   |     ^GSPC |       GLD |
        |:------------------|----------:|----------:|
        | Pearson Statistic |   82.1532 |   44.302  |
        | P-Value           |    0      |    0.0009 |
        | Bins              |   20      |   20      |
        | Observations      | 2513      | 2513      |
        """
        returns = self._filter_benchmark(
            self._get_returns(period if period else "daily", within_period=False),
            include_benchmark=include_benchmark,
        )
        _, standardized_residuals, parameters = self._get_garch_residuals(
            returns, method, distribution, mean
        )

        result = pd.DataFrame(
            calculate_each(
                standardized_residuals.columns,
                lambda ticker: diagnostics_model.get_pearson_goodness_of_fit_test(
                    standardized_residuals[ticker],
                    bins=bins,
                    distribution=distribution,
                    parameters=parameters[ticker],
                ),
                "goodness of fit test",
            )
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_nyblom_test(
        self,
        period: str | None = None,
        method: str = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the parameter stability test of Nyblom (1989) and Hansen (1992): whether the parameters of every
        asset's GARCH-family model stayed the same over the sample or the volatility process changed (a calmer or more
        turbulent regime, a change in how quickly shocks fade), or for a linear model whether every asset's Alpha,
        Beta against the benchmark and residual variance stayed the same.

        The parameter stability test of Nyblom (1989) and Hansen (1992) asks whether the parameters of a model stayed
        the same over the sample: the null hypothesis is that they are constant, the alternative that they changed at
        some point that is not known in advance. In a GARCH-family model such a change means the volatility process
        changed, with a calmer or more turbulent regime or a change in how quickly shocks fade. In Hansen's linear
        model of the returns on the benchmark it is a change in the Alpha, the Beta or the residual variance.

        At the maximum of the likelihood the scores of every parameter (the derivatives of the log-likelihood of each
        return) sum to zero over the whole sample. When a parameter changes during the sample, their running sum
        wanders far from zero in between. The test measures that wandering for every parameter on its own and for all
        of them together, relative to the variance of the scores.

        The formula for the parameter stability test is as follows:

        - S_t = sum(i=1..t, s_i)
        - V = sum(t=1..T, s_t * s_t')
        - Individual Statistic_j = sum(t=1..T, S_{t,j}^2) / (T * V_{j,j})
        - Joint Statistic = sum(t=1..T, S_t' * V^(-1) * S_t) / T

        Where $$s_t$$ are the scores of return t, the derivatives of its log-likelihood with respect to the parameters of
        the model, $$S_t$$ their running sum and T the number of returns in the likelihood. The p-values come from the
        limiting distribution, the sum of the integrals of $$B_j(r)^2$$ over k independent Brownian bridges, with
        $$k = 1$$ for an individual statistic and the number of parameters for the joint statistic, by Imhof's (1961)
        integral.

        The formula for the linear model is as follows:

        - r_t = alpha + beta * b_t + e_t
        - Score_{Alpha,t} = e_t
        - Score_{Beta,t} = b_t * e_t
        - Score_{Variance,t} = e_t^2 - sum(e_t^2) / T

        Where $$r_t$$ are the returns of the asset, $$b_t$$ the benchmark returns and $$e_t$$ the residuals of the fit by
        OLS.

        Large statistics (small p-values) say the parameter is not stable. A parameter that the fit leaves on a bound
        of its search (such as an Omega or Alpha of 0) has scores that do not sum to zero, which inflates its
        statistic and the joint statistic.

        For more information about the method, see the following papers:

        - Nyblom, J. (1989). "Testing for the Constancy of Parameters Over Time." Journal of
        the American Statistical Association, 84(405), 223-230.
        - Hansen, B.E. (1992). "Testing for Parameter Instability in Linear Models." Journal
        of Policy Modeling, 14(4), 517-533.
        - Imhof, J.P. (1961). "Computing the Distribution of Quadratic Forms in Normal Variables."
        Biometrika, 48(3/4), 419-426.

        Also known as: Nyblom-Hansen test, Hansen stability test, parameter constancy test.

        Referenced against:
        - statsmodels, breaks_hansen (linear model): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.breaks_hansen.html

        Shares similar logic:
        - rugarch (R), nyblom: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L110

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            method (str, optional): The model fitted to the returns: a GARCH-family model, as in
                `toolkit.risk.get_garch`, or a regression on the benchmark. Options are: "ols"
                (linear model on the benchmark returns), "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch"
                (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
                (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            distribution (str, optional): The innovation distribution of the model. Options are:
                "normal" (normal), "t" (Student-t), "skewt" (skewed Student-t of Hansen),
                "skewt_fernandez_steel" (skewed Student-t of Fernández and Steel), "ged" (generalized
                error distribution), "johnson_su" (Johnson SU). Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (the returns themselves are
                the shocks), "constant" (constant mean), "arma" (ARMA(1, 1)), "in_mean"
                (GARCH-in-mean), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The joint statistic, its p-value and 5% critical value, the statistic and
            p-value of every parameter, the 5% critical value of one parameter and the observations,
            per asset.

        Notes:
        - Every asset is fitted on its own returns, as in `toolkit.risk.get_garch`; the fit takes a
          second or more per asset of daily returns.
        - The scores are central finite differences of the log-likelihood, as for the robust
          standard errors of the diagnostics of `toolkit.risk.get_garch_parameters`.
        - Unlike rugarch, which compares the statistics with Hansen's tabulated critical values
          (0.470 for one parameter at 5%), the critical values here are those of the limiting
          distribution itself (0.461 for one parameter, the 5% point of the Cramér-von Mises
          distribution).
        - The test is conservative on a fitted GARCH: on 500 simulated GARCH(1, 1) samples of 1,000
          observations with normal innovations, refitted each time, the joint test at 5% rejects about 2% of
          the time and those of Omega, Alpha and Beta 2% to 2.6%, so a rejection is a strong signal and a
          parameter change of moderate size can go unnoticed.
        - The realized GARCH needs a realized measure the test does not take, so it is not among
          the models.
        - The GARCH-family model is the chosen one (GARCH(1, 1) by default) with the chosen distribution and mean
          model, fitted to the returns of the period (see `toolkit.risk.get_garch_parameters`). With method="ols" the
          test is Hansen's test of the linear model.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_nyblom_test()
        ```

        Which returns:

        |                                |     ^GSPC |       GLD |
        |:-------------------------------|----------:|----------:|
        | Joint Statistic                |    1.2495 |    1.2938 |
        | Joint P-Value                  |    0.0164 |    0.0134 |
        | Joint Critical Value (5%)      |    1.0002 |    1.0002 |
        | Omega Statistic                |    0.4851 |    0.4856 |
        | Omega P-Value                  |    0.0435 |    0.0433 |
        | Alpha Statistic                |    0.3316 |    0.4274 |
        | Alpha P-Value                  |    0.1104 |    0.0612 |
        | Beta Statistic                 |    0.682  |    0.3219 |
        | Beta P-Value                   |    0.0141 |    0.1174 |
        | Individual Critical Value (5%) |    0.4614 |    0.4614 |
        | Observations                   | 2513      | 2513      |
        """
        all_returns = self._get_returns(
            period if period else "daily", within_period=False
        )
        returns = self._filter_benchmark(
            all_returns, include_benchmark=include_benchmark
        )

        if method == "ols":

            def test_regression(ticker: str) -> pd.Series:
                pair = get_returns_between_shared_dates(
                    all_returns[[ticker, "Benchmark"]]
                )
                benchmark = pair.iloc[:, 1].to_numpy(dtype=float)
                design = np.column_stack([np.ones(len(benchmark)), benchmark])
                return diagnostics_model.get_nyblom_test(
                    diagnostics_model.get_linear_model_scores(
                        pair.iloc[:, 0].to_numpy(dtype=float), design
                    ),
                    ["Alpha", "Beta", "Variance"],
                )

            return apply_rounding(
                pd.DataFrame(
                    calculate_each(returns.columns, test_regression, "Nyblom test")
                ),
                rounding if rounding is not None else self._rounding,
            )

        garch_model.validate_garch_family(method, distribution, mean)
        names = garch_model.get_garch_family_parameter_names(method, distribution, mean)

        def test_garch(ticker: str) -> pd.Series:
            values = returns[ticker].dropna().to_numpy(dtype=float)
            weights = garch_model.get_garch_family_weights(
                values, method, distribution, mean
            )
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"The {method} model could not be fitted to {ticker}.")
            return diagnostics_model.get_nyblom_test(
                garch_model.get_garch_family_scores(
                    values, weights, method, distribution, mean
                ),
                names,
            )

        return apply_rounding(
            pd.DataFrame(calculate_each(returns.columns, test_garch, "Nyblom test")),
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    def get_gmm_moment_test(
        self,
        period: str | None = None,
        lags: int = 1,
        method: str = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the GMM orthogonality test of Hansen (1982): whether the standardized residuals
        of every asset's GARCH-family model have the mean, variance, skewness and kurtosis of the
        innovation distribution the model assumes, with squares, cubes and fourth powers free of
        autocorrelation.

        The GMM orthogonality test of Hansen (1982) asks whether the standardized residuals of a GARCH-family model
        behave as the model assumes: the null hypothesis is that they have the mean, variance, skewness and kurtosis
        of the innovation distribution and that their squares, cubes and fourth powers are free of autocorrelation,
        the alternative that at least one of these conditions fails. A correctly specified model leaves standardized
        residuals that are independent draws from its innovation distribution, so a set of moments has a known value.

        Each moment is tested on its own with a t-statistic. The autocorrelations of the squares (Q2), cubes (Q3) and
        fourth powers (Q4), and all conditions together, are tested with Wald statistics.

        The formula for the GMM orthogonality test is as follows:

        - g_{k,t} = z_t^k - m_k
        - g_{Qk,j,t} = (z_t^k - m_k) * (z(t-j)^k - m_k)
        - S_{a,b} = m_{a+b} - m_a * m_b
        - t Statistic_i = bar(g_i) / sqrt(S_{i,i} / T)
        - Q Statistic = T * bar(g)' * S^(-1) * bar(g)

        Where $$z_t$$ are the standardized residuals and $$m_k = E(z^k)$$ the raw moments of the fitted innovation
        distribution: 0, 1, s and $$kappa$$ for $$k = 1$$ to 4, with s and $$kappa$$ its skewness and kurtosis (not
        excess). The first line gives the Mean, Variance, Skewness and Kurtosis conditions for $$k = 1$$, 2, 3 and 4, and
        the second the Q2, Q3 and Q4 conditions for $$k = 2$$, 3 and 4 at the lags $$j = 1$$, ..., L. Each condition has
        expectation 0 under the null. $$g_t$$ holds the conditions of return t over the T returns after the first L, and
        $$bar(g)$$ is their average over those returns. S is their covariance under the null of independent innovations:
        $$S_{a,b}$$ between the mean, variance, skewness and kurtosis conditions (powers a and b), $$E(a_t * c_t)^2$$
        between the products of the centred powers a and c at the same lag, and 0 between different lags and between the
        moments and the products.

        The t Statistic has two-sided p-values from the normal distribution. The Q2, Q3 and Q4 Statistics take their L
        conditions and are chi-squared with L degrees of freedom; the Joint Statistic takes all $$4 + 3 * L$$ conditions
        and is chi-squared with $$4 + 3 * L$$ degrees of freedom. A significant moment shows where the residuals depart
        from the assumed distribution, and a significant Q2 shows volatility clustering the model misses.

        For more information about the method, see the following paper:

        - Hansen, L.P. (1982). "Large Sample Properties of Generalized Method of Moments
        Estimators." Econometrica, 50(4), 1029-1054.

        Also known as: GMM orthogonality test, conditional moment test.

        Shares similar logic:
        - rugarch (R), GMMTest: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L534

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            lags (int, optional): The number of lags of the Q2, Q3 and Q4 conditions. Defaults to 1.
            method (str, optional): The GARCH-family model fitted to the returns, as in
                `toolkit.risk.get_garch`. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch"
                (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
                (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            distribution (str, optional): The innovation distribution of the model and of its
                skewness and kurtosis. Options are: "normal" (normal), "t" (Student-t), "skewt" (skewed
                Student-t of Hansen), "skewt_fernandez_steel" (skewed Student-t of Fernández and
                Steel), "ged" (generalized error distribution), "johnson_su" (Johnson SU). Defaults
                to "normal".
            mean (str, optional): The mean model. Options are: "zero" (the returns themselves are
                the shocks), "constant" (constant mean), "arma" (ARMA(1, 1)), "in_mean"
                (GARCH-in-mean), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The t-statistic and p-value of the mean, variance, skewness and kurtosis
            conditions, the Q2, Q3, Q4 and Joint statistics with their p-values, the lags and the
            observations, per asset.

        Notes:
        - Every asset is fitted on its own returns, as in `toolkit.risk.get_garch`.
        - The conditions M1 to M4, Q2 to Q4 and the joint J test are those rugarch's
          documentation of GMMTest defines.
        - The parameters are estimated, which the covariance of the conditions leaves out (as in
          rugarch), so read the p-values as a guide.
        - The conditions are correlated (zₜ with zₜ³, zₜ² with zₜ⁴, Q2 with Q4), so the joint test can reject
          while none of the individual tests does: a negative skewness without fatter tails is such a
          combination.
        - The covariance of the conditions is the one the null implies, where rugarch takes the sample covariance
          of all conditions. That sample covariance rests on 8th and 16th moments of the residuals: on simulated
          normal innovations its joint test at 5% rejects about 20% of the time at 2,500 observations, against
          about 5% here (7% at 1,000).
        - The Kurtosis condition needs a finite 8th moment of the innovations (a Student-t with a Shape above
          8). With a fitted Shape of 8 or less the covariance of the four moments is their sample covariance
          (taking only the missing entries from the sample would leave a matrix that is not positive
          semi-definite, with a negative joint statistic), and the tests reject too often.
        - On the residuals of a fitted GARCH(1, 1) with normal innovations, the variance condition is close to
          zero by construction (the score of Omega is a weighted sum of zₜ² - 1), so its test, and the kurtosis
          test that moves with it, hardly ever reject.
        - A Student-t with a Shape of 4 or less has no kurtosis (3 or less: no skewness); its kurtosis
          and Q4 (Skewness and Q3) conditions are then NaN and left out of the joint statistic.
        - The model is the chosen GARCH-family model (GARCH(1, 1) by default) with the chosen distribution and mean
          model, fitted to the returns of the period (see `toolkit.risk.get_garch`), and L is the number of lags (1 by
          default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_gmm_moment_test(distribution="t")
        ```

        Which returns:

        |                      |     ^GSPC |       GLD |
        |:---------------------|----------:|----------:|
        | Mean t-Statistic     |    2.8654 |    3.2207 |
        | Mean P-Value         |    0.0042 |    0.0013 |
        | Variance t-Statistic |    0.0574 |   -0.2472 |
        | Variance P-Value     |    0.9542 |    0.8048 |
        | Skewness t-Statistic |   -3.1205 |   -0.0336 |
        | Skewness P-Value     |    0.0018 |    0.9732 |
        | Kurtosis t-Statistic |   -0.9192 |   -2.5345 |
        | Kurtosis P-Value     |    0.358  |    0.0113 |
        | Q2 Statistic         |    0.8941 |    0.3027 |
        | Q2 P-Value           |    0.3444 |    0.5822 |
        | Q3 Statistic         |    0.0555 |    0.0347 |
        | Q3 P-Value           |    0.8137 |    0.8522 |
        | Q4 Statistic         |    0.0296 |    0.0019 |
        | Q4 P-Value           |    0.8634 |    0.9653 |
        | Joint Statistic      |  222.775  |   44.4134 |
        | Joint P-Value        |    0      |    0      |
        | Lags                 |    1      |    1      |
        | Observations         | 2512      | 2512      |
        """
        returns = self._filter_benchmark(
            self._get_returns(period if period else "daily", within_period=False),
            include_benchmark=include_benchmark,
        )
        _, standardized_residuals, parameters = self._get_garch_residuals(
            returns, method, distribution, mean
        )

        result = calculate_each(
            standardized_residuals.columns,
            lambda ticker: diagnostics_model.get_gmm_moment_test(
                standardized_residuals[ticker], lags, distribution, parameters[ticker]
            ),
            "moment test",
        )

        return apply_rounding(
            pd.DataFrame(result), rounding if rounding is not None else self._rounding
        )

    @staticmethod
    def _get_garch_residuals(
        returns: pd.DataFrame, method: str, distribution: str, mean: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, ...]]]:
        """
        The residuals of the mean model, the standardized residuals and the fitted parameters
        of the innovation distribution of a GARCH-family model fitted to every asset's own
        returns, as `toolkit.risk.get_garch` fits it.
        """
        garch_model.validate_garch_family(method, distribution, mean)
        distribution_parameters = len(
            garch_model.GARCH_FAMILY_DISTRIBUTION_PARAMETERS[distribution]
        )

        def fit(ticker: str) -> tuple[pd.Series, pd.Series, tuple[float, ...]]:
            values = returns[ticker].dropna()
            weights = garch_model.get_garch_family_weights(
                values.to_numpy(dtype=float), method, distribution, mean
            )
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"The {method} model could not be fitted to {ticker}.")

            arguments = {
                "weights": weights,
                "method": method,
                "distribution": distribution,
                "mean": mean,
            }
            variance = garch_model.get_garch_family(
                values.to_numpy(dtype=float), output="variance", **arguments
            )
            standardized = pd.Series(
                garch_model.get_garch_family(
                    values.to_numpy(dtype=float),
                    output="standardized_residuals",
                    **arguments,
                ),
                index=values.index,
            )
            return (
                standardized * np.sqrt(variance),
                standardized,
                tuple(
                    float(weight)
                    for weight in weights[len(weights) - distribution_parameters :]
                ),
            )

        fits = calculate_each(returns.columns, fit, f"{method} model")

        return (
            pd.DataFrame(
                {ticker: residuals for ticker, (residuals, _, _) in fits.items()}
            ),
            pd.DataFrame(
                {ticker: standardized for ticker, (_, standardized, _) in fits.items()}
            ),
            {ticker: parameters for ticker, (_, _, parameters) in fits.items()},
        )

    def _get_returns(self, period: str, within_period: bool) -> pd.DataFrame:
        """
        The Return slice the diagnostic tests run on, memoized per (period,
        `within_period`) pair -- see `_data_cache` in `__init__`. Only the dates no
        series has are dropped: every test runs per series on its own non-missing
        values, so a younger ticker (or a series observed at other dates) does not
        shorten another series' history.
        """
        if not within_period:
            return self._get_series_column(period, "Return")

        key = ("returns", period, within_period)

        if key not in self._data_cache:
            self._data_cache[key] = (
                self._within_historical_data[period]["Return"]
                .loc[self._start_date : self._end_date]
                .dropna(how="all")
            )

        return self._data_cache[key]
