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
from financetoolkit.helpers import handle_portfolio
from financetoolkit.risk.volatility import garch_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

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

        The Lagrange Multiplier (LM) test of Engle (1982) regresses squared, mean-demeaned
        returns on `lags` of themselves and tests whether the resulting R-squared is
        significantly different from zero. A significant result (low p-value) indicates that the
        return series exhibits volatility clustering, and a GARCH-family model is an appropriate
        choice for it. A high p-value suggests fitting GARCH would not be meaningful, since
        there is no detectable time-varying volatility to model.

        The formula is as follows:

        - epsilon_t = r_t - mean(r)
        - epsilon_t^2 = a_0 + sum(i=1..q, a_i * epsilon(t-i)^2) + u_t
        - ARCH-LM = (T - q) * R^2
        - Q_W = T * sum(k=1..q, ((q - k + 1) / q) * rho_k^2)
        - where Shape = 3 * (q + 1)^2 * q / (4 * (2 * q^2 + 3 * q + 1))
        - where Scale = 2 * (2 * q^2 + 3 * q + 1) / (3 * q * (q + 1))

        with r_t the returns of `period`, demeaned by their sample mean, q = `lags` (5 by
        default) and T - q the number of observations in the auxiliary regression. ARCH-LM is
        chi-squared with q degrees of freedom. Q_W is the weighted test, with rho_k the
        autocorrelation of epsilon_t^2 at lag k; its p-value comes from the Gamma distribution
        with the Shape and Scale above, which has the mean and variance of Q_W.

        The weighted test of Fisher and Gallagher (2012) gives the first lags the most
        weight, so a test over many lags is not diluted by the later ones and keeps its power;
        it is the ARCH test R's rugarch reports for a fitted GARCH model.

        For more information about the method, see the following papers:

        - Engle, R.F. (1982). "Autoregressive Conditional Heteroscedasticity with
        Estimates of the Variance of United Kingdom Inflation." Econometrica, 50(4),
        987-1008.
        - Fisher, T.J. and Gallagher, C.M. (2012). "New Weighted Portmanteau Statistics for
        Time Series Goodness of Fit Testing." Journal of the American Statistical
        Association, 107(498), 777-787.

        Also known as: ARCH-LM test, Engle's ARCH test, weighted ARCH-LM test, McLeod-Li test.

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
        - The method retrieves historical return data based on the specified `period` and runs the ARCH-LM
        test for each asset in the Toolkit instance.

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

        The test combines sample skewness and excess kurtosis into a single statistic
        that is chi-squared distributed with 2 degrees of freedom under the null
        hypothesis that returns are normally distributed. A significant result (low
        p-value) indicates that returns are not normally distributed, which is
        relevant when choosing between e.g. gaussian and Student-T based Value at Risk
        models.

        The formula is as follows:

        - JB = (n / 6) * (S^2 + (K - 3)^2 / 4)
        - S = m_3 / m_2^(3 / 2)
        - K = m_4 / m_2^2
        - where m_k = sum(t=1..n, (r_t - mean(r))^k) / n

        with m_k the (biased) central moments of the returns of `period`. JB is chi-squared with
        2 degrees of freedom.

        For more information about the method, see the following paper:

        - Jarque, C.M. and Bera, A.K. (1987). "A Test for Normality of Observations
        and Regression Residuals." International Statistical Review, 55(2), 163-172.

        Also known as: JB test, normality test.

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
        - The method retrieves historical return data based on the specified `period` and runs the
        Jarque-Bera test for each asset in the Toolkit instance.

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

        Each test has normality as its null hypothesis, so a low p-value means the returns are
        not normal, which matters for a Value at Risk or option price that assumes they are. The
        tests look at different things: the Shapiro-Wilk test at how well the ordered returns
        line up with normal quantiles (the most powerful in most comparisons), the
        Anderson-Darling test at the distance between the distributions with the most weight on
        the tails, the Lilliefors test at their largest distance and the D'Agostino-Pearson test
        at the skewness and kurtosis, like the Jarque-Bera test but also valid in small samples.

        The formula for the Shapiro-Wilk test is as follows:

        - W = sum(i=1..n, a_i * y_i)^2 / sum(i=1..n, (r_i - mean(r))^2)
        - z = (ln(1 - W) - mu_n) / sigma_n
        - P Value = 1 - Phi(z)

        with y_i the i-th smallest return and a_i the weights of Royston (1992) from the normal
        quantiles Phi_inv((i - 3/8) / (n + 1/4)). z is Royston's normalising transformation from
        12 observations, with Phi the standard normal distribution function.

        The formula for the Anderson-Darling test is as follows:

        - z_i = (y_i - mean(r)) / s
        - A^2 = -n - sum(i=1..n, (2 * i - 1) * (ln(Phi(z_i)) + ln(1 - Phi(z_{n+1-i})))) / n
        - A_adj = A^2 * (1 + 0.75 / n + 2.25 / n^2)
        - P Value = exp(1.2937 - 5.709 * A_adj + 0.0186 * A_adj^2) if A_adj >= 0.6

        with y_i the i-th smallest return and s the standard deviation (ddof = 1). The P Value
        follows from A_adj by the formulas of D'Agostino and Stephens (1986), of which the last
        line is the one for A_adj >= 0.6.

        The formula for the Lilliefors test is as follows:

        - D = max(max(i / n - Phi(z_i)), max(Phi(z_i) - (i - 1) / n))

        with z_i as above. The P-Value comes from Dallal and Wilkinson (1986) when that is at
        most 0.10, otherwise it is the share of 10,000 simulated normal samples of the same size
        with a larger D.

        The formula for the D'Agostino-Pearson test is as follows:

        - K^2 = Z_1^2 + Z_2^2
        - sqrt(b_1) = m_3 / m_2^(3 / 2)
        - b_2 = m_4 / m_2^2

        with K^2 chi-squared with 2 degrees of freedom, Z_1 the skewness sqrt(b_1) transformed
        to a standard normal variable (D'Agostino, 1970), Z_2 the kurtosis b_2 transformed
        likewise (Anscombe and Glynn, 1983) and m_k the central moments.

        For more information about the methods, see the following papers:

        - Shapiro, S.S. and Wilk, M.B. (1965). "An Analysis of Variance Test for Normality
        (Complete Samples)." Biometrika, 52(3/4), 591-611.
        - Royston, P. (1992). "Approximating the Shapiro-Wilk W-test for non-normality."
        Statistics and Computing, 2(3), 117-119.
        - Anderson, T.W. and Darling, D.A. (1954). "A Test of Goodness of Fit." Journal of the
        American Statistical Association, 49(268), 765-769.
        - D'Agostino, R.B. and Stephens, M.A. (1986). "Goodness-of-Fit Techniques." Marcel
        Dekker, New York.
        - Lilliefors, H.W. (1967). "On the Kolmogorov-Smirnov Test for Normality with Mean and
        Variance Unknown." Journal of the American Statistical Association, 62(318), 399-402.
        - Dallal, G.E. and Wilkinson, L. (1986). "An Analytic Approximation to the Distribution
        of Lilliefors's Test Statistic for Normality." The American Statistician, 40(4), 294-296.
        - D'Agostino, R.B. and Pearson, E.S. (1973). "Tests for Departure from Normality.
        Empirical Results for the Distributions of b₂ and √b₁." Biometrika, 60(3), 613-622.
        - Anscombe, F.J. and Glynn, W.J. (1983). "Distribution of the Kurtosis Statistic b₂ for
        Normal Samples." Biometrika, 70(1), 227-234.

        Also known as: Shapiro-Wilk test, Anderson-Darling test, Lilliefors test,
        Kolmogorov-Smirnov normality test, D'Agostino K-squared test, omnibus normality test.

        Referenced against:
        - scipy, shapiro: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html
        - statsmodels, normal_ad: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.normal_ad.html
        - scipy, anderson: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson.html
        - statsmodels, lilliefors: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.lilliefors.html
        - scipy, normaltest: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.normaltest.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
                Defaults to "daily".
            within_period (bool, optional): Whether to calculate the test within the specified period or for
            the entire period. Thus whether to look at the test within a specific year (if period = 'yearly')
            or look at the entirety of all years. Defaults to False. Note that this requires intraday data
            when period = 'daily', since a single day only nests observations when intraday data was fetched.
            method (str, optional): The test. Options are: "shapiro_wilk" (Shapiro-Wilk),
                "anderson_darling" (Anderson-Darling), "lilliefors" (Lilliefors),
                "dagostino_pearson" (D'Agostino-Pearson). Defaults to "shapiro_wilk".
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

        A run is a stretch of consecutive returns on the same side of the cutoff. Fewer runs
        than expected mean that returns stay on one side for a while (momentum, trends), more
        runs that they alternate (mean reversion). Unlike the Ljung-Box test it only looks at
        the side of each return, not its size, so a few large returns do not drive it.

        The formula is as follows:

        - n = n_1 + n_2
        - E(R) = 2 * n_1 * n_2 / n + 1
        - var(R) = 2 * n_1 * n_2 * (2 * n_1 * n_2 - n) / (n^2 * (n - 1))
        - Z = (R - E(R)) / sqrt(var(R))
        - P Value = 2 * (1 - Phi(abs(Z)))

        with n_1 and n_2 the returns of `period` above and below the cutoff (returns equal to it
        are left out) and R the number of runs. Z is standard normal, with Phi its distribution
        function.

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

        The test counts how often two stretches of `dimension` consecutive returns are close to
        each other and compares that with what independent returns would give. Returns with no
        autocorrelation can still fail it through volatility clustering, which makes calm and
        turbulent stretches resemble each other. Applied to the standardized residuals of a
        GARCH model, a pass means the model captured the dependence.

        The formula is as follows:

        - I_{s,t} = 1 if abs(r_s - r_t) < epsilon
        - I_{s,t} = 0 if abs(r_s - r_t) >= epsilon
        - epsilon = 1.5 * std(r)
        - n_m = n - m + 1
        - C_m = 2 / (n_m * (n_m - 1)) * sum(prod(j=0..m-1, I_{s+j,t+j}))
        - K = sum(t=1..n, c_t^2 - c_t) / (n * (n - 1) * (n - 2))
        - where c_t = sum(I_{s,t})
        - sigma_m^2 = 4 * (K^m + 2 * sum(j=1..m-1, K^(m - j) * C^(2 * j)) + (m - 1)^2 * C^(2 * m) - m^2 * K * C^(2 * m - 2))
        - W = sqrt(n_m) * (C_m - C_{1,m}^m) / sigma_m
        - P Value = 2 * (1 - Phi(abs(W)))

        with r the returns of `period`, epsilon 1.5 times their standard deviation (ddof = 1), the
        middle of the 0.5 to 2 BDS recommend, and m = `dimension` (2 by default). The sum of C_m
        runs over all pairs s < t, the sum of c_t over every s other than t. C_{1,m} is C_m for
        single returns (m = 1) over the last n_m returns and C is C_1 over all n returns. W is
        standard normal under independence, with Phi its distribution function.

        For more information about the method, see the following papers:

        - Brock, W.A., Dechert, W.D., Scheinkman, J.A. and LeBaron, B. (1996). "A Test for
        Independence Based on the Correlation Dimension." Econometric Reviews, 15(3), 197-235.
        - Kanzler, L. (1999). "Very Fast and Correctly Sized Estimation of the BDS Statistic."
        Working paper, University of Oxford.

        Also known as: Brock-Dechert-Scheinkman test, BDS independence test, nonlinearity test.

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

        The test aggregates the squared Autocorrelation Function up to lag `h` into a single
        statistic that is chi-squared distributed with `h` degrees of freedom under the null
        hypothesis that the series exhibits no autocorrelation up to that lag. A significant
        result (low p-value) indicates that the series is autocorrelated, which is relevant
        both as a standalone diagnostic (e.g. to check whether a return series follows a random
        walk) and as a residual diagnostic after fitting a model (e.g. checking that GARCH
        residuals are no longer autocorrelated).

        The formula is as follows:

        - Q = n * (n + 2) * sum(k=1..h, rho_k^2 / (n - k))
        - rho_k = sum(t=k+1..n, (r_t - mean(r)) * (r(t-k) - mean(r))) / sum(t=1..n, (r_t - mean(r))^2)
        - Q_W = n * (n + 2) * sum(k=1..h, ((h - k + 1) / h) * rho_k^2 / (n - k))
        - where Shape = 3 * (h + 1)^2 * h / (4 * (2 * h^2 + 3 * h + 1))
        - where Scale = 2 * (2 * h^2 + 3 * h + 1) / (3 * h * (h + 1))

        with rho_k the sample autocorrelation of the returns of `period` at lag k and h = `lags`
        (10 by default). Q is chi-squared with h degrees of freedom. Q_W is the weighted test,
        with the p-value from the Gamma distribution with the Shape and Scale above, which has
        the mean and variance of Q_W.

        The formula for the Box-Pierce test is as follows:

        - Q_BP = n * sum(k=1..h, rho_k^2)
        - Q_{BP,W} = n * sum(k=1..h, ((h - k + 1) / h) * rho_k^2)

        Q_BP is chi-squared with h degrees of freedom; the weighted version Q_{BP,W} takes the same
        Gamma p-value as Q_W.

        The Box-Pierce statistic is the original portmanteau statistic; the Ljung-Box statistic
        scales each term by (n + 2) / (n - k), which brings its small-sample distribution closer
        to the chi-squared one (the Box-Pierce test rejects too rarely in short samples).

        The weighted test of Fisher and Gallagher (2012) gives the first lags the most
        weight, so a test over many lags is not diluted by the later ones and keeps its power;
        it is the Ljung-Box test R's rugarch reports for a fitted GARCH model.

        For more information about the method, see the following papers:

        - Ljung, G.M., & Box, G.E.P. (1978). "On a Measure of Lack of Fit in Time Series
        Models." Biometrika, 65(2), 297-303.
        - Box, G.E.P. and Pierce, D.A. (1970). "Distribution of Residual Autocorrelations in
        Autoregressive-Integrated Moving Average Time Series Models." Journal of the American
        Statistical Association, 65(332), 1509-1526.
        - Fisher, T.J. and Gallagher, C.M. (2012). "New Weighted Portmanteau Statistics for
        Time Series Goodness of Fit Testing." Journal of the American Statistical
        Association, 107(498), 777-787.

        Also known as: Ljung-Box Q test, portmanteau test, weighted Ljung-Box test, Box-Pierce test,
        Q statistic.

        Referenced against:
        - statsmodels, acorr_ljungbox (Ljung-Box and Box-Pierce tests): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
        - rugarch (R), Weighted.Box.test: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L1056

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
            method (str, optional): The statistic. Options are: "ljung_box" (Ljung-Box test),
                "box_pierce" (Box-Pierce test). Defaults to "ljung_box".

        Returns:
            pd.DataFrame: The Ljung-Box or Box-Pierce statistic (weighted or not) and its p-value
            per asset.

        Notes:
        - The method retrieves historical return data based on the specified `period` and runs the
        Ljung-Box test for each asset in the Toolkit instance.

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

        The test compares the Variance of `q`-period (overlapping) returns, the sum of `q`
        consecutive returns, to `q` times the Variance of single-period returns. Under the
        random walk hypothesis these should be equal, giving a Variance Ratio of 1. A Variance
        Ratio above 1 with a significant (low) p-value indicates positive autocorrelation
        (momentum/trending behavior), while a Variance Ratio below 1 with a significant p-value
        indicates negative autocorrelation (mean-reversion).

        The result holds two statistics. The homoskedastic z(q) assumes a constant volatility;
        daily returns cluster in volatility, and under such heteroskedasticity z(q) rejects the
        random walk too often. The heteroskedasticity-robust z*(q) of Lo and MacKinlay stays
        valid when volatility clusters and is the safer reading for returns.
        `get_arch_lm_test` shows whether a series has that volatility clustering.

        The formula is as follows:

        - VR(q) = sigma_q^2 / sigma_1^2
        - sigma_1^2 = sum(t=1..n, (r_t - mu)^2) / (n - 1)
        - sigma_q^2 = sum(t=q..n, (sum(j=0..q-1, r(t-j)) - q * mu)^2) / m
        - m = q * (n - q + 1) * (1 - q / n)
        - z(q) = (VR(q) - 1) / sqrt(phi(q))
        - phi(q) = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
        - z_het(q) = sqrt(n) * (VR(q) - 1) / sqrt(theta(q))
        - theta(q) = sum(k=1..q-1, 4 * (1 - k / q)^2 * delta(k))
        - delta(k) = n * sum(t=k+1..n, (r_t - mu)^2 * (r(t-k) - mu)^2) / sum(t=1..n, (r_t - mu)^2)^2
        - P Value = 2 * (1 - Phi(abs(z)))

        with mu the mean return, the overlapping q-period sums and the unbiased estimators of Lo &
        MacKinlay, and q = 2 by default. z_het is the heteroskedasticity-robust statistic z*(q).
        The p-value takes the same form for both statistics, with Phi the standard normal
        distribution function.

        The Chow-Denning test reads the horizons 2, 4, 8 and 16 at once without the
        multiple-testing bias of picking the best one:

        - CD = max over q in (2, 4, 8, 16) of |z*(q)|, with P-Value = 1 - (2·Φ(CD) - 1)⁴, the
          studentized maximum modulus bound

        Wright's tests replace the returns by their ranks or signs, which makes them exact in
        finite samples and robust to fat tails:

        - Rank test: r1ₜ = (rank(rₜ) - (n + 1) / 2) / √((n - 1)(n + 1) / 12); rank score test:
          r2ₜ = Φ⁻¹(rank(rₜ) / (n + 1)); sign test: sₜ = 1 when rₜ > 0 and -1 otherwise
        - Statistic = (Σ(xₜ + ... + xₜ₋q₊₁)² / (n·q) / (Σxₜ² / n) - 1) / √φ(q), with xₜ the ranks or signs
        - P-Value: two-sided, from the exact distribution under independence, simulated with 2,000
          random orderings of the ranks (or random signs) with a fixed seed

        For more information about the methods, see the following papers:

        - Lo, A.W., & MacKinlay, A.C. (1988). "Stock Market Prices Do Not Follow Random
        Walks: Evidence from a Simple Specification Test." Review of Financial Studies,
        1(1), 41-66.
        - Chow, K.V. and Denning, K.C. (1993). "A Simple Multiple Variance Ratio Test."
        Journal of Econometrics, 58(3), 385-401.
        - Wright, J.H. (2000). "Alternative Variance-Ratio Tests Using Ranks and Signs."
        Journal of Business & Economic Statistics, 18(1), 1-9.

        Also known as: Lo-MacKinlay test, VR test, random walk test, mean reversion test,
        trending or mean-reverting, Chow-Denning test, multiple variance ratio test, Wright
        rank test, Wright sign test.

        Referenced against:
        - arch, VarianceRatio: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.VarianceRatio.html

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
            method (str, optional): The test. Options are: "lo_mackinlay" (Lo-MacKinlay test),
                "chow_denning" (Chow-Denning multiple variance ratio test), "wright_rank" (Wright's
                rank test), "wright_rank_score" (Wright's rank score test), "wright_sign" (Wright's
                sign test). Defaults to "lo_mackinlay".

        Returns:
            pd.DataFrame: The Variance Ratio, the homoskedastic test statistic and its p-value,
            and the heteroskedasticity-robust test statistic and its p-value per asset; the
            Chow-Denning statistic, its p-value and the horizon behind it; or Wright's variance
            ratio, statistic and p-value.

        Notes:
        - The method retrieves historical return data based on the specified `period` and runs the
        Variance Ratio test for each asset in the Toolkit instance.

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

        Four CUSUM tests are available: the CUSUM of the OLS residuals of Ploberger and Krämer
        (1992), the CUSUM of the recursive residuals of Brown, Durbin and Evans (1975), the
        CUSUM of the log price of Chu, Stinchcombe and White (1996) and the CUSUM of squares of
        Brown, Durbin and Evans (1975), which tests whether the variance, not the mean, stayed
        stable.

        The CUSUM of the OLS residuals fits a constant-mean model to the returns and cumulates the (scaled)
        OLS residuals into a path that behaves like a Brownian Bridge under the null
        hypothesis of a stable mean. A stable mean keeps the path close to zero, while
        a mean shift partway through the series (a structural break, e.g. a regime
        change) drags the path away from zero; the test statistic is the maximum
        absolute value of that path.

        The CUSUM of the recursive residuals cumulates the one-step-ahead forecast errors of the mean return,
        each from the returns before it (the recursive residuals). Under a stable mean they
        are independent, so their path is a Brownian motion; a break makes the errors after
        it share a sign and the path drifts out of two lines that widen with time. It reacts
        to a break later in the sample better than the OLS version, which compares every
        return with the mean of the whole sample.

        The Chu-Stinchcombe-White CUSUM asks whether the log price has risen by more since an
        earlier date than a random walk with the volatility up to now allows, the structural
        break test López de Prado (2018) uses on prices. It is one-sided: it detects a rise,
        such as a breakout or a bubble. It can also give the statistic, its critical value and
        the verdict per date, each from the returns up to that date only.

        The formula is as follows, with rₜ the returns of `period` and n the number of returns:

        - hat(e_t) = r_t - mean(r)
        - CUSUM_OLS = max(abs(sum(t=1..k, hat(e_t)))) / (hat(sigma) * sqrt(n))
        - where hat(sigma)^2 = sum(hat(e_t)^2) / (n - 1)
        - w_t = (r_t - M(t-1)) / sqrt(1 + 1 / (t - 1))
        - W_j = sum(t=2..j, w_t) / hat(sigma_w)
        - where hat(sigma_w)^2 = sum(t=2..n, w_t^2) / (n - 1)
        - CUSUM_Rec = max(abs(W_j) / (sqrt(n - 1) + 2 * (j - 1) / sqrt(n - 1)))
        - P Value_Rec = 2 * (1 - Phi(3 * CUSUM_Rec) + exp(-4 * CUSUM_Rec^2) * Phi(CUSUM_Rec))
        - y_t = sum(i=1..t, ln(1 + r_i))
        - S_{n,t} = (y_t - y_n) / (hat(sigma_t) * sqrt(t - n))
        - CUSUM_CSW = max(S_{n,t})
        - Critical Value_CSW = sqrt(4.6 + ln(t - n))
        - CUSUM_Sq = max(abs(sum(i=2..j, w_i^2) - (j / m) * sum(i=2..n, w_i^2))) / sqrt(m * hat(eta)^2)
        - where hat(eta)^2 = sum(w_t^4) / m - (sum(w_t^2) / m)^2

        CUSUM_OLS is the CUSUM of the OLS residuals, the maximum over k, with the p-value
        P(sup abs(B(s)) > CUSUM) for a Brownian Bridge B (the Kolmogorov distribution).
        CUSUM_Rec is the CUSUM of the recursive residuals w_t for t = 2, ..., n, with M(t-1) the
        mean of r_1, ..., r_(t-1) and the maximum over j; its p-value is the probability that a
        Brownian motion crosses the lines +/- CUSUM * (sqrt(n - 1) + 2 * (j - 1) / sqrt(n - 1)).
        CUSUM_CSW is the Chu-Stinchcombe-White CUSUM on the log price y_t, with hat(sigma_t)^2
        the mean of the squared changes of y up to t and the maximum over n < t at the last date
        t; its 5% critical value is taken at that n. CUSUM_Sq is the CUSUM of squares of the
        m = n - 1 recursive residuals, the maximum over j, with the p-value of the OLS CUSUM (the
        supremum of a Brownian Bridge); scaling by hat(eta)^2 (Sansó, Aragó and Carrion, 2004)
        keeps the test valid for fat-tailed returns, where the normal-error version of Brown,
        Durbin and Evans rejects far too often. Stability is rejected at 5% when the p-value is
        below 0.05 (or the CUSUM above its critical value).

        For more information about the method, see the following papers:

        - Ploberger, W., & Kramer, W. (1992). "The CUSUM Test with OLS Residuals."
        Econometrica, 60(2), 271-285.
        - Brown, R.L., Durbin, J. and Evans, J.M. (1975). "Techniques for Testing the
        Constancy of Regression Relationships over Time." Journal of the Royal Statistical
        Society, Series B, 37(2), 149-192.
        - Chu, C.-S.J., Stinchcombe, M. and White, H. (1996). "Monitoring Structural
        Change." Econometrica, 64(5), 1045-1065.
        - Sansó, A., Aragó, V. and Carrion, J.L. (2004). "Testing for Changes in the
        Unconditional Variance of Financial Time Series." Revista de Economía Financiera, 4,
        32-53.
        - Homm, U. and Breitung, J. (2012). "Testing for Speculative Bubbles in Stock
        Markets: A Comparison of Alternative Methods." Journal of Financial Econometrics,
        10(1), 198-231.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley,
        section 17.3 (17.3.2 for the Chu-Stinchcombe-White test).

        Also known as: CUSUM test, CUSUM of OLS residuals test, Ploberger-Kramer test,
        recursive CUSUM test, Brown-Durbin-Evans test, Chu-Stinchcombe-White test, CSW CUSUM,
        CUSUM of squares, CUSUMSQ, variance break test, structural break test.

        Referenced against:
        - statsmodels, breaks_cusumolsresid (CUSUM of the OLS residuals): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.breaks_cusumolsresid.html

        Shares similar logic:
        - statsmodels, recursive_olsresiduals (CUSUM of the recursive residuals): https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.recursive_olsresiduals.html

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
                Options are: "ols" (CUSUM of the OLS residuals), "recursive" (CUSUM of the recursive
                residuals), "chu_stinchcombe_white" (Chu-Stinchcombe-White CUSUM of the log price),
                "cusum_of_squares" (CUSUM of squares of the recursive residuals). Defaults to "ols".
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
        - The method retrieves historical return data based on the specified `period` and runs the
        CUSUM test for each asset in the Toolkit instance.
        - Unlike statsmodels' recursive_olsresiduals, which scales the recursive path with the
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

        A symmetric GARCH(1, 1) lets a fall and a rise of the same size raise the volatility
        equally. In equity returns falls tend to raise it by more (the leverage effect), so
        after a fall the squared standardized residuals stay larger than the model expects.
        The test regresses them on the sign and the size of the shock before them; a
        significant sign or negative size bias says the model misses that asymmetry and an
        asymmetric model, such as GJR-GARCH or APARCH, fits better.

        The formula is as follows:

        - z_t = e_t / sigma_t
        - z_t^2 = c_0 + c_1 * S_neg(t-1) + c_2 * S_neg(t-1) * e(t-1) + c_3 * S_pos(t-1) * e(t-1) + u_t
        - S_neg(t-1) = 1 if e(t-1) < 0
        - S_neg(t-1) = 0 if e(t-1) >= 0
        - S_pos(t-1) = 1 - S_neg(t-1)
        - Joint Statistic = n * R^2

        with e_t the residuals of the `mean` model and z_t the standardized residuals of the
        GARCH-family `method` (GARCH(1, 1) by default) fitted to the returns of `period` (see
        `toolkit.risk.get_garch`). The regression is fitted by OLS. The Sign Bias, Negative Size
        Bias and Positive Size Bias are the t-statistics of c_1, c_2 and c_3, with two-sided
        p-values from the t-distribution with n - 4 degrees of freedom. The Joint Statistic is
        chi-squared with 3 degrees of freedom, with n the observations of the regression.

        For more information about the method, see the following paper:

        - Engle, R.F. and Ng, V.K. (1993). "Measuring and Testing the Impact of News on
        Volatility." The Journal of Finance, 48(5), 1749-1778.

        Also known as: sign bias test, Engle-Ng test, size bias test, leverage effect test,
        asymmetric volatility test, GARCH residual diagnostics.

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

        Each standardized residual is turned into the probability of a value at most as
        large under the fitted distribution, which is uniform between 0 and 1 when the
        distribution fits. The probabilities are counted in equally wide bins and the counts
        compared with the equal number every bin should hold. Daily returns have fatter tails
        than a GARCH model with normal innovations allows, so the test usually rejects the
        normal distribution; a Student-t or skewed Student-t fits better
        when its p-value is larger.

        The formula is as follows:

        - u_t = F(z_t)
        - Pearson Statistic = sum(i=1..g, (n_i - n / g)^2 / (n / g))

        with z_t the standardized residuals of the GARCH-family `method` (GARCH(1, 1) by default)
        with the `distribution` and `mean` model fitted to the returns of `period` (see
        `toolkit.risk.get_garch`), F the distribution function of the fitted standardized
        innovation distribution (with its fitted Shape and Skew), n_i the number of u_t in the
        bin from (i - 1) / g (included) to i / g (excluded) and g = `bins` (20 by default). The
        statistic is chi-squared with g - 1 degrees of freedom.

        For more information about the method, see the following papers:

        - Palm, F.C. (1996). "GARCH Models of Volatility." In Handbook of Statistics, Vol.
        14, Elsevier, 209-240.
        - Vlaar, P.J.G. and Palm, F.C. (1993). "The Message in Weekly Exchange Rates in the
        European Monetary System: Mean Reversion, Conditional Heteroscedasticity, and
        Jumps." Journal of Business & Economic Statistics, 11(3), 351-360.

        Also known as: adjusted Pearson goodness of fit test, chi-squared goodness of fit test,
        probability integral transform test, GARCH distribution test, GARCH residual
        diagnostics.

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
            {
                ticker: diagnostics_model.get_pearson_goodness_of_fit_test(
                    standardized_residuals[ticker],
                    bins=bins,
                    distribution=distribution,
                    parameters=parameters[ticker],
                )
                for ticker in standardized_residuals.columns
            }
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
        Calculate the parameter stability test of Nyblom (1989) and Hansen (1992): whether the
        parameters of every asset's GARCH-family model stayed the same over the sample, or the
        volatility process changed (a calmer or more turbulent regime, a
        change in how quickly shocks fade)? With method="ols" it is Hansen's test of a linear
        model: whether every asset's Alpha, Beta against the benchmark and residual variance
        stayed the same.

        At the maximum of the likelihood the scores of every parameter (the derivatives of
        the log-likelihood of each return) sum to zero over the whole sample. When a parameter
        changes during the sample, their running sum wanders far from zero in between. The
        test measures that wandering for every parameter on its own and for all of them
        together, relative to the variance of the scores.

        The formula is as follows:

        - S_t = sum(i=1..t, s_i)
        - V = sum(t=1..T, s_t * s_t')
        - Individual Statistic_j = sum(t=1..T, S_{t,j}^2) / (T * V_{j,j})
        - Joint Statistic = sum(t=1..T, S_t' * V^(-1) * S_t) / T

        with s_t the scores of return t: the derivatives of its log-likelihood with respect to
        the parameters of the GARCH-family `method` (GARCH(1, 1) by default) with the
        `distribution` and `mean` model fitted to the returns of `period` (see
        `toolkit.risk.get_garch_parameters`), and T the number of returns in the likelihood.
        The p-values come from the limiting distribution, the sum of the integrals of B_j(r)^2
        over k independent Brownian bridges, with k = 1 for an individual statistic and the
        number of parameters for the joint statistic, by Imhof's (1961) integral.

        The formula for the linear model is as follows:

        - r_t = alpha + beta * b_t + e_t
        - Score_{Alpha,t} = e_t
        - Score_{Beta,t} = b_t * e_t
        - Score_{Variance,t} = e_t^2 - sum(e_t^2) / T

        fitted by OLS, with b_t the benchmark returns.

        Large statistics (small p-values) say the parameter is not stable. A parameter that the
        fit leaves on a bound of its search (such as an Omega or Alpha of 0) has scores that do
        not sum to zero, which inflates its statistic and the joint statistic.

        For more information about the method, see the following papers:

        - Nyblom, J. (1989). "Testing for the Constancy of Parameters Over Time." Journal of
        the American Statistical Association, 84(405), 223-230.
        - Hansen, B.E. (1992). "Testing for Parameter Instability in Linear Models." Journal
        of Policy Modeling, 14(4), 517-533.

        Also known as: Nyblom test, Hansen stability test, parameter constancy test, parameter
        instability test, GARCH stability test, structural change in GARCH, Hansen OLS stability
        test, beta stability test.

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
            result = {}
            for ticker in returns.columns:
                pair = all_returns[[ticker, "Benchmark"]].dropna()
                benchmark = pair.iloc[:, 1].to_numpy(dtype=float)
                design = np.column_stack([np.ones(len(benchmark)), benchmark])
                result[ticker] = diagnostics_model.get_nyblom_test(
                    diagnostics_model.get_linear_model_scores(
                        pair.iloc[:, 0].to_numpy(dtype=float), design
                    ),
                    ["Alpha", "Beta", "Variance"],
                )

            return apply_rounding(
                pd.DataFrame(result),
                rounding if rounding is not None else self._rounding,
            )

        garch_model.validate_garch_family(method, distribution, mean)
        names = garch_model.get_garch_family_parameter_names(method, distribution, mean)

        result = {}
        for ticker in returns.columns:
            values = returns[ticker].dropna().to_numpy(dtype=float)
            weights = garch_model.get_garch_family_weights(
                values, method, distribution, mean
            )
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"The {method} model could not be fitted to {ticker}.")
            result[ticker] = diagnostics_model.get_nyblom_test(
                garch_model.get_garch_family_scores(
                    values, weights, method, distribution, mean
                ),
                names,
            )

        return apply_rounding(
            pd.DataFrame(result), rounding if rounding is not None else self._rounding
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

        A correctly specified model leaves standardized residuals that are independent draws
        from its innovation distribution, so a set of moments has a known value. Each moment is
        tested on its own with a t-statistic; the autocorrelations of the squares (Q2: volatility
        clustering the model misses), cubes (Q3) and fourth powers (Q4) and all conditions
        together are tested with Wald statistics.

        The formula is as follows:

        - g_{Mean,t} = z_t
        - g_{Variance,t} = z_t^2 - 1
        - g_{Skewness,t} = z_t^3 - s
        - g_{Kurtosis,t} = z_t^4 - kappa
        - g_{Q2,j,t} = (z_t^2 - 1) * (z(t-j)^2 - 1)
        - g_{Q3,j,t} = (z_t^3 - s) * (z(t-j)^3 - s)
        - g_{Q4,j,t} = (z_t^4 - kappa) * (z(t-j)^4 - kappa)
        - bar(g) = sum(t=1..T, g_t) / T
        - S_{a,b} = m_{a+b} - m_a * m_b
        - where m_k = E(z^k)
        - t Statistic_i = bar(g_i) / sqrt(S_{i,i} / T)
        - Q Statistic = T * bar(g)' * S^(-1) * bar(g)

        with z_t the standardized residuals of the GARCH-family `method` (GARCH(1, 1) by default)
        with the `distribution` and `mean` model fitted to the returns of `period` (see
        `toolkit.risk.get_garch`), and s and kappa the skewness and kurtosis (not excess) of the
        fitted innovation distribution. Each condition has expectation 0 under the null, with
        j = 1, ..., `lags`. g_t holds the conditions of return t over the T returns after the
        first `lags`. S is their covariance under the null of independent innovations: S_{a,b}
        between the Mean, Variance, Skewness and Kurtosis conditions (powers a and b), with m_k
        the moments of the fitted innovation distribution, E(a_t * c_t)^2 between the products
        of the centred powers a and c at the same lag, and 0 between different lags and between
        the moments and the products. The t Statistic has two-sided p-values from the normal
        distribution. The Q2, Q3 and Q4 Statistics take their `lags` conditions and are
        chi-squared with `lags` degrees of freedom; the Joint Statistic takes all
        4 + 3 * `lags` conditions and is chi-squared with 4 + 3 * `lags` degrees of freedom.

        For more information about the method, see the following paper:

        - Hansen, L.P. (1982). "Large Sample Properties of Generalized Method of Moments
        Estimators." Econometrica, 50(4), 1029-1054.

        Also known as: GMM orthogonality test, moment test, Hansen J test of standardized
        residuals, GARCH residual diagnostics, conditional moment test.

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
            pd.DataFrame: The t-statistic and p-value of the Mean, Variance, Skewness and Kurtosis
            conditions, the Q2, Q3, Q4 and Joint statistics with their p-values, the lags and the
            observations, per asset.

        Notes:
        - Every asset is fitted on its own returns, as in `toolkit.risk.get_garch`.
        - The conditions M1 to M4, Q2 to Q4 and the joint J test are those rugarch's
          documentation of GMMTest defines.
        - The parameters are estimated, which the covariance of the conditions leaves out (as in
          rugarch), so read the p-values as a guide.
        - The conditions are correlated (zₜ with zₜ³, zₜ² with zₜ⁴, Q2 with Q4), so the joint test can reject
          while none of the individual tests does: a negative skewness without the fatter tails that usually
          come with it is such a combination.
        - The covariance of the conditions is the one the null implies, where rugarch takes the sample covariance
          of all conditions. That sample covariance rests on 8th and 16th moments of the residuals: on simulated
          normal innovations its joint test at 5% rejects about 20% of the time at 2,500 observations, against
          about 5% here (7% at 1,000).
        - The Kurtosis condition needs a finite 8th moment of the innovations (a Student-t with a Shape above
          8). With a fitted Shape of 8 or less the covariance of the four moments is their sample covariance
          (taking only the missing entries from the sample would leave a matrix that is not positive
          semi-definite, with a negative joint statistic), and the tests reject too often.
        - On the residuals of a fitted GARCH(1, 1) with normal innovations, the Variance condition is close to
          zero by construction (the score of Omega is a weighted sum of zₜ² - 1), so its test, and the Kurtosis
          test that moves with it, hardly ever reject.
        - A Student-t with a Shape of 4 or less has no kurtosis (3 or less: no skewness); its Kurtosis
          and Q4 (Skewness and Q3) conditions are then NaN and left out of the joint statistic.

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
        | Mean t-Statistic     |    2.8649 |    3.2207 |
        | Mean P-Value         |    0.0042 |    0.0013 |
        | Variance t-Statistic |    0.0566 |   -0.2472 |
        | Variance P-Value     |    0.9548 |    0.8048 |
        | Skewness t-Statistic |   -3.1211 |   -0.0336 |
        | Skewness P-Value     |    0.0018 |    0.9732 |
        | Kurtosis t-Statistic |   -0.9237 |   -2.5345 |
        | Kurtosis P-Value     |    0.3556 |    0.0113 |
        | Q2 Statistic         |    0.8937 |    0.3027 |
        | Q2 P-Value           |    0.3445 |    0.5822 |
        | Q3 Statistic         |    0.0555 |    0.0347 |
        | Q3 P-Value           |    0.8138 |    0.8522 |
        | Q4 Statistic         |    0.0295 |    0.0019 |
        | Q4 P-Value           |    0.8635 |    0.9654 |
        | Joint Statistic      |  223.192  |   44.4134 |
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

        result = {
            ticker: diagnostics_model.get_gmm_moment_test(
                standardized_residuals[ticker], lags, distribution, parameters[ticker]
            )
            for ticker in standardized_residuals.columns
        }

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

        residuals, standardized_residuals, parameters = {}, {}, {}
        for ticker in returns.columns:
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
            standardized = garch_model.get_garch_family(
                values.to_numpy(dtype=float),
                output="standardized_residuals",
                **arguments,
            )
            standardized_residuals[ticker] = pd.Series(standardized, index=values.index)
            residuals[ticker] = standardized_residuals[ticker] * np.sqrt(variance)
            parameters[ticker] = tuple(
                float(weight)
                for weight in weights[len(weights) - distribution_parameters :]
            )

        return (
            pd.DataFrame(residuals),
            pd.DataFrame(standardized_residuals),
            parameters,
        )

    def _get_returns(self, period: str, within_period: bool) -> pd.DataFrame:
        """
        The Return slice the diagnostic tests run on, memoized per (period,
        within_period) pair -- see `_data_cache` in `__init__`. Only the dates no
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
