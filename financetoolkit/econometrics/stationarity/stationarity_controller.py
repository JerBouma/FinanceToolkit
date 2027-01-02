"""Stationarity and Cointegration Module"""

__docformat__ = "google"

import itertools
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.econometrics.stationarity import (
    bubble_model,
    causality_model,
    cointegration_model,
    fractional_model,
    long_memory_model,
    unitroot_model,
)
from financetoolkit.helpers import handle_portfolio
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()


@filter_shown_columns
@track_sources
class StationarityEconometrics:
    """
    Unit root tests (ADF, KPSS, Phillips-Perron, Zivot-Andrews, DF-GLS, point-optimal, Ng-Perron), fractional differentiation, long memory tests (GPH, local Whittle, Lo's modified rescaled range), bubble tests (SADF, GSADF, Chow-type Dickey-Fuller), Engle-Granger and Johansen cointegration and Granger causality.
    """

    def _get_levels(
        self, period: str, column: str, log_prices: bool, include_benchmark: bool
    ) -> pd.DataFrame:
        """
        The `column` series of `period` per asset, as natural logarithms when `log_prices` is
        True -- shared by the fractional differentiation and bubble methods, which work on the
        levels of a series and, for prices, on their logarithms (López de Prado, 2018).
        """
        levels = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        if not log_prices:
            return levels

        if (levels <= 0).any().any():
            raise InvalidArgumentError(
                "The logarithm needs positive values; pass log_prices=False for a series that "
                "can be zero or negative, such as a rate or a spread."
            )

        return np.log(levels)

    def _all_ordered_pairs(
        self, include_benchmark: bool = False
    ) -> list[tuple[str, str]]:
        """
        Every ordered pair `(ticker_a, ticker_b)`, `ticker_a != ticker_b`, of
        `self._tickers` -- used by the directional pairwise methods below (Granger
        causality, Engle-Granger cointegration), where swapping the pair changes
        which ticker is treated as dependent.
        """
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        if len(tickers) < 2:  # noqa: PLR2004
            raise InvalidArgumentError(
                f"A test between two series needs at least two series, not only "
                f"{', '.join(tickers) or 'none'}. Please add a ticker, or pass "
                "include_benchmark=True to test against the Benchmark."
            )

        return list(itertools.permutations(tickers, 2))

    @handle_portfolio
    @handle_errors
    def get_unit_root_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        method: Literal[
            "augmented_dickey_fuller",
            "phillips_perron",
            "zivot_andrews",
            "dickey_fuller_gls",
            "ers_point_optimal",
            "ng_perron",
        ] = "augmented_dickey_fuller",
        regression: str = "c",
        max_lag: int | None = None,
        lags: int | None = None,
        trim: float = 0.15,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a unit root test per asset: whether the prices wander like a random walk or are
        stationary and revert to their mean.

        A unit root test asks whether a series wanders like a random walk, where every shock moves its level for good,
        or is stationary and returns to its mean or trend after a shock. The tests share the same null hypothesis, a unit
        root (a random walk, not mean-reverting), against the alternative that the series is stationary. Testing for it
        matters before modelling a price, spread or rate with mean-reverting methods, which assume
        stationarity, and before regressing one trending series on another, where a unit root in both makes the
        regression spurious. The tests differ in how they handle autocorrelated errors, structural breaks and the
        constant and trend, and in their power against a series that reverts only slowly. Not rejecting the unit root
        does not prove it: on a short sample a slowly reverting series and a random walk are hard to tell apart. The
        KPSS test swaps the null and the alternative and so complements them.

        The Augmented Dickey-Fuller Test (ADF) builds on Dickey and Fuller (1979), who derived the
        distribution of the t-statistic of the lagged level in a regression of the change of a series on its level,
        which under a unit root is not the Student-t distribution but lies further to the left. Said and Dickey (1984)
        augmented that regression with lagged changes, so that the test stays valid when the errors are
        autocorrelated.

        The formula for the Augmented Dickey-Fuller Test starts from a regression, fitted by OLS, of the change of the
        series on its lagged level, a constant and p lagged changes:

        - Delta Y_t = alpha + gamma * Y(t-1) + sum(i=1..p, delta_i * Delta Y(t-i)) + epsilon_t

        The statistic is the t-statistic of gamma, the coefficient of the lagged level, which is 0 under a unit root and
        negative when the series reverts to its mean:

        - ADF = hat(gamma) / SE(hat(gamma))

        The number of lagged changes p minimises the Akaike information criterion (AIC), searched from 0 up to a maximum
        that grows with the number of observations n (Schwert, 1989), capped for short samples:

        - Max Lag = min(ceil(12 * (n / 100)^(1 / 4)), floor((n - 5) / 3))

        Where $$Y_t$$ is the level of the series, $$Delta Y_t$$ its change from the period before, $$alpha$$ the constant
        (the trend version adds $$beta * t$$, the version without deterministic terms drops alpha), $$delta_i$$ the
        coefficients of the lagged changes, $$epsilon_t$$ the error and SE the standard error. ADF is compared with the
        critical values and p-values of MacKinnon (1994, 2010). The more negative the statistic, the stronger the evidence
        of mean reversion: the unit root is rejected when the p-value is below the significance level, which is when ADF
        lies below the critical value. The test has little power against a stationary series close to a unit root, such as
        a slowly reverting spread, and including a trend the series does not have, or leaving out one it has, distorts it.

        The Phillips-Perron Test (PP) tests the same null hypothesis as the Augmented Dickey-Fuller Test but treats
        autocorrelated errors differently. Phillips and Perron (1988) keep the plain Dickey-Fuller regression without
        lagged changes and correct its t-statistic afterwards with a nonparametric estimate of the long-run variance of
        the errors, which makes the test robust to general forms of autocorrelation and heteroskedasticity without a
        choice of lagged changes.

        The formula for the Phillips-Perron Test starts from the Dickey-Fuller regression of the level on its own lagged
        level and a constant, fitted by OLS, and the t-statistic of its slope against 1:

        - Y_t = alpha + rho * Y(t-1) + u_t
        - t_rho = (hat(rho) - 1) / SE(hat(rho))

        It then measures the variance of the residuals $$hat(u_t)$$ in three ways: the short-run variance $$gamma_0$$, the
        variance $$s^2$$ corrected for the k coefficients, and the long-run variance $$lambda^2$$, which adds the
        autocovariances $$gamma_j$$ up to the truncation lag l with weights that decline linearly (Newey and West, 1987):

        - gamma_0 = sum(t=1..n, hat(u_t)^2) / n
        - s^2 = sum(t=1..n, hat(u_t)^2) / (n - k)
        - gamma_j = sum(t=j+1..n, hat(u_t) * hat(u(t-j))) / n
        - lambda^2 = gamma_0 + 2 * sum(j=1..l, (1 - j / (l + 1)) * gamma_j)

        The truncation lag follows the same rule as the maximum lag of the Augmented Dickey-Fuller Test:

        - l = min(ceil(12 * (n / 100)^(1 / 4)), floor((n - 5) / 3))

        The statistic corrects $$t_rho$$ for the gap between the long-run and the short-run variance, which
        autocorrelation in the errors opens:

        - Z_t = sqrt(gamma_0 / lambda^2) * t_rho - (lambda^2 - gamma_0) / (2 * lambda * s) * n * SE(hat(rho))

        Where $$Y_t$$ is the level of the series, $$alpha$$ the constant (the trend version adds $$beta * t$$), $$rho$$
        the autoregressive coefficient, SE the standard error and n the number of observations. Under the null $$Z_t$$ has
        the same distribution as the ADF statistic: its p-value is the approximation of MacKinnon (1994), its critical
        values those of MacKinnon (2010), and the unit root is rejected when the p-value is below the significance level,
        the more negative $$Z_t$$ the stronger the evidence of mean reversion. The Phillips-Perron Test and the Augmented
        Dickey-Fuller Test should broadly agree on the same series. It shares the low power of the Augmented Dickey-Fuller
        Test near a unit root, and with strongly negatively autocorrelated errors (a large negative moving-average term)
        it rejects the unit root far too often (Schwert, 1989).

        The Zivot-Andrews Test (ZA) is the Augmented Dickey-Fuller Test with room for one structural break at an unknown
        date. The ordinary test assumes that the constant and trend of a series stay the same throughout the sample. A
        series that is stationary around a level or trend that shifted once, through a stock split, a spin-off or a
        change in the business, then looks like a random walk, and the test is biased towards not rejecting the unit
        root (Perron, 1989). Perron allowed for a break at a known date; Zivot and Andrews (1992) let the data choose
        the date, the one most favourable to the stationary alternative, which is why the test has its own, more
        negative, critical values.

        The formula for the Zivot-Andrews Test adds a break dummy to the ADF regression with a constant and a trend, for
        a break date $$T_B$$:

        - Delta Y_t = mu + theta * DU_t + beta * t + alpha * Y(t-1) + sum(i=1..p, c_i * Delta Y(t-i)) + epsilon_t

        It runs this regression for every candidate break date and keeps the smallest t-statistic of alpha, the date
        most favourable to the stationary alternative:

        - ZA = min(hat(alpha) / SE(hat(alpha)))

        Where $$Y_t$$ is the level of the series, $$Delta Y_t$$ its change, $$mu$$ the constant, $$DU_t$$ a dummy that is
        1 after the break date $$T_B$$ and 0 up to it (a break in the level), $$beta * t$$ the trend, $$c_i$$ the
        coefficients of the p lagged changes, $$epsilon_t$$ the error and SE the standard error. A break in the trend
        replaces $$theta * DU_t$$ by $$gamma * DT_t$$, with $$DT_t = t - T_B$$ after the break and 0 up to it, and a break
        in both includes both. The minimum runs over every break date outside the first and last 15% of the sample. The
        unit root is rejected when ZA lies below the critical value of Zivot and Andrews (1992), or its p-value below the
        significance level, and the selected date estimates where the break happened. Its null hypothesis is a unit root
        without a break, so a random walk whose level jumped once can also lead it to reject.

        The DF-GLS Test of Elliott, Rothenberg and Stock (1996) is the Augmented Dickey-Fuller Test on a series whose
        constant and trend were removed by generalised least squares (GLS) instead of OLS. The ordinary tests have
        little power against a stationary series that is close to a unit root, such as a slowly reverting spread or
        rate. Elliott, Rothenberg and Stock showed that estimating the constant and trend on quasi-differences, at a
        nearby stationary alternative, raises that power close to the best attainable.

        The formula for the DF-GLS Test starts from the quasi-differences of the series at the local alternative
        $$bar(alpha)$$, with $$bar(c) = -7$$ with a constant and -13.5 with a constant and trend:

        - bar(alpha) = 1 + bar(c) / T
        - y_{alpha,1} = y_1
        - y_{alpha,t} = y_t - bar(alpha) * y(t-1)

        The deterministic terms $$z_t$$ (1, or 1 and t with a trend) are quasi-differenced alike into $$Z_alpha$$, the OLS
        regression of the quasi-differenced series $$Y_alpha$$ on them estimates their coefficients, and the detrended
        series is the series minus these terms:

        - hat(delta) = (Z_alpha' * Z_alpha)^(-1) * Z_alpha' * Y_alpha
        - y_{d,t} = y_t - z_t' * hat(delta)

        The statistic is the t-statistic of the ADF regression without deterministic terms on the detrended series:

        - Delta y_{d,t} = gamma * y_d(t-1) + sum(i=1..p, delta_i * Delta y_d(t-i)) + epsilon_t
        - DF GLS = hat(gamma) / SE(hat(gamma))

        Where $$y_t$$ is the level of the series, T the number of observations, $$delta_i$$ the coefficients of the p
        lagged changes, chosen by the AIC as in the Augmented Dickey-Fuller Test, $$epsilon_t$$ the error and SE the
        standard error. The unit root is rejected when the statistic lies below the critical value, or its p-value below
        the significance level. With a constant the p-value and critical values are those of MacKinnon (1994, 2010) for
        the Dickey-Fuller test without deterministic terms; with a trend the critical values come from Elliott, Rothenberg
        and Stock (1996), Table I, and there is no p-value. Its power gain is largest for a series that is only just
        stationary; like the Augmented Dickey-Fuller Test it rejects too often when the errors have a large negative
        moving-average term.

        The ERS Point Optimal Test of Elliott, Rothenberg and Stock (1996) compares how well a random walk and a nearby
        stationary alternative fit the series. Where the other tests measure the coefficient of the lagged level, it
        takes the ratio of the residual variances of the two fits, the test that is most powerful against that one
        alternative, and close to the most powerful against the others.

        The formula for the ERS Point Optimal Test starts from the quasi-differences of the series at the local
        alternative $$bar(alpha)$$, with $$bar(c) = -7$$ with a constant and -13.5 with a constant and trend:

        - bar(alpha) = 1 + bar(c) / T
        - y_{alpha,1} = y_1
        - y_{alpha,t} = y_t - bar(alpha) * y(t-1)

        The deterministic terms $$z_t$$ (1, or 1 and t with a trend) are quasi-differenced alike into $$Z_alpha$$, and the
        OLS regression of the quasi-differenced series $$Y_alpha$$ on them gives the residual sum of squares
        $$S(bar(alpha))$$; $$S(1)$$ is the same at $$bar(alpha) = 1$$, the random walk:

        - hat(delta) = (Z_alpha' * Z_alpha)^(-1) * Z_alpha' * Y_alpha
        - S(bar(alpha)) = U' * U
        - U = Y_alpha - Z_alpha * hat(delta)

        The long-run variance $$omega^2$$ of the errors comes from an autoregression of the changes, fitted by OLS with k
        lagged changes:

        - Delta y_t = mu + beta * t + b_0 * y(t-1) + sum(j=1..k, b_j * Delta y(t-j)) + e_t
        - hat(sigma)^2 = sum(hat(e_t)^2) / (n - m)
        - hat(omega)^2 = hat(sigma)^2 / (1 - sum(j=1..k, hat(b_j)))^2

        The statistic compares the two residual sums of squares, scaled by that long-run variance:

        - P_T = (S(bar(alpha)) - bar(alpha) * S(1)) / hat(omega)^2

        Where $$y_t$$ is the level of the series, T and n the number of observations, $$beta * t$$ the trend (only in the
        trend version), k the lagged changes, chosen by the AIC as in the Augmented Dickey-Fuller Test, and m the number
        of coefficients of the autoregression. A small $$P_T$$ means the stationary alternative fits nearly as well as the
        random walk: the unit root is rejected when $$P_T$$ lies below the critical value of Elliott, Rothenberg and Stock
        (1996), Table I. Only critical values are published, so there is no p-value. Like the DF-GLS Test it has high
        power for a series that is only just stationary, and its long-run variance estimate makes it sensitive to the lag
        choice.

        The Ng-Perron Test of Ng and Perron (2001) is a set of four statistics, $$MZ_alpha$$, $$MZ_t$$, MSB and $$MP_T$$,
        that modify the Phillips-Perron statistics and apply them to the GLS-detrended series of Elliott, Rothenberg and
        Stock (1996). The unit root tests with good power reject far too often when the errors have a large negative
        moving-average term; Ng and Perron combined GLS detrending with a modified information criterion for the lag
        length, which keeps the size close to the nominal level in that case while keeping the power.

        The formula for the Ng-Perron Test starts from the GLS-detrended series $$y_d$$: the series minus its constant
        (and trend), estimated on quasi-differences at the local alternative $$bar(alpha)$$, with $$bar(c) = -7$$ with a
        constant and -13.5 with a constant and trend:

        - bar(alpha) = 1 + bar(c) / T
        - y_{alpha,t} = y_t - bar(alpha) * y(t-1)
        - hat(delta) = (Z_alpha' * Z_alpha)^(-1) * Z_alpha' * Y_alpha
        - y_{d,t} = y_t - z_t' * hat(delta)

        An autoregression of the changes of the detrended series with k lagged changes gives the long-run variance
        $$s_AR^2$$, and $$kappa$$ sums the squared lagged levels:

        - Delta y_{d,t} = b_0 * y_d(t-1) + sum(j=1..k, b_j * Delta y_d(t-j)) + e_t
        - s_AR^2 = hat(sigma_k)^2 / (1 - sum(j=1..k, hat(b_j)))^2
        - kappa = sum(t=2..T, y_d(t-1)^2) / T^2

        The four statistics combine the last detrended value, $$kappa$$ and $$s_AR^2$$ (the first $$MP_T$$ with a
        constant, the second with a trend):

        - MZ_alpha = (y_{d,T}^2 / T - s_AR^2) / (2 * kappa)
        - MSB = sqrt(kappa / s_AR^2)
        - MZ_t = MZ_alpha * MSB
        - MP_T = (bar(c)^2 * kappa - bar(c) * y_{d,T}^2 / T) / s_AR^2
        - MP_T = (bar(c)^2 * kappa + (1 - bar(c)) * y_{d,T}^2 / T) / s_AR^2

        The lag length k minimises the modified AIC, with every k up to the maximum $$k_max$$ fitted on the same sample:

        - tau(k) = hat(b_0)^2 * sum(y_d(t-1)^2) / hat(sigma_k)^2
        - MAIC(k) = ln(hat(sigma_k)^2) + 2 * (tau(k) + k) / (T - k_max)

        Where $$y_t$$ is the level of the series, T the number of observations, $$z_t$$ the deterministic terms (1, or 1
        and t with a trend) and $$Z_alpha$$ and $$Y_alpha$$ their quasi-differences and those of the series, $$b_j$$ the
        coefficients and $$hat(sigma_k)^2$$ the residual variance of the autoregression with k lags. All four statistics
        reject the unit root when they lie below the asymptotic critical values of Ng and Perron (2001), Table 1, and only
        critical values are published, so there are no p-values. $$MZ_t$$ is the counterpart of the ADF statistic.

        For more information about the methods, see the following papers:

        - Augmented Dickey-Fuller Test: Dickey, D.A. and Fuller, W.A. (1979). "Distribution of the Estimators for
        Autoregressive Time Series with a Unit Root." Journal of the American Statistical Association, 74(366a),
        427-431.
        - Augmented Dickey-Fuller Test: Said, S.E. and Dickey, D.A. (1984). "Testing for Unit Roots in
        Autoregressive-Moving Average Models of Unknown Order." Biometrika, 71(3), 599-607.
        - Augmented Dickey-Fuller Test, Phillips-Perron Test: MacKinnon, J.G. (1994). "Approximate
        Asymptotic Distribution Functions for Unit-Root and Cointegration Tests." Journal of Business & Economic
        Statistics, 12(2), 167-176.
        - Augmented Dickey-Fuller Test, Phillips-Perron Test: Schwert, G.W. (1989). "Tests for Unit Roots: A Monte
        Carlo Investigation." Journal of Business & Economic Statistics, 7(2), 147-159.
        - Phillips-Perron Test: MacKinnon, J.G. (2010). "Critical Values for Cointegration Tests." Queen's Economics
        Department Working Paper No. 1227.
        - Phillips-Perron Test: Phillips, P.C.B., & Perron, P. (1988). "Testing for a Unit Root in Time Series
        Regression." Biometrika, 75(2), 335-346.
        - Phillips-Perron Test: Newey, W.K. and West, K.D. (1987). "A Simple, Positive Semi-Definite,
        Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." Econometrica, 55(3), 703-708.
        - Zivot-Andrews Test: Zivot, E., & Andrews, D.W.K. (1992). "Further Evidence on the Great Crash,
        the Oil-Price Shock, and the Unit-Root Hypothesis." Journal of Business & Economic Statistics, 10(3), 251-270.
        - Zivot-Andrews Test: Perron, P. (1989). "The Great Crash, the Oil Price Shock, and the Unit Root
        Hypothesis." Econometrica, 57(6), 1361-1401.
        - DF-GLS Test, ERS Point Optimal Test, Ng-Perron Test: Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996).
        "Efficient Tests for an Autoregressive Unit Root." Econometrica, 64(4), 813-836.
        - Ng-Perron Test: Ng, S. and Perron, P. (2001). "Lag Length Selection and the Construction of Unit Root
        Tests with Good Size and Power." Econometrica, 69(6), 1519-1554.

        Also known as:
        - Augmented Dickey-Fuller Test: ADF test, Said-Dickey test
        - Phillips-Perron Test: PP test, $$Z_t$$ test
        - Zivot-Andrews Test: ZA test, structural break unit root test
        - DF-GLS Test: DFGLS, ERS DF-GLS test, GLS-detrended Dickey-Fuller test
        - ERS Point Optimal Test: ERS test, point-optimal test, $$P_T$$ test
        - Ng-Perron Test: Ng-Perron M tests, MZa, MZt, MSB, MPT

        Referenced against:
        - statsmodels, adfuller (Augmented Dickey-Fuller Test): https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
        - arch, PhillipsPerron (Phillips-Perron Test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.PhillipsPerron.html
        - arch, DFGLS (DF-GLS Test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.DFGLS.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (str, optional): The test. Options are: "augmented_dickey_fuller" (Augmented
            Dickey-Fuller Test), "phillips_perron" (Phillips-Perron Test), "zivot_andrews"
            (Zivot-Andrews Test, with a structural break), "dickey_fuller_gls" (DF-GLS Test),
            "ers_point_optimal" (ERS Point Optimal Test), "ng_perron" (Ng-Perron Test, four
            statistics). Defaults to "augmented_dickey_fuller".
            regression (str, optional): Which deterministic terms to include. For
            "augmented_dickey_fuller" one of "n" (none), "c" (constant) or "ct" (constant and trend);
            for "phillips_perron", "dickey_fuller_gls", "ers_point_optimal" and "ng_perron" one of
            "c" or "ct" ("n" is not supported, see
            `econometrics.unitroot_model.get_phillips_perron_test` for why); for "zivot_andrews"
            which break to allow for, one of "c" (a break in the level/intercept), "t" (a break in
            the trend slope) or "ct" (both). Defaults to "c".
            max_lag (int, optional): The maximum number of lagged differences to consider in the AIC
            lag search of "augmented_dickey_fuller", "zivot_andrews" (which selects a single lag
            length and reuses it for every break date), "dickey_fuller_gls" and
            "ers_point_optimal", and in the modified AIC search of "ng_perron". Not used with
            "phillips_perron". Defaults to the Schwert (1989) rule of thumb, capped at (n - 5) // 3
            for short samples.
            lags (int, optional): The truncation lag for the Newey-West long-run variance estimate of
            "phillips_perron", or a fixed number of lagged differences instead of the AIC search for
            "dickey_fuller_gls" and "ers_point_optimal"; not used by the other methods. Defaults to
            None, meaning the Schwert (1989) rule ceil(12 * (n / 100) ** 0.25), capped for short
            samples as the ADF lag search is, for "phillips_perron" and the AIC search for the
            other two.
            trim (float, optional): The fraction of observations excluded from the candidate break
            date search at the start and end of the sample, for "zivot_andrews" only. Must be in
            [0, 1/3). Defaults to 0.15.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The test statistic ("ADF Statistic", "Phillips-Perron Statistic",
            "Zivot-Andrews Statistic", "DF-GLS Statistic" or "Point-Optimal Statistic"), its p-value,
            the lags used (the Newey-West truncation lag for Phillips-Perron), the observations used,
            the 1%/5%/10% critical values, and whether the unit root is rejected at the 5% level, per
            asset. The Zivot-Andrews test adds the (0-indexed) position of the selected break date
            within the used sample ("Break Index"). The point-optimal test has no p-value row, and
            the DF-GLS test with a trend a NaN p-value, as only critical values are published. The
            Ng-Perron tests give MZa, MZt, MSB and MPT with their 5% critical values instead. An
            asset with fewer than 10 observations or a constant price has NaN values.

        Notes:
        - `regression` sets the deterministic terms: a constant by default, a constant and trend with
        "ct", and none with "n" (the Augmented Dickey-Fuller Test only). For the Zivot-Andrews Test it
        sets the break instead: the level ("c"), the trend ("t") or both ("ct").
        - The lag searches run up to `max_lag`, or the rule above when it is not given; `lags` sets the
        Phillips-Perron truncation lag, or a fixed number of lagged changes for the DF-GLS Test and the
        ERS Point Optimal Test.
        - The Zivot-Andrews break search leaves out the first and last `trim` (0.15 by default) of the
        sample, and selects the lag length once, reusing it for every break date. Its p-value is the
        approximation that statsmodels' `zivot_andrews` gives.
        - The Ng-Perron Test reports MZa, MZt, MSB and MPT with their 5% critical values, and its
        rejection flag follows MZt.
        - The Phillips-Perron p-value is MacKinnon's (1994) approximation and its critical values the
        finite-sample MacKinnon (2010) ones.
        - The DF-GLS lag search follows the ADF test (the AIC on the sample of the largest lag), so
        its lag can differ from arch's DFGLS search; with the same lag the statistics are equal.
        - The DF-GLS critical values and p-value with a constant come from our own simulation of random walks
        with no lagged differences (1,000,000 per sample size, from 10 to 2,000 observations), fitted in $$1 / T$$.
        They agree with arch's DFGLS critical values within about 0.01 at 200 observations; the lag search can
        change the sample size, so the lagged cases use the same distribution as the simulation.
        - The point-optimal critical values are interpolated linearly in $$1 / T$$ between the sample
        sizes of Table I of Elliott, Rothenberg and Stock (1996) (50, 100, 200, 500 and infinity).
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "USDJPY", "GBPUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_unit_root_test()
        ```

        Which returns:

        |                       |    EURUSD |    USDJPY |    GBPUSD |
        |:----------------------|----------:|----------:|----------:|
        | ADF Statistic         |   -2.0711 |   -1.6878 |   -1.8861 |
        | P-Value               |    0.2563 |    0.4374 |    0.3386 |
        | Lags Used             |    2      |    0      |    0      |
        | Observations          | 1336      | 1351      | 1343      |
        | Critical Value 1%     |   -3.4353 |   -3.4352 |   -3.4352 |
        | Critical Value 5%     |   -2.8637 |   -2.8637 |   -2.8637 |
        | Critical Value 10%    |   -2.5679 |   -2.5679 |   -2.5679 |
        | Reject Unit Root (5%) |    0      |    0      |    0      |
        """
        check_option(
            "method",
            method,
            (
                "augmented_dickey_fuller",
                "phillips_perron",
                "zivot_andrews",
                "dickey_fuller_gls",
                "ers_point_optimal",
                "ng_perron",
            ),
        )

        period = period if period else "daily"
        prices = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        # Each test keeps its own lag parameter: the ADF and Zivot-Andrews tests search the
        # lag length by AIC up to max_lag, Phillips-Perron takes the Newey-West truncation lag.
        if method == "phillips_perron":
            values = {
                ticker: unitroot_model.get_phillips_perron_test(
                    prices[ticker], regression=regression, lags=lags
                )
                for ticker in prices.columns
            }
        elif method == "dickey_fuller_gls":
            values = {
                ticker: unitroot_model.get_dfgls_test(
                    prices[ticker], regression=regression, max_lag=max_lag, lags=lags
                )
                for ticker in prices.columns
            }
        elif method == "ers_point_optimal":
            values = {
                ticker: unitroot_model.get_ers_point_optimal_test(
                    prices[ticker], regression=regression, max_lag=max_lag, lags=lags
                )
                for ticker in prices.columns
            }
        elif method == "ng_perron":
            values = {
                ticker: unitroot_model.get_ng_perron_test(
                    prices[ticker], regression=regression, max_lag=max_lag
                )
                for ticker in prices.columns
            }
        elif method == "zivot_andrews":
            values = {
                ticker: unitroot_model.get_zivot_andrews_test(
                    prices[ticker], max_lag=max_lag, regression=regression, trim=trim
                )
                for ticker in prices.columns
            }
        else:
            values = {
                ticker: unitroot_model.get_augmented_dickey_fuller(
                    prices[ticker], max_lag=max_lag, regression=regression
                )
                for ticker in prices.columns
            }

        return apply_rounding(
            pd.DataFrame(values), rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_kpss_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        regression: str = "c",
        lags: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test per asset: whether the prices
        are stationary, around a constant or a trend, rather than having a unit root.

        The Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test asks whether a series is stationary, around a constant or a
        trend: the null hypothesis is that it is, the alternative that it has a unit root. It reverses the hypotheses
        of the Augmented Dickey-Fuller test, whose null hypothesis is the unit root, and Kwiatkowski et al. (1992)
        propose using the two together: the ADF test rejecting a unit root and the KPSS test failing to reject
        stationarity together point to stationarity, while the two tests disagreeing flags an ambiguous case.

        The test regresses the series on a constant, or a constant and a trend, and asks whether the cumulative sums
        of the residuals wander further than a stationary series allows.

        The formula for the KPSS test is as follows:

        - Y_t = alpha + e_t
        - Y_t = alpha + beta * t + e_t
        - S_t = sum(i=1..t, hat(e_i))
        - KPSS = sum(t=1..n, S_t^2) / (n^2 * lambda^2)
        - lambda^2 = sum(t=1..n, hat(e_t)^2) / n + (2 / n) * sum(s=1..l, (1 - s / (l + 1)) * sum(t=s+1..n, hat(e_t) * hat(e(t-s))))

        Where $$Y_t$$ is the level of the series, fitted by OLS with a constant (the default, the first line) or with a
        constant and a trend (the second line), $$hat(e_t)$$ are the residuals, $$S_t$$ their cumulative sum over n
        observations and $$lambda^2$$ the long-run variance with l lags.

        A large statistic rejects stationarity. The p-value is interpolated from the KPSS (1992) critical value table,
        so it is bounded between 0.01 and 0.10.

        For more information about the method, see the following papers:

        - Kwiatkowski, D., Phillips, P.C.B., Schmidt, P., & Shin, Y. (1992). "Testing the Null
        Hypothesis of Stationarity against the Alternative of a Unit Root." Journal of
        Econometrics, 54(1-3), 159-178.
        - Hobijn, B., Franses, P.H. and Ooms, M. (2004). "Generalizations of the KPSS-test for
        Stationarity." Statistica Neerlandica, 58(4), 483-502.

        Also known as: Kwiatkowski-Phillips-Schmidt-Shin test.

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            regression (str, optional): Which deterministic term to remove before testing. Options
            are: "c" (constant, level-stationarity), "ct" (constant and trend, trend-stationarity).
            Defaults to "c".
            lags (int, optional): The truncation lag for the long-run variance estimate. Defaults
            to `statsmodels`' automatic (Hobijn, Franses & Ooms, 2004) bandwidth selection.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The KPSS statistic, its p-value, truncation lag used, observations used,
            1%/2.5%/5%/10% critical values, and whether stationarity is rejected at the 5% level,
            per asset. An asset with fewer than 10 observations has NaN values.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - $$Y_t$$ is the column level (Adj Close by default). l is the number of lags given or, by default, the Hobijn,
          Franses and Ooms (2004) automatic bandwidth.
        - The test runs statsmodels' kpss.
        - Related measures: `get_unit_root_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "^N225"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_kpss_test()
        ```

        Which returns:

        |                          |      ^GSPC |      ^N225 |
        |:-------------------------|-----------:|-----------:|
        | KPSS Statistic           |    4.73448 |    4.79639 |
        | P-Value                  |    0.01    |    0.01    |
        | Lags Used                |   21       |   21       |
        | Observations             | 1299       | 1298       |
        | Critical Value 1%        |    0.739   |    0.739   |
        | Critical Value 2.5%      |    0.574   |    0.574   |
        | Critical Value 5%        |    0.463   |    0.463   |
        | Critical Value 10%       |    0.347   |    0.347   |
        | Reject Stationarity (5%) |    1       |    1       |
        """
        period = period if period else "daily"
        prices = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        result = pd.DataFrame(
            {
                ticker: unitroot_model.get_kpss_test(
                    prices[ticker], regression=regression, lags=lags
                )
                for ticker in prices.columns
            }
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_engle_granger_cointegration(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        method: Literal[
            "engle_granger", "phillips_ouliaris", "gregory_hansen"
        ] = "engle_granger",
        regression: str = "c",
        max_lag: int | None = None,
        lags: int | None = None,
        trim: float = 0.15,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Engle-Granger test for every ordered pair of tickers: whether the two prices
        are cointegrated, held together by a long-run equilibrium so that the spread reverts.

        The Engle-Granger Test (EG) is the two-step test of Engle and Granger (1987) for cointegration. Two individually
        non-stationary series, such as two stock prices that each follow a random walk, are cointegrated if some linear
        combination of them is stationary: they share a long-run equilibrium even though each wanders on its own in the
        short run. If two assets are cointegrated, the spread between them reverts to its equilibrium level, so the
        spread itself can be traded, with the slope of the regression of one price on the other as the hedge ratio. A
        residual-based test of cointegration asks whether the residual of that regression, the spread, has a unit root
        (no cointegration, the null hypothesis) or is stationary (cointegration, the alternative). The result depends on
        which ticker is the dependent one, so the two orderings of a pair can disagree; the Johansen test treats the
        pair without that choice. Cointegration found in one window can break down in the next; testing again on a later
        sample shows whether the relation holds.

        The first step estimates the long-run relation by OLS, the second runs an Augmented Dickey-Fuller test on its
        residuals. Because the residuals come from a fitted regression, which makes them look as stationary as possible,
        the statistic needs its own, more negative, critical values instead of those of the ordinary unit root test.

        The formula for the Engle-Granger Test starts with the OLS regression of the dependent price on the independent
        one, whose residual $$u_t$$ is the spread:

        - A_t = alpha + beta * B_t + u_t

        It then runs an ADF regression without a constant on these residuals and takes the t-statistic of their lagged
        level:

        - Delta u_t = gamma * u(t-1) + sum(i=1..p, delta_i * Delta u(t-i)) + epsilon_t
        - EG = hat(gamma) / SE(hat(gamma))

        Where $$A_t$$ and $$B_t$$ are the prices of the dependent and the independent ticker, $$alpha$$ the constant,
        $$beta$$ the hedge ratio, $$Delta u_t$$ the change of the residual, $$delta_i$$ the coefficients of the p lagged
        changes (chosen by the Akaike information criterion, AIC), $$epsilon_t$$ the error and SE the standard error. EG
        is compared with the cointegration critical values and p-values of MacKinnon (1994, 2010) for two variables. The
        more negative EG, the stronger the evidence of cointegration: no cointegration is rejected when the p-value is
        below the significance level. How fast the spread reverts follows from gamma itself, not from the statistic: with
        no lagged changes its half-life is $$ln(0.5) / ln(1 + gamma)$$ periods. The test inherits the low power of the
        unit root test, so a slowly reverting spread is often not recognised as cointegrated on a short sample, and the
        hedge ratio's OLS standard errors are not valid for inference.

        The Phillips-Ouliaris Test (PO) is the residual-based test of Phillips and Ouliaris (1990), which corrects the
        autocorrelation of the residuals nonparametrically, with a long-run variance, as the Phillips-Perron test does for
        a single series, instead of with lagged differences. It adds two statistics, $$P_u$$ and $$P_z$$, that compare the
        variance of the spread with its long-run variance; $$P_z$$ does not depend on which ticker is the dependent one.

        The formula for the Phillips-Ouliaris Test starts from the residuals $$u_t$$ of the OLS regression of the
        dependent on the independent price, $$A_t = alpha + beta * B_t + u_t$$, and fits a first-order autoregression to
        them by OLS:

        - u_t = hat(rho) * u(t-1) + k_t
        - s_k^2 = sum(k_t^2) / T

        The statistics $$Z_t$$ and $$Z_alpha$$ correct the t-statistic and the normalised coefficient of that
        autoregression with the long-run variance $$s_l^2$$ of its residuals $$k_t$$:

        - Z_t = (hat(rho) - 1) * sqrt(sum(u(t-1)^2)) / s_l - 0.5 * (s_l^2 - s_k^2) / (s_l * sqrt(sum(u(t-1)^2) / T^2))
        - Z_alpha = n * (hat(rho) - 1) - 0.5 * (s_l^2 - s_k^2) / (sum(u(t-1)^2) / T^2)

        The variance ratio statistics take the long-run covariance $$hat(Omega)$$ of the residuals $$xi_t$$ of a
        first-order vector autoregression of the pair $$z_t$$:

        - z_t = c + Pi * z(t-1) + xi_t
        - omega_c = hat(omega_{1,1}) - hat(omega_{1,2})^2 / hat(omega_{2,2})
        - M = sum(z_{d,t} * z_{d,t}') / T
        - P_u = n * omega_c / (sum(u_t^2) / T)
        - P_z = n * Tr(hat(Omega) * M^(-1))

        Where $$A_t$$ and $$B_t$$ are the two prices, $$z_t$$ the pair of both, $$z_{d,t}$$ the pair demeaned, T the
        number of observations and $$n = T - 1$$, $$s_l^2$$ the Newey-West long-run variance of $$k_t$$ with truncation
        lag l (its sums divided by T, as $$s_k^2$$), $$hat(omega_{i,j})$$ the elements of $$hat(Omega)$$, $$omega_c$$
        the long-run variance of the dependent price given the independent one, c and Pi the coefficients of the vector
        autoregression and Tr the trace. $$Z_t$$ takes the MacKinnon p-value and critical values of the Engle-Granger
        Test. $$Z_alpha$$ rejects no cointegration below, $$P_u$$ and $$P_z$$ above the asymptotic critical values of
        Phillips and Ouliaris (1990) for one regressor with a constant.

        A $$Z_t$$ or $$Z_alpha$$ below its critical value, or a $$P_u$$ or $$P_z$$ above its own, rejects the null of no
        cointegration, so the two prices share a long-run relation. $$P_z$$ does not depend on which ticker is the
        dependent one, so it is the statistic to read when the order of the pair is arbitrary. Like the Phillips-Perron
        test, the statistics are robust to general autocorrelation of the spread but sensitive to strongly negative
        autocorrelation and to the choice of the truncation lag.

        The Gregory-Hansen Test is the residual-based test of Gregory and Hansen (1996) that allows the long-run relation
        to shift once at an unknown date. A pair whose level or hedge ratio changed, through a merger, a change in index
        weights or a new regime, looks not cointegrated to the Engle-Granger Test, while it is cointegrated before and
        after the shift. The test searches every candidate date for the break that makes the residuals most stationary.

        The formula for the Gregory-Hansen Test defines, for a break date $$T_B$$, a dummy $$phi_t$$ that switches on from
        the break:

        - phi_t = 1 if t >= T_B
        - phi_t = 0 if t < T_B

        It fits one of three regressions by OLS, a level shift, a level shift with a trend or a regime shift of both the
        level and the hedge ratio:

        - A_t = mu_1 + mu_2 * phi_t + alpha * B_t + e_t
        - A_t = mu_1 + mu_2 * phi_t + beta * t + alpha * B_t + e_t
        - A_t = mu_1 + mu_2 * phi_t + alpha_1 * B_t + alpha_2 * B_t * phi_t + e_t

        For every break date it computes the ADF statistic and the Phillips-Ouliaris $$Z_t$$ and $$Z_alpha$$ of the
        residuals $$e_t$$ and keeps the smallest of each:

        - ADF_star = min(ADF(T_B))
        - Z_{t,star} = min(Z_t(T_B))
        - Z_{alpha,star} = min(Z_alpha(T_B))

        Where $$A_t$$ and $$B_t$$ are the two prices, $$mu_1$$ the level before the break and $$mu_2$$ its shift, alpha
        the hedge ratio ($$alpha_1$$ before and $$alpha_1 + alpha_2$$ after the break in the regime shift), $$beta * t$$
        the trend and $$e_t$$ the residual. The minimum runs over every break date outside the first and last 15% of the
        sample. $$ADF_star$$, $$Z_{t,star}$$ and $$Z_{alpha,star}$$ (ADF*, Zt* and Z alpha*) reject no cointegration below
        the critical values of Gregory and Hansen (1996), and the date of the minimum estimates the break. Only critical
        values are published, so there are no p-values. A rejection does not by itself show that a break occurred: the
        test also rejects for a pair that is cointegrated without a break, where the Engle-Granger Test suffices.

        For more information about the methods, see the following papers:

        - Engle-Granger Test: Engle, R.F. and Granger, C.W.J. (1987). "Co-integration and Error Correction:
        Representation, Estimation, and Testing." Econometrica, 55(2), 251-276.
        - Engle-Granger Test, Phillips-Ouliaris Test: MacKinnon, J.G. (1994). "Approximate Asymptotic Distribution
        Functions for Unit-Root and Cointegration Tests." Journal of Business & Economic Statistics, 12(2), 167-176.
        - Engle-Granger Test, Phillips-Ouliaris Test: MacKinnon, J.G. (2010). "Critical Values for Cointegration
        Tests." Queen's Economics Department Working Paper No. 1227.
        - Engle-Granger Test: Schwert, G.W. (1989). "Tests for Unit Roots: A Monte Carlo Investigation." Journal of
        Business & Economic Statistics, 7(2), 147-159.
        - Phillips-Ouliaris Test: Phillips, P.C.B. and Ouliaris, S. (1990). "Asymptotic Properties of Residual Based
        Tests for Cointegration." Econometrica, 58(1), 165-193.
        - Gregory-Hansen Test: Gregory, A.W. and Hansen, B.E. (1996). "Residual-Based Tests for Cointegration in
        Models with Regime Shifts." Journal of Econometrics, 70(1), 99-126.

        Also known as:
        - Engle-Granger Test: EG test, Engle-Granger cointegration test, residual-based cointegration test
        - Phillips-Ouliaris Test: PO test, Phillips-Ouliaris cointegration test, Pu, Pz
        - Gregory-Hansen Test: GH test, cointegration with a structural break, regime shift cointegration

        Referenced against:
        - statsmodels, coint (Engle-Granger Test): https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html
        - arch, phillips_ouliaris (Phillips-Ouliaris Test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.phillips_ouliaris.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (str, optional): The test. Options are: "engle_granger" (Engle-Granger Test),
            "phillips_ouliaris" (Phillips-Ouliaris Test), "gregory_hansen" (Gregory-Hansen Test,
            with a structural break). Defaults to "engle_granger".
            regression (str, optional): The break model of "gregory_hansen"; not used by the other
            methods. Options are: "c" (level shift), "ct" (level shift with trend), "cs" (regime
            shift of the level and the hedge ratio). Defaults to "c".
            max_lag (int, optional): The maximum number of lagged differences to consider in the
            underlying ADF test on the residuals ("engle_granger" and "gregory_hansen"). Defaults to
            the Schwert (1989) rule of thumb, capped at (n - 5) // 3 for short samples.
            lags (int, optional): The truncation lag of the long-run variances of
            "phillips_ouliaris" and of Zt* and Zα* of "gregory_hansen". Defaults to the Schwert
            (1989) rule of thumb, capped at (n - 5) // 3 for short samples.
            trim (float, optional): The fraction of observations left out of the break date
            search at each end, for "gregory_hansen" only. Defaults to 0.15.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per ordered `(Dependent, Independent)` ticker pair, with the
            Engle-Granger statistic, its p-value, 1%/5%/10% critical values, and whether
            cointegration is found at the 5% level -- the test is not symmetric (normalizing on
            the dependent ticker matters), so both orderings of every pair are included. A pair
            with fewer than 10 common observations has NaN values. The Phillips-Ouliaris tests
            give Ẑt in place of the Engle-Granger statistic and add Ẑα, P̂u and P̂z with their 5%
            critical values; the Gregory-Hansen test gives ADF* with its break date and adds Zt*
            and Zα* with their 5% critical values (no p-values, as only critical values are
            published).

        Notes:
        - The ADF lag search on the residuals runs up to `max_lag`, by default the Schwert (1989) rule
        capped at $$floor((n - 5) / 3)$$; `lags` sets the truncation lag of the Phillips-Ouliaris long-run
        variances and of Zt* and Z alpha* of the Gregory-Hansen Test.
        - The Gregory-Hansen Test fits the level shift by default; `regression` selects the level
        shift with trend ("ct") or the regime shift ("cs"). Its break search leaves out the first and
        last `trim` (0.15 by default) of the sample, chooses the ADF lags once on the residuals without
        a break, and its rejection flag and break date follow ADF*.
        - The Phillips-Ouliaris Ẑt, P̂u and P̂z equal arch's. arch scales $$hat(rho) - 1$$ in Ẑα by T
        where Phillips and Ouliaris (1990) use n = T - 1, so arch's Ẑα differs from this one by
        $$hat(rho) - 1$$.
        - A pair with a constant series or two exactly collinear series has NaN values, with a
        logged warning: the spread has no variance to test.
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        engle_granger = toolkit.econometrics.get_engle_granger_cointegration()

        # The 1% and 10% critical values follow the same pattern as the 5% one.
        engle_granger[["Engle-Granger Statistic", "P-Value", "Critical Value 5%", "Cointegrated (5%)"]]
        ```

        Which returns:

        |     |     |   Engle-Granger Statistic |   P-Value |   Critical Value 5% | Cointegrated (5%)   |
        |:----|:----|--------------------------:|----------:|--------------------:|:--------------------|
        | KO  | PEP |                   -1.0287 |    0.8973 |              -3.341 | False               |
        | PEP | KO  |                   -2.0562 |    0.4993 |              -3.341 | False               |
        """
        check_option(
            "method", method, ("engle_granger", "phillips_ouliaris", "gregory_hansen")
        )

        period = period if period else "daily"
        prices = self._get_series_column(period, column)

        pairs = self._all_ordered_pairs(include_benchmark=include_benchmark)
        logger.info("Computing %d dependent/independent ticker pairs", len(pairs))

        if method == "phillips_ouliaris":
            rows = {
                (a, b): cointegration_model.get_phillips_ouliaris_cointegration(
                    prices[a], prices[b], lags=lags
                )
                for a, b in pairs
            }
        elif method == "gregory_hansen":
            rows = {
                (a, b): cointegration_model.get_gregory_hansen_cointegration(
                    prices[a],
                    prices[b],
                    regression=regression,
                    max_lag=max_lag,
                    lags=lags,
                    trim=trim,
                )
                for a, b in pairs
            }
        else:
            rows = {
                (a, b): cointegration_model.get_engle_granger_cointegration(
                    prices[a], prices[b], max_lag=max_lag
                )
                for a, b in pairs
            }

        # Transposing rows that mix numbers and a boolean leaves object columns, which
        # pandas does not round, so the numeric columns are restored first.
        result = pd.DataFrame(rows).T.infer_objects()
        result.index = result.index.set_names(["Dependent", "Independent"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_johansen_cointegration(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        det_order: int = 0,
        lags: int = 1,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Johansen test across every ticker: how many long-run equilibrium
        relationships (cointegrating relations) hold the prices together.

        The Johansen test finds how many long-run equilibrium relationships, cointegrating relations, hold a group of
        prices together. The Engle-Granger test only handles two assets and imposes an arbitrary normalization (which
        asset is "dependent"). Johansen's test generalizes this to $$N >= 2$$ assets at once by testing the rank of the
        long-run coefficient matrix in a Vector Error Correction Model (VECM) fitted to all assets jointly. The null
        hypothesis of each step is that the rank is at most r, the alternative that it is larger.

        The formula for the Johansen test is as follows:

        - Delta Y_t = Pi * Y(t-1) + sum(i=1..k, Gamma_i * Delta Y(t-i)) + mu + epsilon_t
        - Trace(r) = -T * sum(i=r+1..N, ln(1 - lambda_i))
        - Max Eigenvalue(r) = -T * ln(1 - lambda_{r+1})

        Where $$Y_t$$ is the vector of price levels of the N assets, Pi the long-run coefficient matrix, $$Gamma_i$$ the
        short-run coefficients of k lags, T the number of observations and $$mu$$ the deterministic term: none (Johansen's
        case 1), an unrestricted constant (the default, case 3) or a linear trend (the levels are linearly detrended
        before the test, evaluated against the case 5 critical values). $$lambda_1$$ to $$lambda_N$$, from the largest to
        the smallest, are the eigenvalues of
        the reduced-rank regression of $$Delta Y_t$$ on $$Y(t-1)$$, both corrected for the lagged differences and $$mu$$.

        Each statistic rejects "rank <= r" at the 5% level when it exceeds its 95% critical value. The estimated rank
        equals the number of independent cointegrating relationships among the assets: rank 0 means none of them are
        cointegrated, rank N means the whole system is already stationary in levels, and a rank in between means that
        many independent stationary combinations exist among the N individually non-stationary price series.

        The trace and the maximum eigenvalue statistic test the same ranks against different alternatives. The trace
        test sets "rank <= r" against any larger rank, so it weighs all remaining eigenvalues together, and the
        maximum eigenvalue test against exactly one more relation, so it looks only at the next one. The rank is
        read from the first r that is not rejected, going up from 0. When the two disagree, the trace test is the
        more robust to non-normal errors (Cheung and Lai, 1993), and the disagreement itself says the evidence for the
        extra relation is weak. Both have low power in short samples and depend on the lag length and the
        deterministic terms, so a rank found in one window may not hold in the next.

        For more information about the method, see the following papers:

        - Johansen, S. (1988). "Statistical Analysis of Cointegration Vectors." Journal of
        Economic Dynamics and Control, 12(2-3), 231-254.
        - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in
        Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.
        - MacKinnon, J.G., Haug, A.A., & Michelis, L. (1999). "Numerical Distribution
        Functions of Likelihood Ratio Tests for Cointegration." Journal of Applied
        Econometrics, 14(5), 563-577.
        - Cheung, Y.-W. and Lai, K.S. (1993). "Finite-Sample Sizes of Johansen's Likelihood Ratio Tests for
        Cointegration." Oxford Bulletin of Economics and Statistics, 55(3), 313-328.

        Also known as: Johansen procedure, trace test, maximum eigenvalue test, cointegration rank test.

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            det_order (int, optional): Which deterministic term to include: -1 (none,
            Johansen's case 1), 0 (an unrestricted constant, case 3) or 1 (a linear trend,
            evaluated against the case 5 critical values). The critical values are those of
            MacKinnon, Haug & Michelis (1999). Defaults to 0.
            lags (int, optional): The number of lagged first differences to include as
            short-run dynamics. Defaults to 1.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers tested jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per candidate cointegration rank `r = 0, ..., N-1`, with the
            corresponding eigenvalue, trace statistic, max-eigenvalue statistic, their 90%/95%/99%
            critical values, and whether each is rejected at the 5% level. The estimated rank is the
            first row (in rank order) that is NOT rejected. With fewer observations than the
            VECM needs (the tickers times lags + 1, plus the tickers, plus 3) every row
            is NaN.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - $$Y_t$$ holds the column levels (Adj Close by default), with $$k = 1$$ lag by default.
        - The test runs statsmodels' `coint_johansen`.
        - Related measures: `get_engle_granger_cointegration`, `get_johansen_restriction_test`, `get_vecm_forecast`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        johansen = toolkit.econometrics.get_johansen_cointegration()

        # The maximum eigenvalue statistic columns follow the same pattern as the trace ones.
        johansen[["Eigenvalue", "Trace Statistic", "Trace Critical Value 5%", "Reject (Trace, 5%)"]]
        ```

        Which returns:

        |        |   Eigenvalue |   Trace Statistic |   Trace Critical Value 5% | Reject (Trace, 5%)   |
        |:-------|-------------:|------------------:|--------------------------:|:---------------------|
        | r <= 0 |       0.0107 |           13.8983 |                   15.4943 | False                |
        | r <= 1 |       0.0003 |            0.3614 |                    3.8415 | False                |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        prices = self._get_series_column(period, column, tickers)

        result = cointegration_model.get_johansen_cointegration(
            prices[tickers], det_order=det_order, lags=lags
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_cointegrating_regression(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        method: str = "dynamic_ols",
        leads_lags: int | None = None,
        bandwidth: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the cointegrating regression for every ordered pair of tickers: the long-run
        hedge ratio of one price on another, estimated efficiently and with standard errors that
        are valid when the prices are cointegrated.

        A cointegrating regression estimator gives the slope of one cointegrated price on another, the hedge ratio of a
        pairs trade, with a standard error that can be used to judge it. When two prices are cointegrated, the OLS slope
        of one on the other is consistent, it converges to the true long-run relation even faster than in an ordinary
        regression, but its standard errors and t-statistics are not valid: the regression errors are autocorrelated and
        correlated with the shocks of the regressor, which biases the slope in finite samples and makes its distribution
        non-standard. A cointegrating regression estimator corrects this. The estimators assume that the pair is
        cointegrated; a cointegration test, such as the Engle-Granger test, comes first.

        The Dynamic OLS (DOLS) of Stock and Watson (1993) corrects the regression by adding leads and lags of the
        changes of the regressor. These soak up the correlation between the regression errors and the regressor's
        shocks, so that the remaining errors only need a correction for their autocorrelation. It is simple, as it is an
        ordinary regression with extra terms.

        The formula for the Dynamic OLS regresses the dependent price on the independent one and p leads and p lags of
        its changes, fitted by OLS:

        - A_t = alpha + beta * B_t + sum(j=-p..p, gamma_j * Delta B(t-j)) + e_t

        The covariance of the constant and the slope scales the OLS one by the long-run variance of the errors instead of
        their variance:

        - cov(hat(alpha), hat(beta)) = hat(omega)^2 * (X' * X)^(-1)

        Where $$A_t$$ and $$B_t$$ are the prices of the dependent and the independent ticker, $$alpha$$ the constant,
        $$beta$$ the long-run slope (the hedge ratio), $$Delta B_t$$ the change of $$B_t$$, $$gamma_j$$ the coefficients
        of the leads and lags, $$e_t$$ the error, X the matrix of all the regressors and $$hat(omega)^2$$ the Newey-West
        long-run variance of the residuals. The number of leads and lags p minimises the Bayesian information criterion
        (BIC) when it is not given. The slope's t-statistic is standard normal, with a two-sided p-value: a p-value below
        the significance level means the hedge ratio differs from 0, and the standard error gives its confidence interval.
        Too few leads and lags leave part of the bias, too many cost observations at both ends of the sample.

        The Fully Modified OLS (FMOLS) of Phillips and Hansen (1990) corrects the OLS regression afterwards instead of
        adding terms to it: it removes the part of the dependent price that the regressor's shocks explain in the long
        run, and the bias that the correlation of those shocks with the errors leaves in the slope, with nonparametric
        estimates of the long-run covariances.

        The formula for the Fully Modified OLS starts from the static OLS regression of the dependent on the independent
        price and pairs its residual $$hat(u_t)$$ with the change of the regressor $$Delta B_t$$ into $$w_t$$, for
        $$t = 2$$, ..., T:

        - A_t = alpha + beta * B_t + u_t

        It estimates the covariance $$hat(Sigma)$$ of $$w_t$$, the weighted sum $$hat(Lambda)$$ of its autocovariances up
        to the truncation lag l, and from them the long-run covariance $$hat(Omega)$$ and the one-sided long-run
        covariance $$hat(Delta)$$:

        - hat(Sigma) = sum(t=2..T, w_t * w_t') / n
        - hat(Lambda) = sum(s=1..l, (1 - s / (l + 1)) * sum(t=s+2..T, w(t-s) * w_t') / n)
        - hat(Omega) = hat(Sigma) + hat(Lambda) + hat(Lambda)'
        - hat(Delta) = hat(Sigma) + hat(Lambda)

        The correction removes from the dependent price what the regressor's shocks explain in the long run, and the bias
        term $$hat(delta_plus)$$ from the slope:

        - A_{plus,t} = A_t - (hat(omega_{1,2}) / hat(omega_{2,2})) * Delta B_t
        - hat(delta_plus) = hat(Delta_{2,1}) - hat(Delta_{2,2}) * hat(omega_{2,1}) / hat(omega_{2,2})
        - hat(theta) = (Z' * Z)^(-1) * (Z' * A_plus - n * e_2 * hat(delta_plus))

        The covariance of the estimates scales the OLS one by the long-run variance of the errors given the regressor's
        shocks:

        - omega_c = hat(omega_{1,1}) - hat(omega_{1,2}) * hat(omega_{2,2})^(-1) * hat(omega_{2,1})
        - cov(hat(theta)) = omega_c * (Z' * Z)^(-1)

        Where $$A_t$$ and $$B_t$$ are the prices of the dependent and the independent ticker, $$alpha$$ the constant and
        $$beta$$ the long-run slope (the hedge ratio), T the number of observations and $$n = T - 1$$, l the truncation
        lag, $$hat(omega_{i,j})$$ and $$hat(Delta_{i,j})$$ the elements of $$hat(Omega)$$ and $$hat(Delta)$$,
        $$hat(theta)$$ the estimates of the constant and the slope, $$Z_t$$ the regressors 1 and $$B_t$$ and $$e_2$$ the
        vector (0, 1)'. The slope's t-statistic is standard normal, with a two-sided p-value: a p-value below the
        significance level means the hedge ratio differs from 0. The estimate depends on the truncation lag l, and in
        small samples it can keep part of the bias that it corrects asymptotically.

        The Canonical Cointegrating Regression (CCR) of Park (1992) transforms both series before the regression instead
        of correcting the estimates afterwards: the transformed series have errors that are no longer correlated with the
        regressor's shocks, so OLS on them is efficient and its t-statistics standard normal.

        The formula for the Canonical Cointegrating Regression starts from the static OLS regression of the dependent on
        the independent price and pairs its residual $$hat(u_t)$$ with the change of the regressor $$Delta B_t$$ into
        $$w_t$$, for $$t = 2$$, ..., T:

        - A_t = alpha + beta * B_t + u_t

        It estimates the covariance $$hat(Sigma)$$ of $$w_t$$, the weighted sum $$hat(Lambda)$$ of its autocovariances up
        to the truncation lag l, and from them the long-run covariance $$hat(Omega)$$ and the one-sided long-run
        covariance $$hat(Delta)$$:

        - hat(Sigma) = sum(t=2..T, w_t * w_t') / n
        - hat(Lambda) = sum(s=1..l, (1 - s / (l + 1)) * sum(t=s+2..T, w(t-s) * w_t') / n)
        - hat(Omega) = hat(Sigma) + hat(Lambda) + hat(Lambda)'
        - hat(Delta) = hat(Sigma) + hat(Lambda)

        Both series are transformed with these moments, the regressor with G and the dependent price with H:

        - G = hat(Sigma)^(-1) * hat(Gamma_2)
        - B_{star,t} = B_t - G' * w_t
        - H = G * hat(beta_OLS) + e_2 * hat(omega_{1,2}) / hat(omega_{2,2})
        - A_{star,t} = A_t - H' * w_t

        The OLS regression of the transformed dependent price on the transformed regressor gives the estimates and their
        covariance:

        - hat(theta) = (Z_star' * Z_star)^(-1) * Z_star' * A_star
        - omega_c = hat(omega_{1,1}) - hat(omega_{1,2}) * hat(omega_{2,2})^(-1) * hat(omega_{2,1})
        - cov(hat(theta)) = omega_c * (Z_star' * Z_star)^(-1)

        Where $$A_t$$ and $$B_t$$ are the prices of the dependent and the independent ticker, $$alpha$$ the constant and
        $$beta$$ the long-run slope (the hedge ratio), $$hat(beta_OLS)$$ its static OLS estimate, T the number of
        observations and $$n = T - 1$$, l the truncation lag, $$hat(omega_{i,j})$$ and $$hat(Delta_{i,j})$$ the elements
        of $$hat(Omega)$$ and $$hat(Delta)$$, $$hat(Gamma_2)$$ the second column of $$hat(Delta)'$$, $$e_2$$ the vector
        (0, 1)', $$Z_{star,t}$$ the regressors 1 and $$B_{star,t}$$ and $$hat(theta)$$ the estimates of the constant and
        the slope. The slope's t-statistic is standard normal, with a two-sided p-value: a p-value below the significance
        level means the hedge ratio differs from 0. It shares the asymptotic properties of the Fully Modified OLS and,
        like it, depends on the truncation lag l.

        For more information about the methods, see the following papers:

        - Dynamic OLS: Stock, J.H. and Watson, M.W. (1993). "A Simple Estimator of Cointegrating Vectors in
        Higher Order Integrated Systems." Econometrica, 61(4), 783-820.
        - Fully Modified OLS: Phillips, P.C.B. and Hansen, B.E. (1990). "Statistical Inference in Instrumental
        Variables Regression with $$I(1)$$ Processes." Review of Economic Studies, 57(1), 99-125.
        - Canonical Cointegrating Regression: Park, J.Y. (1992). "Canonical Cointegrating Regressions." Econometrica,
        60(1), 119-143.
        - Dynamic OLS: Schwert, G.W. (1989). "Tests for Unit Roots: A Monte Carlo Investigation." Journal of Business
        & Economic Statistics, 7(2), 147-159.

        Also known as:
        - Dynamic OLS: DOLS, dynamic ordinary least squares, Stock-Watson estimator, long-run hedge ratio,
        cointegrating vector
        - Fully Modified OLS: FMOLS, fully modified ordinary least squares, Phillips-Hansen estimator
        - Canonical Cointegrating Regression: CCR, Park's canonical cointegrating regression

        Referenced against:
        - arch, DynamicOLS (Dynamic OLS): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.DynamicOLS.html
        - arch, FullyModifiedOLS (Fully Modified OLS): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.FullyModifiedOLS.html
        - arch, CanonicalCointegratingReg (Canonical Cointegrating Regression): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.CanonicalCointegratingReg.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Adj Close".
            method (str, optional): The estimator. Options are: "dynamic_ols" (Dynamic OLS),
            "fully_modified_ols" (Fully Modified OLS), "canonical_cointegrating_regression"
            (Canonical Cointegrating Regression). Defaults to "dynamic_ols".
            leads_lags (int, optional): The number of leads and of lags of the differenced
            regressor in "dynamic_ols". Defaults to None, chosen by the BIC.
            bandwidth (int, optional): The truncation lag l of the long-run (co)variances.
            Defaults to the Schwert (1989) rule of thumb, capped at (n - 5) // 3 for short samples.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per ordered `(Dependent, Independent)` ticker pair, with the
            intercept and slope, their standard errors, the slope's t-statistic and p-value, the
            long-run variance and the bandwidth (and, for Dynamic OLS, the leads and lags).

        Notes:
        - `leads_lags` sets the leads and lags p of the Dynamic OLS; when it is not given, p is the
        value from 0 to $$floor(T^(1/3))$$ that minimises the BIC, every candidate fitted on the same
        sample. `bandwidth` sets the truncation lag l of the long-run (co)variances, by default the
        Schwert (1989) rule capped at $$floor((n - 5) / 3)$$.
        - The slope's p-value is two-sided from the standard normal distribution.
        - The estimators assume the pair is cointegrated; test that first with
        `get_engle_granger_cointegration` or `get_johansen_cointegration`.
        - The Dynamic OLS search uses as many leads as lags, where arch's DynamicOLS chooses
        them separately; with the same leads, lags and bandwidth the results are equal.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        regression = toolkit.econometrics.get_cointegrating_regression(method="fully_modified_ols")

        regression[["Intercept", "Slope", "Slope Standard Error", "Slope P-Value"]]
        ```

        Which returns:

        |     |     |   Intercept |   Slope |   Slope Standard Error |   Slope P-Value |
        |:----|:----|------------:|--------:|-----------------------:|----------------:|
        | KO  | PEP |      35.951 |  0.1389 |                 0.0687 |          0.0431 |
        | PEP | KO  |     117.559 |  0.4902 |                 0.2451 |          0.0455 |
        """
        check_option(
            "method",
            method,
            (
                "dynamic_ols",
                "fully_modified_ols",
                "canonical_cointegrating_regression",
            ),
        )

        period = period if period else "daily"
        prices = self._get_series_column(period, column)

        pairs = self._all_ordered_pairs(include_benchmark=include_benchmark)
        logger.info("Computing %d dependent/independent ticker pairs", len(pairs))

        if method == "dynamic_ols":
            rows = {
                (a, b): cointegration_model.get_dynamic_ols(
                    prices[a], prices[b], leads_lags=leads_lags, bandwidth=bandwidth
                )
                for a, b in pairs
            }
        else:
            rows = {
                (a, b): cointegration_model.get_fully_modified_ols(
                    prices[a], prices[b], method=method, bandwidth=bandwidth
                )
                for a, b in pairs
            }

        result = pd.DataFrame(rows).T.infer_objects()
        result.index = result.index.set_names(["Dependent", "Independent"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_ardl_bounds_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        regression: str = "c",
        lags: int | None = None,
        exogenous_lags: int | None = None,
        max_lag: int = 4,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the ARDL bounds test for every ordered pair of tickers: whether a long-run
        relation runs from the second ticker to the first, without first having to decide
        whether each series has a unit root.

        The ARDL bounds test of Pesaran, Shin and Smith (2001) asks whether a long-run relation runs from one series
        to another: the null hypothesis is that there is no such level relationship, the alternative that there is.
        The Engle-Granger and Johansen tests need both series to be integrated of order one. The bounds test works
        whether the regressor is stationary, integrated or a mix, so the order of integration of each series does not
        have to be decided first. This helps where unit root tests are inconclusive.

        The test fits an autoregressive distributed lag (ARDL) model in its error correction form, tests the lagged
        levels with an F-statistic and compares it with two bounds, one for a stationary and one for an integrated
        regressor.

        The formula for the ARDL bounds test is as follows:

        - Delta y_t = c_0 + c_1 * t + pi_y * y(t-1) + pi_x * x(t-1) + sum(i=1..p-1, phi_i * Delta y(t-i)) + sum(j=0..q-1, psi_j * Delta x(t-j)) + u_t
        - F = ((SSR_restricted - SSR) / 2) / (SSR / (n - k))
        - t = hat(pi_y) / SE(hat(pi_y))
        - theta = -hat(pi_x) / hat(pi_y)

        Where y is the dependent and x the independent series. The first line is the conditional error correction form of
        an $$ARDL(p, q)$$, fitted by OLS, with the trend $$c_1 * t$$ only when one is included. F is the Wald F-statistic
        of $$pi_y = 0$$ and $$pi_x = 0$$ over n observations and k coefficients, and t guards against a degenerate
        relation with $$pi_y = 0$$. $$theta$$ is the long-run coefficient and $$hat(pi_y)$$ the speed of adjustment.

        Above the upper bound a long-run relation exists either way, below the lower bound it does not, and in between
        the answer depends on the regressor's order of integration. The pair is cointegrated when F is above its upper
        bound and t below its upper bound, not cointegrated when F is below its lower bound or t above its lower
        bound, and inconclusive otherwise, at 5% with the asymptotic bounds of Pesaran, Shin and Smith (2001) for one
        regressor (case III with a constant, case V with a constant and trend).

        For more information about the method, see the following papers:

        - Pesaran, M.H., Shin, Y. and Smith, R.J. (2001). "Bounds Testing Approaches to the
        Analysis of Level Relationships." Journal of Applied Econometrics, 16(3), 289-326.
        - Pesaran, M.H. and Shin, Y. (1999). "An Autoregressive Distributed Lag Modelling
        Approach to Cointegration Analysis." In Strøm, S. (ed.), Econometrics and Economic
        Theory in the 20th Century, Cambridge University Press.

        Also known as: PSS bounds test, Pesaran-Shin-Smith bounds test.

        Referenced against:
        - statsmodels, UECMResults.bounds_test: https://www.statsmodels.org/stable/generated/statsmodels.tsa.ardl.UECMResults.bounds_test.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Adj Close".
            regression (str, optional): The deterministic terms. Options are: "c" (unrestricted
            constant, case III), "ct" (unrestricted constant and trend, case V). Defaults to "c".
            lags (int, optional): The order p of the dependent series. Defaults to None, chosen by
            the AIC.
            exogenous_lags (int, optional): The order q of the independent series. Defaults to
            None, chosen by the AIC.
            max_lag (int, optional): The largest order the AIC search tries. Defaults to 4.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per ordered `(Dependent, Independent)` ticker pair, with the
            F-statistic and t-statistic with their 5% lower and upper bounds, the bounds decision
            at 5% ("Cointegrated", "Not Cointegrated" or "Inconclusive"), the speed of
            adjustment, the long-run coefficient and the orders p and q.

        Notes:
        - The bounds are asymptotic; statsmodels' `bounds_test` gives simulated finite-sample
        p-values for the same F-statistic.
        - The orders start at 1, so the regression always holds the current change of x
        (statsmodels' order search also tries $$q = 0$$).
        - y and x are the dependent and the independent ticker's column level (Adj Close by default). p and q are lags
          and `exogenous_lags`, or by default the pair from 1 to `max_lag` (4 by default) that minimises the AIC on a
          shared sample.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        ardl = toolkit.econometrics.get_ardl_bounds_test(period="weekly")

        ardl[["F Statistic", "F Upper Bound 5%", "Bounds Decision (5%)", "Long-Run Coefficient"]]
        ```

        Which returns:

        |     |     |   F Statistic |   F Upper Bound 5% | Bounds Decision (5%)   |   Long-Run Coefficient |
        |:----|:----|--------------:|-------------------:|:-----------------------|-----------------------:|
        | KO  | PEP |        0.1158 |               5.73 | Not Cointegrated       |                 0.0174 |
        | PEP | KO  |        1.5994 |               5.73 | Not Cointegrated       |                -0.5913 |
        """
        period = period if period else "daily"
        prices = self._get_series_column(period, column)

        pairs = self._all_ordered_pairs(include_benchmark=include_benchmark)
        logger.info("Computing %d dependent/independent ticker pairs", len(pairs))

        rows = {
            (a, b): cointegration_model.get_ardl_bounds_test(
                prices[a],
                prices[b],
                regression=regression,
                lags=lags,
                exogenous_lags=exogenous_lags,
                max_lag=max_lag,
            )
            for a, b in pairs
        }

        result = pd.DataFrame(rows).T.infer_objects()
        result.index = result.index.set_names(["Dependent", "Independent"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_johansen_restriction_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rank: int | None = None,
        det_order: int = 0,
        lags: int = 1,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Johansen restriction tests per ticker: whether a ticker is part of the
        long-run relations of the group (exclusion) and whether it adjusts to them or leads
        (weak exogeneity).

        The Johansen restriction tests ask what role each price plays in the long-run relations of a cointegrated
        group. Once the Johansen test finds r long-run relations among the prices, the VECM ΔYₜ = α·β'·Yₜ₋₁ +
        Σ(i=1..k) Γᵢ·ΔYₜ₋ᵢ + μ + εₜ splits them into β, the relations themselves, and α, the speed at which each price
        corrects a deviation. The exclusion test has as its null hypothesis that a ticker's row of β is zero, so it
        does not belong in any relation and can be dropped. The weak exogeneity test has as its null hypothesis that a
        ticker's row of α is zero, so it does not correct: the others move towards it, it leads price discovery and in
        a pairs trade it is the leg that does not revert.

        The formula for the Johansen restriction tests is as follows:

        - S_{i,j} = sum(t=1..T, R_{i,t} * R_{j,t}') / T
        - Det(lambda_U * S_{1,1} - S_{1,0} * S_{0,0}^(-1) * S_{0,1}) = 0
        - Det(lambda_R * H' * S_{1,1} * H - H' * S_{1,0} * S_{0,0}^(-1) * S_{0,1} * H) = 0
        - LR = T * sum(j=1..r, ln((1 - lambda_{R,j}) / (1 - lambda_{U,j})))

        Where $$R_{0,t}$$ and $$R_{1,t}$$ are the residuals of $$Delta Y_t$$ and $$Y(t-1)$$ on $$Delta Y(t-1)$$, ...,
        $$Delta Y(t-k)$$ and the deterministic terms, Y the price levels, k the number of lags and Det the determinant.
        The unrestricted eigenvalues $$lambda_{U,1}$$ to $$lambda_{U,N}$$, from the largest to the smallest, solve the
        first problem; the restricted
        eigenvalues $$lambda_R$$ of the exclusion of ticker i solve the second ($$beta = H * phi$$, H the identity without
        column i). For the weak exogeneity of ticker i ($$alpha = A * psi$$, A the identity without column i), the
        restricted eigenvalues $$lambda_R$$ solve the same problem with $$S_{0,0}$$, $$S_{0,1}$$ and $$S_{1,1}$$ corrected
        for $$R_{0,t}$$ of ticker i, and $$S_{0,0}$$ and $$S_{0,1}$$ reduced to the other tickers.

        LR is chi-squared with r degrees of freedom under the restriction, so a low p-value rejects it: the ticker
        belongs in the relations, or it does adjust to them.

        For more information about the method, see the following papers:

        - Johansen, S. and Juselius, K. (1990). "Maximum Likelihood Estimation and Inference on
        Cointegration — With Applications to the Demand for Money." Oxford Bulletin of
        Economics and Statistics, 52(2), 169-210.
        - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in
        Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.

        Also known as: weak exogeneity test, long-run exclusion test.

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Adj Close".
            rank (int, optional): The cointegration rank r, between 1 and the number of tickers
            minus one. Defaults to None, the rank of the Johansen trace test at 5%.
            det_order (int, optional): Which deterministic term to include: -1 (none), 0 (an
            unrestricted constant) or 1 (an unrestricted constant and trend). Defaults to 0.
            lags (int, optional): The number of lagged first differences k. Defaults to 1.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers tested jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per ticker, with the rank, the exclusion and weak exogeneity LR
            statistics, their χ² p-values and whether each restriction is rejected at the 5%
            level. When the trace test finds no cointegration (rank 0) the result is empty and the
            reason is logged.

        Notes:
        - The statistics were checked against a direct numerical maximisation of the restricted
        VECM likelihood. With `det_order` 1 the trend enters the short-run regression
        (unrestricted), whereas `get_johansen_cointegration` detrends the levels first, so the
        default rank can come from a slightly different model.
        - Y holds the column levels (Adj Close by default), with $$k = 1$$ lag by default. r is the rank given, or by
          default the rank of the Johansen trace test at 5%.
        - Related measures: `get_johansen_cointegration`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        restrictions = toolkit.econometrics.get_johansen_restriction_test(rank=1)

        restrictions[["Exclusion Statistic", "Exclusion P-Value", "Weak Exogeneity Statistic", "Weak Exogeneity P-Value"]]
        ```

        Which returns:

        |     |   Exclusion Statistic |   Exclusion P-Value |   Weak Exogeneity Statistic |   Weak Exogeneity P-Value |
        |:----|----------------------:|--------------------:|----------------------------:|--------------------------:|
        | KO  |                1.0151 |              0.3137 |                      3.5952 |                    0.0579 |
        | PEP |                3.8688 |              0.0492 |                      6.4527 |                    0.0111 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        prices = self._get_series_column(period, column, tickers)

        result = cointegration_model.get_johansen_restriction_test(
            prices[tickers], rank=rank, det_order=det_order, lags=lags
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_granger_causality(
        self,
        period: str | None = None,
        column: str = "Return",
        max_lag: int = 5,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Granger causality test for every ordered pair of tickers: whether the past
        returns of the second help predict the first beyond its own past.

        Granger causality is a statement about predictive power, not true causation: one asset is said to
        Granger-cause another if past values of the first, combined with past values of the second itself, predict the
        second significantly better than past values of the second alone. The Granger causality test of Granger (1969)
        has as its null hypothesis that the past values of the first add nothing, the alternative that they help
        predict the second.

        The formula for the Granger causality test is as follows:

        - A_t = c + sum(i=1..p, a_i * A(t-i)) + e_t
        - A_t = c + sum(i=1..p, a_i * A(t-i)) + sum(i=1..p, b_i * B(t-i)) + u_t
        - F = ((RSS_r - RSS_u) / p) / (RSS_u / (T - 2 * p - 1))

        Where the restricted regression comes first and the unrestricted second, A is the dependent and B the independent
        series, p the number of lags, $$RSS_r$$ and $$RSS_u$$ the residual sums of squares of the two regressions and T
        the number of observations after the lags. F is F-distributed with p and T - 2p - 1 degrees of freedom.

        A low p-value means the past of B helps predict A. On daily data a significant result can reflect trading
        hours rather than information: of two markets that close at different times, the one that closes later already
        contains news the other only prices the next day, so it appears to predict it. The result also depends on the
        number of lags, so checking a few lag lengths shows how robust it is, and across many pairs some significant
        results arise by chance alone.

        For more information about the method, see the following paper:

        - Granger, C.W.J. (1969). "Investigating Causal Relations by Econometric Models
        and Cross-Spectral Methods." Econometrica, 37(3), 424-438.

        Also known as: Granger non-causality test.

        Referenced against:
        - statsmodels, grangercausalitytests: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.grangercausalitytests.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Return", since
            Granger causality assumes a stationary series (unlike the ADF/Engle-Granger tests, which
            operate on price levels on purpose).
            max_lag (int, optional): The number of lags of both assets to include in the regressions.
            Defaults to 5.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per ordered `(Dependent, Independent)` ticker pair, with the
            F-statistic, its p-value, and whether the independent ticker is found to
            Granger-cause the dependent ticker at the 5% level -- Granger causality is inherently
            directional, so both orderings of every pair are included.

        Notes:
        - A and B are the dependent and the independent ticker's column (Return by default), and p is `max_lag` (5 by
          default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CLUSD", "XLE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_granger_causality()
        ```

        Which returns:

        |       |       |   F-Statistic |   P-Value | Granger-Causes (5%)   |
        |:------|:------|--------------:|----------:|:----------------------|
        | CLUSD | XLE   |        4.2749 |    0.0007 | True                  |
        | XLE   | CLUSD |        1.5533 |    0.1705 | False                 |
        """
        period = period if period else "daily"
        returns = self._get_series_column(period, column)

        pairs = self._all_ordered_pairs(include_benchmark=include_benchmark)
        logger.info("Computing %d dependent/independent ticker pairs", len(pairs))

        rows = {
            (ticker_a, ticker_b): causality_model.get_granger_causality(
                *self._get_shared_pair(returns, ticker_a, ticker_b, column),
                max_lag=max_lag,
            )
            for ticker_a, ticker_b in pairs
        }

        # Transposing rows that mix numbers and a boolean leaves object columns, which
        # pandas does not round, so the numeric columns are restored first.
        result = pd.DataFrame(rows).T.infer_objects()
        result.index = result.index.set_names(["Dependent", "Independent"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_fractional_difference(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        d: float = 0.4,
        method: Literal["fixed_width", "expanding"] = "fixed_width",
        threshold: float | None = None,
        log_prices: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the fractional difference of the log prices per asset: a stationary series that
        keeps most of the memory of the prices, $$(1 - L)^d$$ with a d between 0 and 1.

        The fractional difference of a series is a difference of a non-integer order d between 0 and 1: $$(1 - L)^d$$ with
        L the lag operator. A price series has a unit root, so models that need a stationary input usually take
        returns, the first difference ($$d = 1$$), which throws away the memory of the series: the return of today says
        nothing about where the price stands. López de Prado (2018) shows that a fractional d well below 1 already
        gives a stationary series that keeps most of that memory, with a correlation with the
        prices well above that of the returns.

        The formula for the fractional difference is as follows:

        - omega_k = -omega_{k-1} * (d - k + 1) / k
        - FFD_t = sum(k=0..L, omega_k * X(t-k))
        - Expanding_t = sum(k=0..t, omega_k * X(t-k))
        - Weight Loss_t = sum(j=t+1..n-1, abs(omega_j)) / sum(j=0..n-1, abs(omega_j))

        Where $$X_t$$ is the log price and $$omega_k$$ are the binomial weights of $$(1 - L)^d$$ (Hosking, 1981), starting at $$omega_0 = 1$$. The
        fixed-width
        window (FFD) sums up to L, the last lag whose weight is at least the threshold in absolute value, so every
        date has the same weights. The expanding window sums over the whole history up to t and is kept from the first
        date at which the Weight Loss, the share of the weight that falls before the start of the series over its n
        observations, is at most the threshold.

        $$d = 0$$ returns the log prices and $$d = 1$$ the log returns; in between, the smaller d, the more memory the
        series keeps.

        A fractional difference close to $$d = 0$$ stays close to the log prices and keeps most of their memory, while
        one close to $$d = 1$$ is the return: stationary, but no longer a sign of where the price stands. The threshold
        of the fixed-width window trades memory against length, as a lower threshold keeps more lags, so each value uses
        more of the history and the first values need a longer history. Check that the chosen $$d$$ gives a stationary
        series before modelling, as the memory it keeps is a choice, not a guarantee.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, chapter 5
        (Snippets 5.1 to 5.3).
        - Hosking, J.R.M. (1981). "Fractional Differencing." Biometrika, 68(1), 165-176.

        Also known as: fractional differentiation, FFD, fixed-width window fracdiff.

        Referenced against:
        - RiskLabAI, fractional_difference_std: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/differentiation/differentiation.py#L85
        - RiskLabAI, fractional_difference_fixed: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/differentiation/differentiation.py#L142

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to differentiate. Defaults to "Adj Close".
            d (float, optional): The order of differentiation, at least 0. Defaults to 0.4.
            method (Literal["fixed_width", "expanding"], optional): The window. Options are:
                "fixed_width" (fixed-width window, FFD), "expanding" (expanding window). Defaults to
                "fixed_width".
            threshold (float | None, optional): The smallest absolute weight kept by the fixed-width
                window, or the largest share of weight left out by the expanding window. Defaults to
                None, which is 1e-5 for "fixed_width" and 0.01 for "expanding".
            log_prices (bool, optional): Whether to take the natural logarithm of the series first.
                Pass False for a series that can be zero or negative, such as a rate. Defaults to True.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The fractionally differentiated series per asset and date, NaN for the
            dates before the first full window.

        Notes:
        - Each asset is differentiated over the dates it has a value. With a threshold of 1e-5 the
          fixed-width window spans about 3,400 observations for $$d = 0.2$$, 1,460 for $$d = 0.4$$ and 230
          for $$d = 0.8$$, so a small d needs a long history: on a shorter one the result is NaN throughout. A
          larger threshold shortens the window (1e-4: about 500, 280 and 64; 0.01: about 10).
        - The weights, the skipped values and the series agree with RiskLabAI to 1e-14.
        - Xₜ is the log of the column (Adj Close by default). The threshold is 1e-5 for the fixed-width window and
          0.01 for the expanding window by default.
        - Related measures: `get_minimum_fractional_difference`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_fractional_difference(d=0.4).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |
        |:-----------|-------:|-------:|
        | 2025-12-24 | 0.237  | 0.2441 |
        | 2025-12-26 | 0.2332 | 0.2418 |
        | 2025-12-29 | 0.2345 | 0.2401 |
        | 2025-12-30 | 0.2313 | 0.241  |
        | 2025-12-31 | 0.2274 | 0.2327 |
        """
        period = period if period else "daily"
        levels = self._get_levels(period, column, log_prices, include_benchmark)

        result = pd.DataFrame(
            {
                ticker: fractional_model.get_fractional_difference(
                    levels[ticker], d=d, method=method, threshold=threshold
                )
                for ticker in levels.columns
            },
            index=levels.index,
        )

        # The fixed-width window of a small d spans thousands of observations; a series shorter
        # than the window has no values at all, which would otherwise pass without a reason.
        if method == "fixed_width":
            observations = levels.count()
            width = len(
                fractional_model.get_fractional_weights(
                    d,
                    size=int(observations.max()) + 1,
                    threshold=(
                        fractional_model.FIXED_WIDTH_THRESHOLD
                        if threshold is None
                        else threshold
                    ),
                )
            )
            short = list(observations.index[observations < width])
            if short:
                logger.warning(
                    "The fixed-width window of d = %s needs at least %s observations, more than %s %s, "
                    "so the result is NaN there. Please pass a larger threshold (such as 1e-4) "
                    "or a longer date range.",
                    d,
                    width,
                    ", ".join(map(str, short)),
                    "has" if len(short) == 1 else "have",
                )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_minimum_fractional_difference(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        confidence: float = 0.95,
        step: float = 0.1,
        threshold: float = 0.01,
        max_lag: int | None = 1,
        log_prices: bool = True,
        grid: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the minimum order of fractional differentiation d that makes the log prices
        stationary, per asset: the smallest d at which the fixed-width fractional difference
        passes the Augmented Dickey-Fuller test, the stationary series that keeps the most memory
        of the prices (López de Prado, 2018, section 5.6).

        The minimum order of fractional differentiation is the smallest d at which the fractionally differenced log
        prices are stationary. It gives the stationary series that keeps the most memory of the prices (López de
        Prado, 2018, section 5.6): every d is tried in steps from 0 to 1, the fixed-width fractional difference is
        tested with the Augmented Dickey-Fuller test, and the smallest d that passes is kept, together with the
        correlation of its series with the log prices, the memory kept.

        The formula for the minimum fractional difference is as follows:

        - X_d = FFD(X, d)
        - Correlation = corr(X_d, X)

        Where X is the log price and FFD the fixed-width fractional difference of order d. The ADF test on $$X_d$$ uses a
        constant and lags chosen by the AIC, as in López de Prado's Snippet 5.4. The minimum d is the smallest d whose
        ADF p-value is below one minus the confidence level, refined in steps of a tenth of the step between the last
        d that fails and the first that passes. The Correlation is taken over the dates of $$X_d$$.

        A small minimum d means the prices are close to stationary and keep most of their memory once differenced; a d
        close to 1 means little memory survives, as with returns.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 5.6
        (Snippet 5.4).
        - Dickey, D.A. and Fuller, W.A. (1979). "Distribution of the Estimators for Autoregressive
        Time Series with a Unit Root." Journal of the American Statistical Association, 74(366a),
        427-431.

        Also known as: minimum FFD, optimal fractional differentiation.

        Referenced against:
        - RiskLabAI, find_optimal_ffd_simple: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/differentiation/differentiation.py#L273

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            confidence (float, optional): The confidence of the ADF test: the p-value has to be below
                1 - confidence. Defaults to 0.95.
            step (float, optional): The step of the grid of d from 0 to 1. Defaults to 0.1.
            threshold (float, optional): The smallest absolute weight of the fixed-width window. At
                1e-5 the window of d = 0.1 spans about 4,000 observations and at 1e-4 about 500, so
                on a few years of data a small d leaves too few values to test. Defaults to 0.01.
            max_lag (int | None, optional): The largest lag of the ADF lag search. Defaults to 1, as
                López de Prado (2018) uses. None searches up to min(ceil(12·(n / 100)^(1/4)),
                (n - 5) // 3) lags by AIC, which on daily data picks many lags, weakens the test and
                pushes the minimum d towards 1.
            log_prices (bool, optional): Whether to take the natural logarithm of the series first.
                Pass False for a series that can be zero or negative, such as a rate. Defaults to True.
            grid (bool, optional): Whether to return the ADF test, the correlation and the window
                width for every d tried instead of the minimum d per asset. Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset, the Minimum d and, at that d, the ADF Statistic, P-Value, 5%
            Critical Value, Correlation with the log prices, Window Width and Observations (NaN
            when no d up to 1 passes); with grid=True the ADF Statistic, P-Value, Lags Used,
            Observations, Critical Value 5%, Correlation, Window Width and Stationary per d.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`) for the ADF test.
        - RiskLabAI and López de Prado's Snippet 5.4 run the ADF test with a single lag and a weight
          threshold of 0.01, the defaults here.
        - A d whose window is longer than the history leaves fewer than 10 values to test and
          shows NaN; pass a larger threshold or a longer history.
        - X is the log of the column (Adj Close by default). d runs over 0, 0.1, ..., 1 by default (step), the
          fixed-width window uses the weight threshold (0.01 by default) of `get_fractional_difference`, and the ADF
          test of `get_unit_root_test` uses lags up to `max_lag` (1 by default) and a confidence level of 0.95 by default.
        - Related measures: `get_fractional_difference`, `get_unit_root_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_minimum_fractional_difference()
        ```

        Which returns:

        |                   |      AAPL |      MSFT |
        |:------------------|----------:|----------:|
        | Minimum d         |    0.53   |    0.56   |
        | ADF Statistic     |   -2.9108 |   -2.9734 |
        | P-Value           |    0.0441 |    0.0375 |
        | Critical Value 5% |   -2.8627 |   -2.8627 |
        | Correlation       |    0.9917 |    0.9919 |
        | Window Width      |   10      |    9      |
        | Observations      | 2503      | 2504      |
        """
        period = period if period else "daily"
        levels = self._get_levels(period, column, log_prices, include_benchmark)

        fits = {
            ticker: fractional_model.get_minimum_fractional_difference(
                levels[ticker],
                confidence=confidence,
                step=step,
                threshold=threshold,
                max_lag=max_lag,
            )
            for ticker in levels.columns
        }

        if grid:
            result = pd.concat(
                {ticker: table for ticker, (table, _) in fits.items()}, axis=1
            )
            result = result.swaplevel(0, 1, axis=1).sort_index(axis=1)
        else:
            summary = {}
            for ticker, (table, minimum_d) in fits.items():
                row = (
                    table.loc[minimum_d]
                    if not np.isnan(minimum_d)
                    else table.iloc[0] * np.nan
                )
                summary[ticker] = pd.Series(
                    {
                        "Minimum d": minimum_d,
                        "ADF Statistic": row["ADF Statistic"],
                        "P-Value": row["P-Value"],
                        "Critical Value 5%": row["Critical Value 5%"],
                        "Correlation": row["Correlation"],
                        "Window Width": row["Window Width"],
                        "Observations": row["Observations"],
                    },
                    dtype=float,
                )
            result = pd.DataFrame(summary)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_bubble_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        method: Literal["gsadf", "sadf"] = "gsadf",
        lag_order: int = 0,
        minimum_window: int | None = None,
        simulations: int = 2000,
        seed: int = 0,
        log_prices: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the GSADF test of Phillips, Shi and Yu (2015) or the SADF test of Phillips, Wu
        and Yu (2011) for explosive behaviour, a bubble, in the log prices, per asset.

        A GSADF test asks whether a price grew explosively, faster than a random walk, at some point in the sample, as
        in a bubble, and the SADF test asks the same from a fixed starting point: the null hypothesis is a random walk,
        the alternative explosive behaviour somewhere in the sample. The ADF test looks for mean reversion (a left
        tail); these tests look at the right tail: a price that grows faster than a random walk, as in a bubble, gives a
        large positive ADF statistic over the window of the bubble.

        The SADF test of Phillips, Wu and Yu (2011) runs the ADF regression on every window from the first observation
        that is at least the minimum window long and takes the largest statistic. The GSADF test of Phillips, Shi and
        Yu (2015) also moves the start of the window, so it finds a bubble that came after an earlier one collapsed.

        The formula for the bubble test is as follows:

        - Delta y_t = alpha + beta * y(t-1) + sum(i=1..k, gamma_i * Delta y(t-i)) + epsilon_t
        - ADF(r_1, r_2) = hat(beta) / SE(hat(beta))
        - SADF = max(ADF(0, r_2))
        - GSADF = max(BSADF(r_2))
        - BSADF(r_2) = max(ADF(r_1, r_2))

        Where $$y_t$$ is the log price over T observations, the regression runs on the observations $$r_1$$ to $$r_2$$
        with k lagged
        differences, and $$w = floor((0.01 + 1.8 / sqrt(T)) * T)$$ is the minimum window of PSY (2015). SADF takes the
        maximum over $$r_2 >= w - 1$$, GSADF over $$r_2$$ and BSADF over $$r_1 <= r_2 - w + 1$$. The critical values and
        the p-value come from random walks $$y_t = y(t-1) + 1 / T + epsilon_t$$, with standard normal $$epsilon_t$$ and
        the same T, w and k: the 90%, 95% and 99% quantiles of the simulated statistic and the share of simulated
        statistics at least as large.

        A statistic above its critical value rejects the random walk in favour of explosive behaviour somewhere in the
        sample; which dates are explosive follows from the date-stamping of the bubble episodes.

        For more information, see the following papers:

        - Phillips, P.C.B., Shi, S. and Yu, J. (2015). "Testing for Multiple Bubbles: Historical
        Episodes of Exuberance and Collapse in the S&P 500." International Economic Review, 56(4),
        1043-1078.
        - Phillips, P.C.B., Wu, Y. and Yu, J. (2011). "Explosive Behavior in the 1990s Nasdaq: When
        Did Exuberance Escalate Asset Values?" International Economic Review, 52(1), 201-226.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section
        17.4.2 (Snippets 17.1 to 17.4).

        Also known as: GSADF test, SADF test, PSY test, PWY test, right-tailed unit root test.

        Referenced against:
        - RiskLabAI, get_gsadf_statistic: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/structural_breaks/structural_breaks.py#L486
        - RiskLabAI, simulate_psy_critical_values: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/structural_breaks/structural_breaks.py#L607
        - statsmodels, adfuller: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (Literal["gsadf", "sadf"], optional): The test. Options are: "gsadf" (generalized
                sup ADF test, GSADF), "sadf" (forward sup ADF test, SADF). Defaults to "gsadf".
            lag_order (int, optional): The number of lagged differences k in every ADF regression.
                Defaults to 0, as PSY (2015) use.
            minimum_window (int | None, optional): The smallest window in observations. Defaults to
                None, floor((0.01 + 1.8 / √T)·T).
            simulations (int, optional): The number of simulated random walks for the critical
                values. Defaults to 2,000, as in PSY (2015): the critical values serve every series of
                the same length, so with 500 random walks the size of the test at 5% ranges from about
                3.5% to 7% depending on the seed.
            seed (int, optional): The seed of the simulation. Defaults to 0.
            log_prices (bool, optional): Whether to take the natural logarithm of the series first.
                Pass False for a series that can be zero or negative, such as a rate. Defaults to True.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The GSADF (or SADF) statistic, its simulated p-value, the 10%, 5% and 1%
            critical values (the 90%, 95% and 99% quantiles), the observations, minimum window,
            lag order and replications (the number of simulations), and whether the series is explosive at the 5% level, per
            asset.

        Notes:
        - The test fits about (T - w)² / 2 regressions per series and as many per simulated path,
          each from window sums of prefix sums: about 0.14 seconds per path for ten years of daily
          data and 0.04 for five, so 2,000 simulations take about 5 minutes and 80 seconds, and
          with two lagged differences about 60% longer. Ten years of weekly data take about 16 seconds;
          monthly data, as in PSY (2015), a few. The critical values depend
          only on T, w, the lag order, the simulations and the seed, so assets with the same
          number of observations share one simulation, which is kept for the session.
        - Each asset is tested over the dates it has a value.
        - Every window statistic agrees with statsmodels' adfuller to 1e-10, and the simulated
          critical values with those of PSY (2015, Table 1).
        - yₜ is the log of the column (Adj Close by default), k is `lag_order` (0 by default) and the critical values
          come from 2,000 simulated random walks by default.
        - Related measures: `get_bubble_episodes`, `get_chow_dickey_fuller_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_bubble_test(period="weekly")
        ```

        Which returns:

        |                    |      NVDA |        KO |
        |:-------------------|----------:|----------:|
        | GSADF Statistic    |    1.5086 |    1.056  |
        | P-Value            |    0.3165 |    0.6405 |
        | Critical Value 10% |    1.9834 |    1.9834 |
        | Critical Value 5%  |    2.2071 |    2.2071 |
        | Critical Value 1%  |    2.8067 |    2.8067 |
        | Observations       |  522      |  522      |
        | Minimum Window     |   46      |   46      |
        | Lags               |    0      |    0      |
        | Replications       | 2000      | 2000      |
        | Explosive (5%)     |    0      |    0      |
        """
        period = period if period else "daily"
        levels = self._get_levels(period, column, log_prices, include_benchmark)

        result = pd.DataFrame(
            {
                ticker: bubble_model.get_bubble_test(
                    levels[ticker],
                    method=method,
                    lags=lag_order,
                    minimum_window=minimum_window,
                    simulations=simulations,
                    seed=seed,
                )
                for ticker in levels.columns
            }
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_bubble_episodes(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        method: Literal["gsadf", "sadf"] = "gsadf",
        lag_order: int = 0,
        minimum_window: int | None = None,
        confidence: float = 0.95,
        minimum_duration: int | None = None,
        simulations: int = 2000,
        seed: int = 0,
        log_prices: bool = True,
        time_series: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Date-stamp the explosive episodes (bubbles) of the log prices, per asset, with the
        backward SADF (BSADF) sequence of Phillips, Shi and Yu (2015) or the forward ADF sequence
        of Phillips, Wu and Yu (2011).

        Bubble episodes are the stretches of dates on which a price behaved explosively. The backward SADF (BSADF)
        sequence of Phillips, Shi and Yu (2015) date-stamps them: for every date, the BSADF statistic is the largest
        ADF statistic of the windows that end on that date, so it only uses data up to the date. It rises once the
        prices start to grow explosively and falls back when the bubble collapses. A bubble starts on the first date
        its statistic crosses above the critical value of that date and ends on the last date before it falls back.
        PSY (2015) show that the backward windows date-stamp a bubble that follows an earlier one, which the forward
        ADF sequence of Phillips, Wu and Yu (2011) misses.

        The formula for the bubble episodes is as follows:

        - BSADF(r_2) = max(ADF(r_1, r_2))
        - Bubble(r_2) = 1 if BSADF(r_2) > CV(r_2)
        - Minimum Duration = max(1, Round(ln(T)))

        Where $$y_t$$ is the log price over T observations, $$ADF(r_1, r_2)$$ is the ADF statistic of the regression on
        the observations $$r_1$$ to $$r_2$$ and w the minimum window, as in the bubble test. The maximum runs over
        $$r_1 <= r_2 - w + 1$$ (the backward sequence); the forward sequence takes $$ADF(0, r_2)$$ instead. $$CV(r_2)$$
        is the quantile at the confidence level of the same statistic at $$r_2$$ over simulated random walks
        $$y_t = y(t-1) + 1 / T + epsilon_t$$.

        An episode is a run of bubble dates of at least the minimum duration, by default the rounded $$ln(T)$$ (delta *
        log(T) with $$delta = 1$$ in PSY, 2015).

        Read the episodes as dates, not as a single flag. An episode is only listed once its run of dates reaches the
        minimum duration, and its start is known in real time, as the statistic only uses data up to each date, while
        its end is only known once the statistic has fallen back. A bubble still running at the end of the sample ends
        on the last date, which says nothing about a collapse, and the critical values come from simulated random walks,
        so a different number of simulations or confidence level can move the episodes at the margin.

        For more information, see the following papers:

        - Phillips, P.C.B., Shi, S. and Yu, J. (2015). "Testing for Multiple Bubbles: Historical
        Episodes of Exuberance and Collapse in the S&P 500." International Economic Review, 56(4),
        1043-1078.
        - Phillips, P.C.B., Wu, Y. and Yu, J. (2011). "Explosive Behavior in the 1990s Nasdaq: When
        Did Exuberance Escalate Asset Values?" International Economic Review, 52(1), 201-226.

        Also known as: BSADF, backward sup ADF, PSY date-stamping.

        Referenced against:
        - RiskLabAI, get_bsadf_sequence: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/structural_breaks/structural_breaks.py#L434
        - RiskLabAI, get_bubble_episodes: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/structural_breaks/structural_breaks.py#L544

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (Literal["gsadf", "sadf"], optional): The sequence. Options are: "gsadf" (backward
                sequence, BSADF of PSY), "sadf" (forward ADF sequence of PWY). Defaults to "gsadf".
            lag_order (int, optional): The number of lagged differences k in every ADF regression.
                Defaults to 0.
            minimum_window (int | None, optional): The smallest window in observations. Defaults to
                None, floor((0.01 + 1.8 / √T)·T).
            confidence (float, optional): The confidence of the critical value per date. Defaults to
                0.95.
            minimum_duration (int | None, optional): The fewest observations an episode lasts.
                Defaults to None, round(log(T)).
            simulations (int, optional): The number of simulated random walks for the critical
                values. Defaults to 2,000, as in PSY (2015).
            seed (int, optional): The seed of the simulation. Defaults to 0.
            log_prices (bool, optional): Whether to take the natural logarithm of the series first.
                Pass False for a series that can be zero or negative, such as a rate. Defaults to True.
            time_series (bool, optional): Whether to return the statistic, its critical value and
                whether it is above it per date instead of the episodes. Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and episode, the Start and End date, the Duration in
            observations, and the Peak Date and Peak Statistic (the largest statistic of the
            episode); with time_series=True the BSADF (or ADF) statistic, Critical Value and Bubble
            per date and asset.

        Notes:
        - The computation and its time are those of `get_bubble_test`, which shares the
          simulation when called with the same settings.
        - The critical value of a date is simulated for the observations up to it, so a date's
          verdict only uses data up to that date.
        - The critical value of a single date is lower than that of the GSADF test, which is the
          largest statistic over all dates, so episodes can be dated while `get_bubble_test` does
          not reject the random walk for the whole sample (as for NVDA below). PSY (2015) read
          the dating as a monitoring device and the GSADF test as the verdict on the sample.
        - An asset without an episode in the range, such as KO below, has no rows; a warning names
          it, so the empty answer is not read as missing data.
        - yₜ is the log of the column (Adj Close by default), the confidence level 95% and the simulations 2,000 by
          default.
        - Related measures: `get_bubble_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_bubble_episodes(period="weekly")
        ```

        Which returns:

        |      |   | Start                 | End                   |   Duration | Peak Date             |   Peak Statistic |
        |:-----|:--|:----------------------|:----------------------|-----------:|:----------------------|-----------------:|
        | NVDA | 1 | 2020-08-03/2020-08-09 | 2020-09-07/2020-09-13 |          6 | 2020-08-24/2020-08-30 |           1.0849 |
        | NVDA | 2 | 2021-10-25/2021-10-31 | 2021-12-27/2022-01-02 |         10 | 2021-11-15/2021-11-21 |           1.409  |
        | NVDA | 3 | 2023-05-22/2023-05-28 | 2023-07-31/2023-08-06 |         11 | 2023-06-12/2023-06-18 |           1.0915 |
        | NVDA | 4 | 2024-01-29/2024-02-04 | 2025-01-20/2025-01-26 |         52 | 2024-06-10/2024-06-16 |           1.5086 |
        """
        period = period if period else "daily"
        levels = self._get_levels(period, column, log_prices, include_benchmark)

        fits = {
            ticker: bubble_model.get_bubble_episodes(
                levels[ticker],
                method=method,
                lags=lag_order,
                minimum_window=minimum_window,
                confidence=confidence,
                minimum_duration=minimum_duration,
                simulations=simulations,
                seed=seed,
            )
            for ticker in levels.columns
        }

        if time_series:
            result = pd.concat(
                {ticker: sequence for ticker, (_, sequence) in fits.items()}, axis=1
            ).reindex(levels.index)
            result = result.swaplevel(0, 1, axis=1).sort_index(axis=1)
        else:
            # No episode is an answer of the test, not missing data: the asset keeps no rows
            # and the warning says why, so it is not taken for a symbol without prices.
            for ticker, (episodes, sequence) in fits.items():
                if episodes.empty:
                    logger.warning(
                        "No bubble episode is found for %s from %s to %s: its %s statistic is not above "
                        "the critical value (%s confidence) for %s observations in a row.",
                        ticker,
                        sequence.index[0],
                        sequence.index[-1],
                        sequence.columns[0],
                        f"{confidence:.0%}",
                        (
                            max(1, round(np.log(len(sequence))))
                            if minimum_duration is None
                            else minimum_duration
                        ),
                    )
            result = pd.concat(
                {ticker: episodes for ticker, (episodes, _) in fits.items()}
            )
            result.index = result.index.set_names(["Ticker", "Episode"])
            # Episodes are numbered from 1 per asset.
            result.index = result.index.set_levels(
                result.index.levels[1] + 1, level="Episode"
            )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_chow_dickey_fuller_test(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        trim: float = 0.15,
        simulations: int = 1000,
        seed: int = 0,
        log_prices: bool = True,
        time_series: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Chow-type Dickey-Fuller test for a switch from a random walk to explosive
        behaviour at an unknown date, per asset (López de Prado, 2018, section 17.3.3; Homm and
        Breitung, 2012).

        The Chow-type Dickey-Fuller test asks whether a price switched from a random walk to explosive behaviour at a
        date that is not known in advance (Homm and Breitung, 2012; López de Prado, 2018, section 17.3.3): the null
        hypothesis is a random walk throughout, the alternative a bubble from some date on. Unlike the Chow test,
        which tests a known break in the coefficients of a regression, the break date is unknown and the alternative
        is a bubble.

        The regression lets the log prices follow a random walk up to a break date and an explosive process after it,
        and the statistic is the t-statistic of the explosive coefficient. Every date in the middle of the sample is
        tried as the break.

        The formula for the Chow-type Dickey-Fuller test is as follows:

        - Delta y_t = delta * y(t-1) * D_t(tau) + epsilon_t
        - D_t(tau) = 1 if t > tau
        - D_t(tau) = 0 if t <= tau
        - DFC(tau) = hat(delta) / SE(hat(delta))
        - SDFC = max(DFC(tau))

        Where $$y_t$$ is the log price minus its first value, so the test does not depend on the level of the prices,
        $$tau$$ is the break date and SE comes from the residuals of all $$T - 1$$ changes. SDFC is the supremum over the
        break dates (Andrews, 1993), over $$tau$$ from $$floor(s * T)$$ to $$T - 1 - floor(s * T)$$, with s the share of
        the sample trimmed at each end.

        A value of SDFC above its simulated critical value rejects a random walk throughout in favour of an explosive
        regime from the break date that maximizes the statistic. That date is the most likely start of the explosion,
        but the statistic is searched over many dates, so the critical values matter more than the raw number. The test
        assumes one switch that lasts to the end of the sample, so it describes a single break rather than a sequence of
        bubbles.

        For more information, see the following sources:

        - Homm, U. and Breitung, J. (2012). "Testing for Speculative Bubbles in Stock Markets: A
        Comparison of Alternative Methods." Journal of Financial Econometrics, 10(1), 198-231.
        - Andrews, D.W.K. (1993). "Tests for Parameter Instability and Structural Change With
        Unknown Change Point." Econometrica, 61(4), 821-856.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 17.4.1.

        Also known as: DFC, SDFC, Chow-type Dickey-Fuller test, sup DFC, Homm-Breitung test.

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            trim (float, optional): The share of observations at either end that is not tried as the
                break date. Defaults to 0.15.
            simulations (int, optional): The number of simulated random walks for the critical
                values. Defaults to 1000.
            seed (int, optional): The seed of the simulation. Defaults to 0.
            log_prices (bool, optional): Whether to take the natural logarithm of the series first.
                Pass False for a series that can be zero or negative, such as a rate. Defaults to True.
            time_series (bool, optional): Whether to return DFC(τ) per break date instead of the test.
                Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The SDFC statistic, the break date, the simulated p-value, the 10%, 5% and 1%
            critical values (the 90%, 95% and 99% quantiles), the observations and replications (the number of simulations), and
            whether the series turns explosive at the 5% level, per asset; with time_series=True
            DFC(τ) per date and asset.

        Notes:
        - The test is right-tailed: a large positive statistic points to explosive behaviour after
          the break date. A falling or mean-reverting series gives negative statistics.
        - yₜ is the log of the column (Adj Close by default) minus its first value. The book writes the regression on
          the log prices as they are; here their first value is subtracted, so the statistic does not change with the
          price level.
        - The critical values and the p-value come from Gaussian random walks of the same length started at zero,
          1,000 by default, and s is trim (0.15 by default).
        - Related measures: `get_chow_test`, `get_bubble_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_chow_dickey_fuller_test()
        ```

        Which returns:

        |                    | NVDA       | KO         |
        |:-------------------|:-----------|:-----------|
        | SDFC Statistic     | 2.7139     | 1.0338     |
        | Break Date         | 2019-06-03 | 2023-10-05 |
        | P-Value            | 0.004      | 0.21       |
        | Critical Value 10% | 1.4845     | 1.4845     |
        | Critical Value 5%  | 1.8067     | 1.8067     |
        | Critical Value 1%  | 2.4087     | 2.4087     |
        | Observations       | 2514       | 2514       |
        | Replications       | 1000       | 1000       |
        | Explosive (5%)     | True       | False      |
        """
        period = period if period else "daily"
        levels = self._get_levels(period, column, log_prices, include_benchmark)

        if time_series:
            result = pd.DataFrame(
                {
                    ticker: bubble_model.get_chow_dickey_fuller_statistics(
                        levels[ticker], trim=trim
                    )
                    for ticker in levels.columns
                },
                index=levels.index,
            )
        else:
            result = pd.DataFrame(
                {
                    ticker: bubble_model.get_chow_dickey_fuller_test(
                        levels[ticker],
                        trim=trim,
                        simulations=simulations,
                        seed=seed,
                    )
                    for ticker in levels.columns
                }
            )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_long_memory_test(
        self,
        method: Literal["gph", "local_whittle", "modified_rescaled_range"] = "gph",
        period: str | None = None,
        column: str = "Return",
        power: float = 0.5,
        lags: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Test every series for long memory: whether its shocks fade so slowly that it is
        fractionally integrated, with a memory parameter d above 0 (persistent) or below 0
        (anti-persistent), rather than having short memory as an ARMA process.

        A long memory test asks whether a series has long memory: shocks that fade so slowly that its autocorrelations
        decay hyperbolically, like k^(2d - 1) at lag k, instead of exponentially as for an ARMA process. Such a series is
        fractionally integrated with a memory parameter d: differencing it d times, a fraction, leaves short memory.
        $$d = 0$$ is short memory, 0 < d < 0.5 long memory that is still stationary (persistent), -0.5 < d < 0
        anti-persistence, d from 0.5 up to 1 a non-stationary but mean-reverting series and $$d = 1$$ a unit root. The
        test asks whether d differs from 0: the null hypothesis is short memory, the alternative long memory or
        anti-persistence. Lo (1991) finds little evidence of long memory in US stock returns, while Ding, Granger and
        Engle (1993) find it in the absolute returns of the S&P 500. The Hurst exponent of the series is $$d + 0.5$$, and
        the fractional difference removes the memory once d is known.

        The Geweke-Porter-Hudak Estimator (GPH) of Geweke and Porter-Hudak (1983) estimates d from the periodogram near
        frequency zero. The spectral density of a fractionally integrated series rises like a power of the frequency
        towards zero, with d in the exponent, so the slope of the log periodogram on a function of the lowest
        frequencies estimates d. It needs no model for the short-run dynamics, as long as only frequencies close to zero
        are used.

        The formula for the Geweke-Porter-Hudak Estimator starts from the periodogram I of the series at the m lowest
        Fourier frequencies $$lambda_j$$, $$j = 1$$, ..., m:

        - lambda_j = 2 * pi * j / n
        - m = floor(n^a)
        - I(lambda_j) = abs(sum(t=1..n, (x_t - bar(x)) * exp(-i * lambda_j * t)))^2 / (2 * pi * n)

        It estimates d as the least squares slope of the log periodogram on the log of the squared frequency term:

        - ln(I(lambda_j)) = c + d * (-ln(4 * sin(lambda_j / 2)^2)) + u_j

        The statistic divides d by its standard error, which depends only on the number of frequencies (Robinson, 1995a):

        - Standard Error = pi / sqrt(24 * m)
        - Statistic = d / Standard Error

        Where $$x_t$$ is the series, $$bar(x)$$ its mean, n the number of observations, a the bandwidth power (0.5 by
        default), i the imaginary unit, c the constant and $$u_j$$ the error. Without long memory the Statistic is
        standard normal: the short memory null is rejected when the two-sided p-value is below the significance level,
        with d above 0 pointing to persistence and below 0 to anti-persistence. The bandwidth trades bias against
        variance: more frequencies lower the standard error, but let short-run autocorrelation bias d, so a strongly
        autocorrelated short-memory series can look like one with long memory.

        The Local Whittle Estimator of Robinson (1995b), also called the Gaussian semiparametric estimator, estimates the
        memory parameter d, the fraction of differencing that leaves short memory (above 0 persistent, below 0
        anti-persistent), from the periodogram at the lowest frequencies. Where the Geweke-Porter-Hudak (GPH) Estimator
        regresses the log periodogram on those frequencies, it maximises a local Whittle likelihood of the periodogram.
        It needs no assumption of normality and has a smaller variance than the log-periodogram regression for the same
        frequencies.

        The formula for the Local Whittle Estimator starts from the periodogram I of the series at the m lowest Fourier
        frequencies $$lambda_j$$, $$j = 1$$, ..., m:

        - lambda_j = 2 * pi * j / n
        - m = floor(n^a)
        - I(lambda_j) = abs(sum(t=1..n, (x_t - bar(x)) * exp(-i * lambda_j * t)))^2 / (2 * pi * n)

        It estimates d as the value that minimises the concentrated local Whittle objective $$R(d)$$, searched between
        -0.5 and 1:

        - R(d) = ln(sum(j=1..m, lambda_j^(2 * d) * I(lambda_j)) / m) - (2 * d / m) * sum(j=1..m, ln(lambda_j))
        - hat(d) = argmin(R(d))

        The statistic divides that estimate by its standard error, which depends only on the number of frequencies:

        - Standard Error = 1 / (2 * sqrt(m))
        - Statistic = hat(d) / Standard Error

        Where $$x_t$$ is the series, $$bar(x)$$ its mean, n the number of observations, a the bandwidth power (0.5 by
        default) and i the imaginary unit. Without long memory the Statistic is standard normal: the short memory null is
        rejected when the two-sided p-value is below the significance level, with $$hat(d)$$ above 0 pointing to
        persistence and below 0 to anti-persistence. As for the Geweke-Porter-Hudak Estimator, more frequencies lower the
        standard error but let short-run autocorrelation bias the estimate.

        The Modified Rescaled Range Test of Lo (1991) is a test of long memory based on the rescaled range (R/S) of Hurst
        and Mandelbrot: the range of the cumulative deviations from the mean, divided by a standard deviation. The
        classical rescaled range also reacts to short-run autocorrelation, so it finds long memory where there is none.
        Lo replaced the standard deviation by a long-run standard deviation that absorbs the short-run autocorrelation,
        so that only long memory moves the statistic.

        The formula for the Modified Rescaled Range Test starts from the partial sums $$S_k$$ of the deviations of the
        series from its mean and their range:

        - S_k = sum(j=1..k, x_j - bar(x))

        It divides that range by the Newey-West long-run standard deviation $$hat(sigma_q)$$, with q lags and the
        autocovariances $$hat(gamma_j)$$:

        - hat(sigma_q)^2 = hat(gamma_0) + 2 * sum(j=1..q, (1 - j / (q + 1)) * hat(gamma_j))
        - V = (max(S_k) - min(S_k)) / (hat(sigma_q) * sqrt(n))

        The number of lags q follows Andrews (1991) from the first autocorrelation $$hat(rho)$$ of the series:

        - q = floor((3 * n / 2)^(1 / 3) * (2 * abs(hat(rho)) / (1 - hat(rho)^2))^(2 / 3))

        Without long memory V follows the range of a Brownian bridge, with distribution function F, and the p-value is
        two-sided:

        - F(v) = 1 + 2 * sum(k=1..Infinity, (1 - 4 * k^2 * v^2) * exp(-2 * k^2 * v^2))
        - P Value = 2 * min(F(V), 1 - F(V))

        Where $$x_j$$ is the series, $$bar(x)$$ its mean, n the number of observations, the maximum and minimum run over
        k, and $$hat(gamma_j)$$ are the autocovariances with n in the denominator. The short memory null is rejected when
        the p-value is below the significance level, which at 5% is when V lies below 0.809 or above 1.862 (Lo, 1991); a
        large V points to persistence, a small one to anti-persistence. The correction for short-run autocorrelation costs
        power: the more lags q, the harder it is to detect long memory.

        For more information, see the following papers:

        - Geweke-Porter-Hudak Estimator: Geweke, J. and Porter-Hudak, S. (1983). "The Estimation and Application of Long
        Memory Time Series Models." Journal of Time Series Analysis, 4(4), 221-238.
        - Geweke-Porter-Hudak Estimator: Robinson, P.M. (1995a). "Log-Periodogram Regression of Time Series with Long
        Range Dependence." The Annals of Statistics, 23(3), 1048-1072.
        - Local Whittle Estimator: Robinson, P.M. (1995b). "Gaussian Semiparametric Estimation of Long Range
        Dependence." The Annals of Statistics, 23(5), 1630-1661.
        - Modified Rescaled Range Test: Lo, A.W. (1991). "Long-Term Memory in Stock Market Prices." Econometrica, 59(5),
        1279-1313.
        - Geweke-Porter-Hudak Estimator, Local Whittle Estimator, Modified Rescaled Range Test: Ding, Z., Granger,
        C.W.J. and Engle, R.F. (1993). "A Long Memory Property of Stock Market Returns and a New Model." Journal of
        Empirical Finance, 1(1), 83-106.
        - Modified Rescaled Range Test: Andrews, D.W.K. (1991). "Heteroskedasticity and Autocorrelation Consistent
        Covariance Matrix Estimation." Econometrica, 59(3), 817-858.

        Also known as:
        - Geweke-Porter-Hudak Estimator: GPH, GPH test, log-periodogram regression
        - Local Whittle Estimator: local Whittle, Gaussian semiparametric estimator, Robinson estimator
        - Modified Rescaled Range Test: Lo's modified R/S, modified R/S test, Lo test

        Args:
            method (str, optional): The test. Options are: "gph" (Geweke-Porter-Hudak Estimator, a log
                periodogram regression), "local_whittle" (Local Whittle Estimator), "modified_rescaled_range"
                (Modified Rescaled Range Test, Lo's modified R/S). Defaults to "gph".
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column. Defaults to "Return".
            power (float, optional): The bandwidth m = ⌊n^power⌋ of the GPH and local Whittle
                tests, between 0 and 1: a larger power uses more frequencies, which lowers the
                standard error but lets short memory bias d. Defaults to 0.5.
            lags (int | None, optional): The lags q of the modified rescaled range. Defaults to
                None, which takes Andrews' (1991) choice.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset, for the GPH and local Whittle tests the d, its Standard Error,
            the Statistic, the P-Value, the Hurst Exponent (d + 0.5), the Frequencies m and the
            Observations; for the modified rescaled range the Statistic V, the P-Value, the Lags
            and the Observations.

        Notes:
        - The tests run on `column` (Return by default). `power` sets the bandwidth power a of the
          Geweke-Porter-Hudak Estimator and the Local Whittle Estimator (m = floor(n^power)), and
          `lags` the lags q of the Modified Rescaled Range Test instead of Andrews' (1991) choice.
        - The Local Whittle Estimator searches d between -0.5 and 1.
        - The test of volatility memory takes the absolute returns, for instance with
          `Econometrics(data=returns.abs(), changes=None)`.
        - A series needs 50 observations that are not all the same, and more than `lags`. An asset without them is
          left out, with a warning.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_long_memory_test()
        ```

        Which returns:

        |                |      AAPL |      MSFT |
        |:---------------|----------:|----------:|
        | d              |   -0.0679 |   -0.0522 |
        | Standard Error |    0.0907 |    0.0907 |
        | Statistic      |   -0.7491 |   -0.5753 |
        | P-Value        |    0.4538 |    0.5651 |
        | Hurst Exponent |    0.4321 |    0.4478 |
        | Frequencies    |   50      |   50      |
        | Observations   | 2513      | 2513      |
        """
        check_option(
            "method", method, ["gph", "local_whittle", "modified_rescaled_range"]
        )
        period = period if period else "daily"
        data = self._filter_benchmark(
            self._get_series_column(period, column), include_benchmark=include_benchmark
        )

        results = {}
        for ticker in data.columns:
            try:
                results[ticker] = long_memory_model.get_long_memory_test(
                    data[ticker], method=method, power=power, lags=lags
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning("No long memory test for %s: %s", ticker, error)

        if not results:
            raise ValueError(
                "None of the assets can be tested: a series needs at least 50 observations that are "
                "not all the same, and more observations than lags."
            )

        return apply_rounding(
            pd.DataFrame(results), rounding if rounding is not None else self._rounding
        )
