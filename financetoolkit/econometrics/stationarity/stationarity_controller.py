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
from financetoolkit.utilities.statistics_model import apply_rounding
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
            raise ValueError(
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
            raise ValueError(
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

        Six tests are available: the Augmented Dickey-Fuller (ADF) test, the Phillips-Perron
        (PP) test, the Zivot-Andrews test, which allows for a single structural break at an
        unknown (endogenously estimated) date, and three tests on the GLS-detrended series of
        Elliott, Rothenberg and Stock (1996): the DF-GLS test, the point-optimal test and the
        Ng-Perron tests.

        All six test the same null hypothesis: the series has a unit root (is a random walk,
        not mean-reverting); the alternative is that it is stationary. This is a standard first
        step before modeling a price series or spread with mean-reverting methods, since those
        methods assume stationarity. `get_kpss_test` is the complement with the null and the
        alternative swapped.

        The ADF test regresses the first difference of the series on its own lagged level and
        `p` lags of its own first difference. The Phillips-Perron test instead corrects for
        heteroskedasticity and serial correlation in the errors nonparametrically via a
        Newey-West long-run variance estimate, rather than by adding lagged-difference terms to
        the regression, so PP and ADF should broadly agree on the same series.

        The ADF and PP tests assume the deterministic component of the series (its constant
        and/or trend) is stable throughout the sample. If a series instead has a single one-time
        break -- e.g. a permanent level shift or a change in trend slope, such as a stock split,
        spin-off, or a structural shift in the business -- the ordinary ADF test is biased
        towards not rejecting the unit root even for a genuinely (trend-)stationary series with
        a break. The Zivot-Andrews test corrects for this by adding a break dummy to the ADF
        regression and choosing, for each asset, the break date that is most favorable to the
        stationary alternative -- which is why it needs its own (more negative) critical values
        rather than the ordinary ADF ones.

        The formula for the Augmented Dickey-Fuller test is as follows:

        - Delta Y_t = alpha + gamma * Y(t-1) + sum(i=1..p, delta_i * Delta Y(t-i)) + epsilon_t
        - ADF = hat(gamma) / SE(hat(gamma))
        - Default Max Lag = min(ceil(12 * (n / 100)^(1 / 4)), floor((n - 5) / 3))

        with Y_t the `column` level (Adj Close by default) and a constant (the default); the
        trend version adds a trend beta * t and the version without deterministic terms drops
        alpha. ADF is compared with MacKinnon (1994, 2010) critical values and p-values. p is
        the number of lags that minimises the AIC, searched from 0 up to `max_lag`.

        The formula for the Phillips-Perron test is as follows:

        - Y_t = alpha + rho * Y(t-1) + u_t
        - t_rho = (hat(rho) - 1) / SE(hat(rho))
        - gamma_0 = sum(t=1..n, hat(u_t)^2) / n
        - s^2 = sum(t=1..n, hat(u_t)^2) / (n - k)
        - lambda^2 = gamma_0 + 2 * sum(j=1..l, (1 - j / (l + 1)) * gamma_j)
        - where gamma_j = sum(t=j+1..n, hat(u_t) * hat(u(t-j))) / n
        - Default Lags = floor(12 * (n / 100)^(1 / 4))
        - Z_t = sqrt(gamma_0 / lambda^2) * t_rho - (lambda^2 - gamma_0) / (2 * lambda * s) * n * SE(hat(rho))

        with the regression fitted by OLS on the `column` level (Adj Close by default), with a
        constant (the default); the trend version adds a trend beta * t. k is the number of
        coefficients and l = `lags`, with the default above. The p-value is the MacKinnon
        (1994) approximation of the Dickey-Fuller distribution and the unit root is rejected at
        5% when it is below 0.05, as in the ADF test; the critical values are the finite-sample
        MacKinnon (2010) ones for the number of observations.

        The formula for the Zivot-Andrews test is as follows:

        - Delta Y_t = mu + theta * DU_t + beta * t + alpha * Y(t-1) + sum(i=1..p, c_i * Delta Y(t-i)) + epsilon_t
        - ZA = min(hat(alpha) / SE(hat(alpha)))

        with Y_t the `column` level (Adj Close by default) and DU_t 1 after the break date T_B
        and 0 before it (a level break, the default). A trend break replaces theta * DU_t by
        gamma * DT_t, with DT_t = t - T_B after the break and 0 before it, and a break in both
        includes both. ZA takes the minimum over T_B, searching every break date outside the
        first and last `trim` (15% by default) of the sample. p is the number of lags that
        minimises the AIC, up to `max_lag` (same default as the ADF test).

        The ADF and PP tests have little power against a stationary series that is close to a
        unit root, such as a slowly reverting spread or rate. Removing the constant and trend
        by GLS at a nearby alternative instead of by OLS (Elliott, Rothenberg and Stock, 1996)
        raises that power close to the best attainable: the DF-GLS test is the ADF test on the
        GLS-detrended series, the point-optimal test compares how well a random walk and that
        nearby alternative fit, and the Ng-Perron tests modify the Phillips-Perron statistics on
        the GLS-detrended series and choose the lags by a modified AIC, which keeps their size
        when the errors are strongly autocorrelated.

        The GLS detrending used by the last three tests is as follows:

        - ᾱ = 1 + c̄ / T, with c̄ = -7 with a constant and -13.5 with a constant and trend
        - y_ᾱ = (y₁, y₂ - ᾱ·y₁, ..., y_T - ᾱ·y_T₋₁) and zₜ = 1 or (1, t) quasi-differenced alike
        - δ̂ = the OLS coefficients of y_ᾱ on z_ᾱ, with S(ᾱ) its residual sum of squares, and S(1) the
          same at ᾱ = 1
        - ỹₜ = yₜ - zₜ'δ̂

        The formula for the DF-GLS test is as follows:

        - Delta y_{d,t} = gamma * y_d(t-1) + sum(i=1..p, delta_i * Delta y_d(t-i)) + epsilon_t
        - DF GLS = hat(gamma) / SE(hat(gamma))

        with y_d the GLS-detrended series, the regression without deterministic terms and
        p = `lags` or chosen by the AIC up to `max_lag` as in the ADF test. With a constant the
        p-value and critical values are MacKinnon's (1994, 2010) for the Dickey-Fuller test
        without deterministic terms; with a trend the critical values are those of Elliott,
        Rothenberg and Stock (1996), Table I, and there is no p-value.

        The formula for the point-optimal test is as follows:

        - Delta y_t = mu + beta * t + b_0 * y(t-1) + sum(j=1..k, b_j * Delta y(t-j)) + e_t
        - hat(omega)^2 = hat(sigma)^2 / (1 - sum(j=1..k, hat(b_j)))^2
        - where hat(sigma)^2 = sum(hat(e_t)^2) / (n - m)
        - P_T = (S(bar(alpha)) - bar(alpha) * S(1)) / hat(omega)^2

        with the autoregression fitted by OLS, the trend beta * t only with a trend, k = `lags`
        or chosen by the AIC up to `max_lag` and m the coefficients. P_T rejects the unit root
        when it is below the critical values of Elliott, Rothenberg and Stock (1996), Table I.

        The formula for the Ng-Perron tests is as follows:

        - kappa = sum(t=2..T, y_d(t-1)^2) / T^2
        - Delta y_{d,t} = b_0 * y_d(t-1) + sum(j=1..k, b_j * Delta y_d(t-j)) + e_t
        - s_AR^2 = hat(sigma_k)^2 / (1 - sum(j=1..k, hat(b_j)))^2
        - MZ_alpha = (y_{d,T}^2 / T - s_AR^2) / (2 * kappa)
        - MSB = sqrt(kappa / s_AR^2)
        - MZ_t = MZ_alpha * MSB
        - MP_T = (bar(c)^2 * kappa - bar(c) * y_{d,T}^2 / T) / s_AR^2
        - MP_T = (bar(c)^2 * kappa + (1 - bar(c)) * y_{d,T}^2 / T) / s_AR^2
        - MAIC(k) = ln(hat(sigma_k)^2) + 2 * (tau(k) + k) / (T - k_max)
        - tau(k) = hat(b_0)^2 * sum(y_d(t-1)^2) / hat(sigma_k)^2

        with y_d the GLS-detrended series. The first MP_T is with a constant, the second with a
        trend. k minimises MAIC(k), every k up to k_max = `max_lag` fitted on the same sample.
        All four reject the unit root below the asymptotic critical values of Ng and Perron
        (2001), Table 1; the rejection flag follows MZ_t.

        For more information about the methods, see the following papers:

        - Dickey, D.A. and Fuller, W.A. (1979). "Distribution of the Estimators for
        Autoregressive Time Series with a Unit Root." Journal of the American Statistical
        Association, 74(366a), 427-431.
        - Phillips, P.C.B., & Perron, P. (1988). "Testing for a Unit Root in Time Series
        Regression." Biometrika, 75(2), 335-346.
        - Zivot, E., & Andrews, D.W.K. (1992). "Further Evidence on the Great Crash,
        the Oil-Price Shock, and the Unit-Root Hypothesis." Journal of Business &
        Economic Statistics, 10(3), 251-270.
        - Perron, P. (1989). "The Great Crash, the Oil Price Shock, and the Unit Root
        Hypothesis." Econometrica, 57(6), 1361-1401.
        - Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). "Efficient Tests for an
        Autoregressive Unit Root." Econometrica, 64(4), 813-836.
        - Ng, S. and Perron, P. (2001). "Lag Length Selection and the Construction of Unit Root
        Tests with Good Size and Power." Econometrica, 69(6), 1519-1554.

        Also known as: ADF test, augmented Dickey-Fuller test, PP test, Z_t test, ZA test,
        structural break unit root test, DF-GLS test, ERS test, point-optimal test, P_T test,
        Ng-Perron test, MZa, MZt, MSB, MPT, stationarity test, mean reversion test, random walk
        test, trending or mean-reverting.

        Referenced against:
        - statsmodels, adfuller (Augmented Dickey-Fuller test): https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
        - arch, PhillipsPerron (Phillips-Perron test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.PhillipsPerron.html
        - arch, DFGLS (DF-GLS test): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.DFGLS.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (str, optional): The test. Options are: "augmented_dickey_fuller" (Augmented
            Dickey-Fuller test), "phillips_perron" (Phillips-Perron test), "zivot_andrews"
            (Zivot-Andrews test with a structural break), "dickey_fuller_gls" (DF-GLS test),
            "ers_point_optimal" (point-optimal test of Elliott, Rothenberg and Stock), "ng_perron"
            (Ng-Perron tests). Defaults to "augmented_dickey_fuller".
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
            asset with fewer than 10 observations has NaN values.

        Notes:
        - The method retrieves historical price data based on the specified `period` and runs the
        chosen test for each asset in the Toolkit instance.
        - The Phillips-Perron p-value is MacKinnon's (1994) approximation and its critical values the
        finite-sample MacKinnon (2010) ones.
        - The DF-GLS lag search follows the ADF test (the AIC on the sample of the largest lag), so
        its lag can differ from arch's DFGLS search; with the same lag the statistics are equal.
        - The point-optimal critical values are interpolated linearly in 1 / T between the sample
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

        KPSS is the natural complement to the Augmented Dickey-Fuller test (`get_unit_root_test`):
        where the ADF null hypothesis is that the series HAS a unit root, the KPSS null hypothesis
        is that the series IS stationary, with a unit root as the alternative. Running both together is
        standard practice to triangulate a confident conclusion -- ADF rejecting a unit root
        and KPSS failing to reject stationarity together give a confident stationarity
        conclusion, while the two tests disagreeing flags an ambiguous case.

        The formula is as follows:

        - Y_t = alpha + e_t
        - Y_t = alpha + beta * t + e_t
        - S_t = sum(i=1..t, hat(e_i))
        - KPSS = sum(t=1..n, S_t^2) / (n^2 * lambda^2)
        - lambda^2 = sum(t=1..n, hat(e_t)^2) / n + (2 / n) * sum(s=1..l, (1 - s / (l + 1)) * sum(t=s+1..n, hat(e_t) * hat(e(t-s))))

        with Y_t the `column` level (Adj Close by default), fitted by OLS with a constant (the
        default, the first line) or with a constant and a trend (the second line). l = `lags`
        or, by default, the Hobijn, Franses and Ooms (2004) automatic bandwidth. The p-value is
        interpolated from the KPSS (1992) critical value table, so it is bounded between 0.01
        and 0.10.

        For more information about the method, see the following paper:

        - Kwiatkowski, D., Phillips, P.C.B., Schmidt, P., & Shin, Y. (1992). "Testing the Null
        Hypothesis of Stationarity against the Alternative of a Unit Root." Journal of
        Econometrics, 54(1-3), 159-178.

        Also known as: KPSS test, stationarity test.

        The test runs statsmodels' kpss.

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
        - The method retrieves historical price data based on the specified `period` and runs the
        KPSS test for each asset in the Toolkit instance.
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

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

        Two individually non-stationary series (e.g. two stock prices, each following a
        random walk) are cointegrated if some linear combination of them is stationary,
        i.e. they share a long-run equilibrium relationship even though each wanders on
        its own in the short run. This is the classic statistical foundation for
        pairs-trading: if two assets are cointegrated, deviations of the spread from its
        equilibrium level tend to revert, making the spread itself tradeable.

        In pairs trading the slope of the regression of the dependent on the independent
        ticker is the hedge ratio, and its residual is the spread that is traded.
        Cointegration found in one window often breaks down in the next, so the relationship
        is usually tested again on a later sample before it is relied on. The result depends
        on which ticker is the dependent one, so the two orderings can disagree;
        `get_johansen_cointegration` tests the pair without that choice.

        Two further residual-based tests are available. The Phillips-Ouliaris tests correct the
        serial correlation of the residuals nonparametrically, with a long-run variance, instead
        of with lagged differences, and add two statistics (P̂u and P̂z) that compare the
        variance of the spread with its long-run variance. The Gregory-Hansen test allows the
        long-run relation to shift once at an unknown date: a pair whose hedge ratio or level
        changed (a merger, a change in index weights, a new regime) looks not cointegrated to
        the Engle-Granger test, while it is cointegrated before and after the shift.

        The formula for the Engle-Granger test is as follows:

        - A_t = alpha + beta * B_t + u_t
        - Delta u_t = gamma * u(t-1) + sum(i=1..p, delta_i * Delta u(t-i)) + epsilon_t
        - EG = hat(gamma) / SE(hat(gamma))

        Step 1 is the OLS regression of the dependent on the independent `column` level (Adj
        Close by default); Step 2 an ADF regression without constant on its residuals u_t. EG is
        compared with the MacKinnon (1994, 2010) cointegration critical values and p-values for
        two variables. p is the number of lags that minimises the AIC, up to `max_lag` (same
        default as `get_unit_root_test`).

        The formula for the Phillips-Ouliaris tests is as follows:

        - u_t = hat(rho) * u(t-1) + k_t
        - s_k^2 = sum(k_t^2) / n
        - Z_t = (hat(rho) - 1) * sqrt(sum(u(t-1)^2)) / s_l - 0.5 * (s_l^2 - s_k^2) / (s_l * sqrt(sum(u(t-1)^2) / n^2))
        - Z_alpha = n * (hat(rho) - 1) - 0.5 * (s_l^2 - s_k^2) / (sum(u(t-1)^2) / n^2)
        - z_t = c + Pi * z(t-1) + xi_t
        - omega_c = hat(omega_{1,1}) - hat(omega_{1,2})^2 / hat(omega_{2,2})
        - M = sum(z_{d,t} * z_{d,t}') / T
        - P_u = n * omega_c / (sum(u_t^2) / T)
        - P_z = n * Tr(hat(Omega) * M^(-1))

        with the autoregression fitted by OLS on the residuals u_t of Step 1, n = T - 1 and s_l^2
        the Newey-West long-run variance of k_t with truncation lag l = `lags`. Z_t takes the
        MacKinnon p-value and critical values of the Engle-Granger test. hat(Omega) is the
        long-run covariance of the residuals xi_t of the autoregression of the pair
        z_t = (A_t, B_t)', with elements hat(omega_{i,j}), M uses the demeaned pair z_{d,t} and
        Tr is the trace. Z_alpha rejects below, P_u and P_z above the asymptotic critical values
        of Phillips and Ouliaris (1990) for one regressor with a constant.

        The formula for the Gregory-Hansen test is as follows:

        - phi_t = 1 if t >= T_B
        - phi_t = 0 if t < T_B
        - A_t = mu_1 + mu_2 * phi_t + alpha * B_t + e_t
        - A_t = mu_1 + mu_2 * phi_t + beta * t + alpha * B_t + e_t
        - A_t = mu_1 + mu_2 * phi_t + alpha_1 * B_t + alpha_2 * B_t * phi_t + e_t
        - ADF_star = min(ADF(T_B))
        - Z_{t,star} = min(Z_t(T_B))
        - Z_{alpha,star} = min(Z_alpha(T_B))

        for every break date T_B outside the first and last `trim` (15% by default) of the
        sample. The three regressions are the level shift, the level shift with trend and the
        regime shift. ADF_star, Z_{t,star} and Z_{alpha,star} (ADF*, Zt* and Z alpha*) are the
        smallest ADF statistic (as in Step 2, with the lags chosen once on the residuals without
        a break), Z_t and Z_alpha of the residuals over the break dates, rejecting no
        cointegration below the critical values of Gregory and Hansen (1996); the rejection flag
        and the break date follow ADF_star.

        For more information about the methods, see the following papers:

        - Engle, R.F. and Granger, C.W.J. (1987). "Co-integration and Error Correction:
        Representation, Estimation, and Testing." Econometrica, 55(2), 251-276.
        - Phillips, P.C.B. and Ouliaris, S. (1990). "Asymptotic Properties of Residual Based
        Tests for Cointegration." Econometrica, 58(1), 165-193.
        - Gregory, A.W. and Hansen, B.E. (1996). "Residual-Based Tests for Cointegration in
        Models with Regime Shifts." Journal of Econometrics, 70(1), 99-126.

        Also known as: EG test, residual-based cointegration test, pairs-trading test,
        Phillips-Ouliaris test, PO test, Pu, Pz, Gregory-Hansen test, cointegration with a
        structural break, regime shift cointegration.

        Referenced against:
        - statsmodels, coint (Engle-Granger test): https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html
        - arch, phillips_ouliaris (Phillips-Ouliaris tests): https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.phillips_ouliaris.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to test. Defaults to "Adj Close".
            method (str, optional): The test. Options are: "engle_granger" (Engle-Granger test),
            "phillips_ouliaris" (Phillips-Ouliaris tests), "gregory_hansen" (Gregory-Hansen test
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
        - The method retrieves historical price data based on the specified `period` for every
        ticker in the Toolkit instance and runs the chosen test on every ordered pair.
        - The Phillips-Ouliaris Ẑt and Ẑα differ from arch's by up to about 0.3%, as arch scales
        some of the sample moments by T where the paper's formulas above use n = T - 1; P̂u and P̂z
        are equal.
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

        |               |   Engle-Granger Statistic |   P-Value |   Critical Value 5% | Cointegrated (5%)   |
        |:--------------|--------------------------:|----------:|--------------------:|:--------------------|
        | ('KO', 'PEP') |                   -1.0287 |    0.8973 |              -3.341 | False               |
        | ('PEP', 'KO') |                   -2.0562 |    0.4993 |              -3.341 | False               |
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

        The Engle-Granger test only handles two assets and imposes an arbitrary
        normalization (which asset is "dependent"). Johansen's test generalizes this to
        `N >= 2` assets at once by testing the rank of the long-run coefficient matrix in a
        Vector Error Correction Model (VECM) fit to all assets jointly. The estimated rank
        equals the number of independent cointegrating (long-run equilibrium) relationships
        among the assets: rank 0 means none of them are cointegrated, rank `N` means the
        whole system is already stationary in levels, and a rank in between means that many
        independent stationary combinations exist among the `N` individually non-stationary
        price series.

        The formula is as follows:

        - Delta Y_t = Pi * Y(t-1) + sum(i=1..k, Gamma_i * Delta Y(t-i)) + mu + epsilon_t
        - Trace(r) = -T * sum(i=r+1..N, ln(1 - lambda_i))
        - Max Eigenvalue(r) = -T * ln(1 - lambda_{r+1})

        with Y_t the vector of `column` levels (Adj Close by default), k = `lags` (1 by default)
        and the deterministic term mu: none (Johansen's case 1), an unrestricted constant (the
        default, case 3) or a linear trend (the levels are linearly detrended before the test,
        evaluated against the case 5 critical values). lambda_1 >= ... >= lambda_N are the
        eigenvalues of the reduced-rank regression of Delta Y_t on Y(t-1), both corrected for
        the lagged differences and mu. Each statistic rejects "rank <= r" at the 5% level when
        it exceeds its 95% critical value.

        For more information about the method, see the following papers:

        - Johansen, S. (1988). "Statistical Analysis of Cointegration Vectors." Journal of
        Economic Dynamics and Control, 12(2-3), 231-254.
        - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in
        Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.
        - MacKinnon, J.G., Haug, A.A., & Michelis, L. (1999). "Numerical Distribution
        Functions of Likelihood Ratio Tests for Cointegration." Journal of Applied
        Econometrics, 14(5), 563-577.

        Also known as: Johansen test, Johansen procedure, VECM rank test.

        The test runs statsmodels' coint_johansen.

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
        - The method retrieves historical price data based on the specified `period` for every ticker
        in the Toolkit instance and runs the Johansen test jointly across all of them.
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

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

        The OLS slope of one cointegrated price on another is consistent, but its standard
        errors and t-statistics are not valid: the regression errors are autocorrelated and
        correlated with the shocks of the regressor. Three estimators correct this. Dynamic OLS
        adds leads and lags of the differenced regressor, Fully Modified OLS corrects the
        dependent series and the slope with the long-run covariances of the errors and the
        regressor's shocks, and the Canonical Cointegrating Regression transforms both series
        before OLS. Their slope is the hedge ratio of a pairs trade, with a standard error to
        judge it by.

        The formula for Dynamic OLS is as follows:

        - A_t = alpha + beta * B_t + sum(j=-p..p, gamma_j * Delta B(t-j)) + e_t
        - cov(hat(alpha), hat(beta)) = hat(omega)^2 * (X' * X)^(-1)

        fitted by OLS, with A the dependent and B the independent ticker's `column` level (Adj
        Close by default), p = `leads_lags`, or the p from 0 to floor(T^(1/3)) that minimises the
        BIC on a shared sample, and hat(omega)^2 the Newey-West long-run variance of the
        residuals.

        The moments shared by Fully Modified OLS and the Canonical Cointegrating Regression are
        as follows:

        - Aₜ = α + β·Bₜ + uₜ by OLS and wₜ = (ûₜ, ΔBₜ)', t = 2..T, n = T - 1
        - Σ̂ = Σwₜwₜ' / n, Λ̂ = Σ(s=1..l) (1 - s / (l + 1))·Σₜ wₜ₋ₛwₜ' / n, with l = `bandwidth`
        - Ω̂ = Σ̂ + Λ̂ + Λ̂', Δ̂ = Σ̂ + Λ̂ and ω̂₁₁.₂ = ω̂₁₁ - ω̂₁₂² / ω̂₂₂

        The formula for Fully Modified OLS is as follows:

        - A_{plus,t} = A_t - (hat(omega_{1,2}) / hat(omega_{2,2})) * Delta B_t
        - hat(delta_plus) = hat(Delta_{2,1}) - hat(Delta_{2,2}) * hat(omega_{2,1}) / hat(omega_{2,2})
        - hat(theta) = (Z' * Z)^(-1) * (Z' * A_plus - n * e_2 * hat(delta_plus))
        - cov(hat(theta)) = omega_c * (Z' * Z)^(-1)
        - where omega_c = hat(omega_{1,1}) - hat(omega_{1,2}) * hat(omega_{2,2})^(-1) * hat(omega_{2,1})

        with hat(theta) = (hat(alpha), hat(beta))', Z_t = (1, B_t), e_2 = (0, 1)' and
        hat(omega_{i,j}) and hat(Delta_{i,j}) the elements of the long-run and one-sided
        long-run covariances.

        The formula for the Canonical Cointegrating Regression is as follows:

        - B_{star,t} = B_t - G' * w_t
        - where G = hat(Sigma)^(-1) * hat(Gamma_2)
        - A_{star,t} = A_t - H' * w_t
        - where H = G * hat(beta_OLS) + e_2 * hat(omega_{1,2}) / hat(omega_{2,2})
        - hat(theta) = (Z_star' * Z_star)^(-1) * Z_star' * A_star
        - cov(hat(theta)) = omega_c * (Z_star' * Z_star)^(-1)

        with hat(Gamma_2) = (hat(Delta_{2,1}), hat(Delta_{2,2}))', e_2 = (0, 1)',
        Z_{star,t} = (1, B_{star,t}) and hat(theta) = (hat(alpha), hat(beta))', the OLS
        regression of A_star on Z_star.

        The slope's p-value is two-sided from the standard normal distribution.

        For more information about the methods, see the following papers:

        - Stock, J.H. and Watson, M.W. (1993). "A Simple Estimator of Cointegrating Vectors in
        Higher Order Integrated Systems." Econometrica, 61(4), 783-820.
        - Phillips, P.C.B. and Hansen, B.E. (1990). "Statistical Inference in Instrumental
        Variables Regression with I(1) Processes." Review of Economic Studies, 57(1), 99-125.
        - Park, J.Y. (1992). "Canonical Cointegrating Regressions." Econometrica, 60(1),
        119-143.

        Also known as: DOLS, dynamic OLS, FMOLS, fully modified OLS, CCR, canonical
        cointegrating regression, long-run hedge ratio, cointegrating vector.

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
        - The method retrieves historical price data based on the specified `period` for every
        ticker in the Toolkit instance and estimates the regression on every ordered pair.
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

        |               |   Intercept |   Slope |   Slope Standard Error |   Slope P-Value |
        |:--------------|------------:|--------:|-----------------------:|----------------:|
        | ('KO', 'PEP') |      35.951 |  0.1389 |                 0.0687 |          0.0431 |
        | ('PEP', 'KO') |     117.559 |  0.4902 |                 0.2451 |          0.0455 |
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

        The Engle-Granger and Johansen tests need both series to be integrated of order one.
        The bounds test of Pesaran, Shin and Smith (2001) works whether the regressor is
        stationary, integrated or a mix: it tests the lagged levels in an error correction
        regression and compares the F-statistic with two bounds, one for a stationary and one
        for an integrated regressor. Above the upper bound a long-run relation exists either
        way, below the lower bound it does not, and in between the answer depends on the
        regressor's order of integration. This makes it a common test for macroeconomic series
        and rates, where unit root tests are often inconclusive.

        The formula is as follows:

        - Delta y_t = c_0 + c_1 * t + pi_y * y(t-1) + pi_x * x(t-1) + sum(i=1..p-1, phi_i * Delta y(t-i)) + sum(j=0..q-1, psi_j * Delta x(t-j)) + u_t
        - F = ((SSR_restricted - SSR) / 2) / (SSR / (n - k))
        - t = hat(pi_y) / SE(hat(pi_y))
        - theta = -hat(pi_x) / hat(pi_y)

        The first line is the conditional error correction form of an ARDL(p, q), fitted by OLS,
        with the trend c_1 * t only when one is included, y the dependent and x the independent
        ticker's `column` level (Adj Close by default). p = `lags` and q = `exogenous_lags`, or
        the pair from 1 to `max_lag` (4 by default) that minimises the AIC on a shared sample.
        F is the Wald F-statistic of pi_y = 0 and pi_x = 0, and t guards against a degenerate
        relation with pi_y = 0. theta is the long-run coefficient and hat(pi_y) the speed of
        adjustment. The pair is cointegrated when F is above its upper bound and t below its
        upper bound, not cointegrated when F is below its lower bound or t above its lower
        bound, and inconclusive otherwise, at 5% with the asymptotic bounds of Pesaran, Shin
        and Smith (2001) for one regressor (case III with a constant, case V with a constant
        and trend).

        For more information about the method, see the following papers:

        - Pesaran, M.H., Shin, Y. and Smith, R.J. (2001). "Bounds Testing Approaches to the
        Analysis of Level Relationships." Journal of Applied Econometrics, 16(3), 289-326.
        - Pesaran, M.H. and Shin, Y. (1999). "An Autoregressive Distributed Lag Modelling
        Approach to Cointegration Analysis." In Strøm, S. (ed.), Econometrics and Economic
        Theory in the 20th Century, Cambridge University Press.

        Also known as: ARDL bounds test, PSS bounds test, ARDL cointegration, UECM, conditional
        error correction model, autoregressive distributed lag.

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
        - The method retrieves historical price data based on the specified `period` for every
        ticker in the Toolkit instance and runs the test on every ordered pair.
        - The bounds are asymptotic; statsmodels' bounds_test gives simulated finite-sample
        p-values for the same F-statistic.
        - The orders start at 1, so the regression always holds the current change of x
        (statsmodels' order search also tries q = 0).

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

        |               |   F Statistic |   F Upper Bound 5% | Bounds Decision (5%)   |   Long-Run Coefficient |
        |:--------------|--------------:|-------------------:|:-----------------------|-----------------------:|
        | ('KO', 'PEP') |        0.1158 |               5.73 | Not Cointegrated       |                 0.0174 |
        | ('PEP', 'KO') |        1.5994 |               5.73 | Not Cointegrated       |                -0.5913 |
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

        Once `get_johansen_cointegration` finds r long-run relations among the prices, the
        VECM ΔYₜ = α·β'·Yₜ₋₁ + Σ(i=1..k) Γᵢ·ΔYₜ₋ᵢ + μ + εₜ splits them into β, the relations
        themselves, and α, the speed at which each price corrects a deviation. A ticker whose
        row of β is zero does not belong in any relation and can be dropped. A ticker whose row
        of α is zero does not correct: the others move towards it, so it leads price discovery
        and in a pairs trade it is the leg that does not revert.

        The formula is as follows:

        - S_{i,j} = sum(t=1..T, R_{i,t} * R_{j,t}') / T
        - Det(lambda_U * S_{1,1} - S_{1,0} * S_{0,0}^(-1) * S_{0,1}) = 0
        - Det(lambda_R * H' * S_{1,1} * H - H' * S_{1,0} * S_{0,0}^(-1) * S_{0,1} * H) = 0
        - LR = T * sum(j=1..r, ln((1 - lambda_{R,j}) / (1 - lambda_{U,j})))

        with R_{0,t} and R_{1,t} the residuals of Delta Y_t and Y(t-1) on Delta Y(t-1), ...,
        Delta Y(t-k) and the deterministic terms, Y the `column` levels (Adj Close by default),
        k = `lags` and Det the determinant. The unrestricted eigenvalues lambda_{U,1} >= ... >=
        lambda_{U,N} solve the first problem; the third line is the exclusion of ticker i
        (beta = H * phi, H the identity without column i). For the weak exogeneity of ticker i
        (alpha = A * psi, A the identity without column i), the restricted eigenvalues lambda_R
        solve the same problem with S_{0,0}, S_{0,1} and S_{1,1} corrected for R_{0,t} of ticker
        i, and S_{0,0} and S_{0,1} reduced to the other tickers. LR is chi-squared with r
        degrees of freedom under the restriction, with r = `rank`, or the rank of the Johansen
        trace test at 5% by default.

        For more information about the method, see the following papers:

        - Johansen, S. and Juselius, K. (1990). "Maximum Likelihood Estimation and Inference on
        Cointegration — With Applications to the Demand for Money." Oxford Bulletin of
        Economics and Statistics, 52(2), 169-210.
        - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in
        Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.

        Also known as: weak exogeneity test, exclusion test, alpha restriction, beta restriction,
        Johansen restriction test, long-run exclusion, price leadership.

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
        - The method retrieves historical price data based on the specified `period` for every
        ticker in the Toolkit instance and tests the restrictions jointly across all of them.
        - The statistics were checked against a direct numerical maximisation of the restricted
        VECM likelihood. With det_order 1 the trend enters the short-run regression
        (unrestricted), whereas `get_johansen_cointegration` detrends the levels first, so the
        default rank can come from a slightly different model.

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

        "Granger causality" is a statement about predictive power, not true causation:
        one asset is said to Granger-cause another if past values of the first,
        combined with past values of the second itself, predict the second
        significantly better than past values of the second alone.

        On daily data a significant result can reflect trading hours rather than
        information: of two markets that close at different times, the one that closes
        later already contains news the other only prices the next day, so it appears to
        predict it. The result also depends on `max_lag`, so it is usually checked at a few
        lag lengths, and across many pairs some significant results arise by chance alone.

        The formula is as follows:

        - A_t = c + sum(i=1..p, a_i * A(t-i)) + e_t
        - A_t = c + sum(i=1..p, a_i * A(t-i)) + sum(i=1..p, b_i * B(t-i)) + u_t
        - F = ((RSS_r - RSS_u) / p) / (RSS_u / (T - 2 * p - 1))

        with the restricted regression first and the unrestricted second, A the dependent and B
        the independent ticker's `column` (Return by default), p = `max_lag` (5 by default) and T
        the number of observations after the lags. F is F-distributed with p and T - 2p - 1
        degrees of freedom.

        For more information about the method, see the following paper:

        - Granger, C.W.J. (1969). "Investigating Causal Relations by Econometric Models
        and Cross-Spectral Methods." Econometrica, 37(3), 424-438.

        Also known as: Granger causality test, predictive causality, lead-lag test.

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
        - The method retrieves historical return data based on the specified `period` for every
        ticker in the Toolkit instance and runs the Granger causality test on every ordered pair.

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

        |                  |   F-Statistic |   P-Value | Granger-Causes (5%)   |
        |:-----------------|--------------:|----------:|:----------------------|
        | ('CLUSD', 'XLE') |        4.2749 |    0.0007 | True                  |
        | ('XLE', 'CLUSD') |        1.5533 |    0.1705 | False                 |
        """
        period = period if period else "daily"
        returns = self._get_series_column(period, column)

        pairs = self._all_ordered_pairs(include_benchmark=include_benchmark)
        logger.info("Computing %d dependent/independent ticker pairs", len(pairs))

        rows = {
            (ticker_a, ticker_b): causality_model.get_granger_causality(
                returns[ticker_a], returns[ticker_b], max_lag=max_lag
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
        keeps most of the memory of the prices, (1 - L)^d with a d between 0 and 1.

        A price series has a unit root, so models that need a stationary input usually take
        returns, the first difference (d = 1), which throws away the memory of the series: the
        return of today says nothing about where the price stands. López de Prado (2018) shows
        that a fractional d, often between 0.2 and 0.6 for prices, already gives a stationary
        series that keeps most of that memory (a correlation with the prices well above that of
        the returns). Find the smallest such d with `get_minimum_fractional_difference`.

        The formula is as follows, with Xₜ the log of the `column` (Adj Close by default):

        - omega_0 = 1
        - omega_k = -omega_{k-1} * (d - k + 1) / k
        - FFD_t = sum(k=0..L, omega_k * X(t-k))
        - Expanding_t = sum(k=0..t, omega_k * X(t-k))
        - Weight Loss_t = sum(j=t+1..n-1, abs(omega_j)) / sum(j=0..n-1, abs(omega_j))

        with omega_k the binomial weights of (1 - L)^d (Hosking, 1981). The fixed-width window
        (FFD) sums up to L, the last lag whose weight is at least the threshold (1e-5 by
        default) in absolute value, so every date has the same weights. The expanding window
        sums over the whole history up to t and is kept from the first date at which the
        Weight Loss, the share of the weight that falls before the start of the series, is at
        most the threshold (0.01 by default). d = 0 returns the log prices, d = 1 the log
        returns.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, chapter 5
        (Snippets 5.1 to 5.3).
        - Hosking, J.R.M. (1981). "Fractional Differencing." Biometrika, 68(1), 165-176.

        Also known as: fractional differentiation, fractionally differenced prices, FFD, fixed-width
        window fracdiff, memory-preserving stationarity transform.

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
          fixed-width window spans about 3,400 observations for d = 0.2, 1,460 for d = 0.4 and 230
          for d = 0.8, so a small d needs a long history: on a shorter one the result is NaN throughout. A
          larger threshold shortens the window (1e-4: about 500, 280 and 64; 0.01: about 10).
        - The weights, the skipped values and the series agree with RiskLabAI to 1e-14.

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

        The formula is as follows, with Xₜ the log of the `column` (Adj Close by default):

        - X_d = FFD(X, d)
        - Correlation = corr(X_d, X)

        for d = 0, 0.1, ..., 1 (`step`), with FFD of `get_fractional_difference` with the
        weight threshold (0.01 by default), and the ADF test on X_d with `get_unit_root_test`
        (constant, lags by AIC up to `max_lag`, 1 by default), as in López de Prado's Snippet
        5.4. The minimum d is the smallest d whose ADF p-value is below 1 - `confidence` (0.05
        by default), refined in steps of `step` / 10 between the last d that fails and the first
        that passes. The Correlation is taken over the dates of X_d: the memory kept.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 5.6
        (Snippet 5.4).
        - Dickey, D.A. and Fuller, W.A. (1979). "Distribution of the Estimators for Autoregressive
        Time Series with a Unit Root." Journal of the American Statistical Association, 74(366a),
        427-431.

        Also known as: minimum d, optimal fractional differentiation, minimum FFD, memory-preserving
        stationarity.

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

        The ADF test looks for mean reversion (a left tail); these tests look at the right tail:
        a price that grows faster than a random walk, as in a bubble, gives a large positive ADF
        statistic over the window of the bubble. The SADF test runs the ADF regression on every
        window from the first observation that is at least the minimum window long and takes the
        largest statistic; the GSADF test also moves the start of the window, so it finds a
        bubble that came after an earlier one collapsed. A statistic above its critical value
        rejects the random walk in favour of explosive behaviour somewhere in the sample; which
        dates are explosive follows from `get_bubble_episodes`.

        The formula is as follows, with yₜ the log of the `column` (Adj Close by default) and T
        observations:

        - Delta y_t = alpha + beta * y(t-1) + sum(i=1..k, gamma_i * Delta y(t-i)) + epsilon_t
        - ADF(r_1, r_2) = hat(beta) / SE(hat(beta))
        - w = floor((0.01 + 1.8 / sqrt(T)) * T)
        - SADF = max(ADF(0, r_2))
        - GSADF = max(BSADF(r_2))
        - BSADF(r_2) = max(ADF(r_1, r_2))

        with the regression on the observations r_1 to r_2, k = `lag_order` and w the minimum
        window of PSY (2015). SADF takes the maximum over r_2 >= w - 1, GSADF over r_2 and BSADF
        over r_1 <= r_2 - w + 1. The critical values and the p-value come from `simulations`
        random walks y_t = y(t-1) + 1 / T + epsilon_t, with standard normal epsilon_t and the
        same T, w and k: the 90%, 95% and 99% quantiles of the simulated statistic and the share
        of simulated statistics at least as large.

        For more information, see the following papers:

        - Phillips, P.C.B., Shi, S. and Yu, J. (2015). "Testing for Multiple Bubbles: Historical
        Episodes of Exuberance and Collapse in the S&P 500." International Economic Review, 56(4),
        1043-1078.
        - Phillips, P.C.B., Wu, Y. and Yu, J. (2011). "Explosive Behavior in the 1990s Nasdaq: When
        Did Exuberance Escalate Asset Values?" International Economic Review, 52(1), 201-226.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section
        17.4.2 (Snippets 17.1 to 17.4).

        Also known as: GSADF test, SADF test, sup ADF, generalized sup ADF, PSY test, PWY test,
        explosive root test, right-tailed unit root test, bubble detection.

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

        For every date, the BSADF statistic is the largest ADF statistic of the windows that end
        on that date, so it only uses data up to the date: it rises once the prices start to grow
        explosively and falls back when the bubble collapses. A bubble starts on the first date
        its statistic crosses above the critical value of that date and ends on the last date
        before it falls back. PSY (2015) show that the backward windows date-stamp a bubble that
        follows an earlier one, which the forward sequence of PWY (2011) misses.

        The formula is as follows, with yₜ the log of the `column` (Adj Close by default) and the
        ADF(r₁, r₂) statistics and minimum window w of `get_bubble_test`:

        - BSADF(r_2) = max(ADF(r_1, r_2))
        - Bubble(r_2) = 1 if BSADF(r_2) > CV(r_2)
        - Minimum Duration = max(1, Round(ln(T)))

        with the maximum over r_1 <= r_2 - w + 1 (the backward sequence); the forward sequence
        takes ADF(0, r_2) instead. CV(r_2) is the `confidence` quantile (95% by default) of the
        same statistic at r_2 over `simulations` random walks y_t = y(t-1) + 1 / T + epsilon_t.
        An episode is a run of bubble dates of at least `minimum_duration` observations, by
        default the rounded ln(T) (delta * log(T) with delta = 1 in PSY, 2015).

        For more information, see the following papers:

        - Phillips, P.C.B., Shi, S. and Yu, J. (2015). "Testing for Multiple Bubbles: Historical
        Episodes of Exuberance and Collapse in the S&P 500." International Economic Review, 56(4),
        1043-1078.
        - Phillips, P.C.B., Wu, Y. and Yu, J. (2011). "Explosive Behavior in the 1990s Nasdaq: When
        Did Exuberance Escalate Asset Values?" International Economic Review, 52(1), 201-226.

        Also known as: BSADF, backward sup ADF, PSY date-stamping, bubble dating, explosive episodes,
        exuberance periods.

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

        |             | Start                 | End                   |   Duration | Peak Date             |   Peak Statistic |
        |:------------|:----------------------|:----------------------|-----------:|:----------------------|-----------------:|
        | ('NVDA', 1) | 2020-08-03/2020-08-09 | 2020-09-07/2020-09-13 |          6 | 2020-08-24/2020-08-30 |           1.0849 |
        | ('NVDA', 2) | 2021-10-25/2021-10-31 | 2021-12-27/2022-01-02 |         10 | 2021-11-15/2021-11-21 |           1.409  |
        | ('NVDA', 3) | 2023-05-22/2023-05-28 | 2023-07-31/2023-08-06 |         11 | 2023-06-12/2023-06-18 |           1.0915 |
        | ('NVDA', 4) | 2024-01-29/2024-02-04 | 2025-01-20/2025-01-26 |         52 | 2024-06-10/2024-06-16 |           1.5086 |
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

        The regression lets the log prices follow a random walk up to a break date and an
        explosive process after it, and the statistic is the t-statistic of the explosive
        coefficient. Every date in the middle of the sample is tried as the break; the largest
        statistic (SDFC) is compared with critical values simulated under a random walk, and its
        date is the most likely start of the explosive regime. Unlike the Chow test of
        `get_chow_test`, which tests a known break in the coefficients of a regression, the break
        date is unknown and the alternative is a bubble.

        The formula is as follows, with yₜ the log of the `column` (Adj Close by default) minus its
        first value, so the test does not depend on the level of the prices:

        - Delta y_t = delta * y(t-1) * D_t(tau) + epsilon_t
        - D_t(tau) = 1 if t > tau
        - D_t(tau) = 0 if t <= tau
        - DFC(tau) = hat(delta) / SE(hat(delta))
        - SDFC = max(DFC(tau))

        with tau the break date and SE from the residuals of all T - 1 changes. SDFC is the
        supremum over the break dates (Andrews, 1993), over tau from floor(`trim` * T) to
        T - 1 - floor(`trim` * T). The critical values and the p-value come from `simulations`
        Gaussian random walks of the same length started at zero.

        For more information, see the following sources:

        - Homm, U. and Breitung, J. (2012). "Testing for Speculative Bubbles in Stock Markets: A
        Comparison of Alternative Methods." Journal of Financial Econometrics, 10(1), 198-231.
        - Andrews, D.W.K. (1993). "Tests for Parameter Instability and Structural Change With
        Unknown Change Point." Econometrica, 61(4), 821-856.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 17.4.1.

        The book writes the regression on the log prices as they are; here their first value is
        subtracted, so the statistic does not change with the price level.

        Also known as: DFC, SDFC, Chow-type Dickey-Fuller, sup DFC, Homm-Breitung test, explosive
        break test.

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

        A fractionally integrated series (1 - L)^d·xₜ = uₜ has autocorrelations that decay
        hyperbolically, like k^(2d - 1), instead of exponentially: d = 0 is short memory, 0 < d < 0.5
        long memory that is still stationary, 0.5 ≤ d < 1 non-stationary but mean-reverting and
        d = 1 a unit root. Returns of liquid assets usually have d close to 0, while their absolute
        or squared returns (volatility) and many macroeconomic series such as inflation have d
        between 0.2 and 0.5. The Hurst exponent of the series is H = d + 0.5 (see
        `get_hurst_exponent` in the risk module); the fractional difference that removes the
        memory is `get_fractional_difference`.

        The formula for the GPH test (Geweke and Porter-Hudak, 1983) is as follows:

        - I(lambda_j) = abs(sum(t=1..n, (x_t - bar(x)) * exp(-i * lambda_j * t)))^2 / (2 * pi * n)
        - lambda_j = 2 * pi * j / n
        - m = floor(n^`power`)
        - ln(I(lambda_j)) = c + d * (-ln(4 * sin(lambda_j / 2)^2)) + u_j
        - Standard Error = pi / sqrt(24 * m)
        - Statistic = d / Standard Error

        with I the periodogram at the Fourier frequencies lambda_j, j = 1, ..., m, i the
        imaginary unit, `power` = 0.5 by default and x_t the `column` series (Return by
        default). d is the least squares slope and u_j the error. The Standard Error is
        Robinson's (1995a); the Statistic is standard normal without long memory, with a
        two-sided p-value.

        The formula for the local Whittle test (Robinson, 1995b) is as follows:

        - R(d) = ln(sum(j=1..m, lambda_j^(2 * d) * I(lambda_j)) / m) - (2 * d / m) * sum(j=1..m, ln(lambda_j))
        - hat(d) = argmin(R(d))
        - Standard Error = 1 / (2 * sqrt(m))
        - Statistic = hat(d) / Standard Error

        with the minimum over -0.5 < d < 1, the same frequencies and a two-sided p-value.

        The formula for the modified rescaled range test (Lo, 1991) is as follows:

        - V = (max(S_k) - min(S_k)) / (hat(sigma_q) * sqrt(n))
        - where S_k = sum(j=1..k, x_j - bar(x))
        - hat(sigma_q)^2 = hat(gamma_0) + 2 * sum(j=1..q, (1 - j / (q + 1)) * hat(gamma_j))
        - q = floor((3 * n / 2)^(1 / 3) * (2 * abs(hat(rho)) / (1 - hat(rho)^2))^(2 / 3))
        - F(v) = 1 + 2 * sum(k=1..Infinity, (1 - 4 * k^2 * v^2) * exp(-2 * k^2 * v^2))
        - P Value = 2 * min(F(V), 1 - F(V))

        with the maximum and minimum over k. hat(sigma_q)^2 is the Newey-West variance with the
        autocovariances hat(gamma_j) (n in the denominator), so short-term autocorrelation alone
        does not reject; q comes from the first autocorrelation hat(rho) (Andrews, 1991) unless
        `lags` is given. Without long memory V follows the range of a Brownian bridge, with
        distribution function F, and the p-value is two-sided (V below 0.809 or above 1.862
        rejects at 5%).

        For more information, see the following papers:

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

        Also known as: long memory, long-range dependence, fractional integration, ARFIMA d,
        GPH, log-periodogram regression, local Whittle, Gaussian semiparametric estimator, Lo's
        modified R/S, persistence.

        Args:
            method (str, optional): The test. Options are: "gph" (Geweke-Porter-Hudak log periodogram
                regression), "local_whittle" (Robinson's local Whittle estimator), "modified_rescaled_range"
                (Lo's modified rescaled range). Defaults to "gph".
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
        - The test of volatility memory takes the absolute returns, for instance with
          `Econometrics(data=returns.abs(), changes=None)`.
        - A series needs 50 observations.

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
            raise ValueError("None of the assets has 50 observations.")

        return apply_rounding(
            pd.DataFrame(results), rounding if rounding is not None else self._rounding
        )
