"""Regression Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.econometrics.helpers import BENCHMARK_TICKER
from financetoolkit.econometrics.regression import (
    fama_macbeth_model,
    panel_data_model,
    regression_model,
)
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
)
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER, get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501

logger = get_logger()


@filter_shown_columns
@track_sources
class RegressionEconometrics:
    """
    Regressions: OLS, WLS, GLS, logistic, probit and quantile regressions, Fama-MacBeth, and fixed and random effects panels with the Hausman test.
    """

    @handle_errors
    def get_ols(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        cov_type: str = "nonrobust",
        clusters: pd.Series | None = None,
        lags: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        method: str = "ols",
    ) -> pd.DataFrame:
        """
        Fit an Ordinary Least Squares (OLS) regression: how the dependent ticker moves with the
        independent tickers, such as a beta against an index, on the returns by default, or a
        robust (M-estimation) regression that outliers do not dominate.

        Ordinary least squares (OLS) regression explains one series, the dependent ticker, with the straight line (or
        plane) through one or more other series, the independent tickers, that has the smallest sum of squared
        residuals. Each coefficient is the expected change in the dependent ticker for a one-unit change in that
        independent ticker, holding the others fixed, and the intercept is what remains when all of them are zero. With
        returns this estimates how strongly one asset moves with others, such as a beta against an index. Least squares
        squares every residual, so a single observation can pull the line far; the robust M-estimators instead weight an
        observation down once its residual is large.

        The Ordinary Least Squares (OLS) regression chooses the coefficients that minimize the sum of squared residuals.
        Under the classical assumptions (linearity, no perfect multicollinearity, homoskedastic and uncorrelated errors)
        it is the best linear unbiased estimator (the Gauss-Markov theorem).

        The formula for the Ordinary Least Squares estimate solves the normal equations, with y the dependent series and
        X the independent series plus a constant column:

        - hat(beta) = (X' * X)^(-1) * X' * y

        The residuals $$e = y - X * hat(beta)$$ give the residual variance with k coefficients over n observations, and
        with it the classical covariance of the coefficients:

        - hat(sigma)^2 = e' * e / (n - k)
        - cov(hat(beta)) = hat(sigma)^2 * (X' * X)^(-1)

        The heteroskedasticity-robust (sandwich) covariances of White (1980) replace the constant variance by a weight
        $$omega_t$$ per observation, with $$x_t$$ the regressors of observation t. HC0 to HC3 use the four weights below
        in that order, the last two with the leverage $$h_t$$ of the observation (MacKinnon and White, 1985):

        - cov(hat(beta)) = (X' * X)^(-1) * sum(t=1..n, omega_t * x_t * x_t') * (X' * X)^(-1)
        - omega_t = e_t^2
        - omega_t = e_t^2 * n / (n - k)
        - omega_t = e_t^2 / (1 - h_t)
        - omega_t = e_t^2 / (1 - h_t)^2
        - h_t = x_t' * (X' * X)^(-1) * x_t

        The HAC covariance of Newey and West (1987) also allows for autocorrelation up to L lags, from the products
        $$g_t$$ of the regressors and the residuals with weights that fall off linearly with the lag (Bartlett):

        - g_t = x_t * e_t
        - cov(hat(beta)) = (X' * X)^(-1) * (sum(t=1..n, g_t * g_t') + sum(j=1..L, (1 - j / (L + 1)) * sum(t=j+1..n, g_t
          * g(t-j)' + g(t-j) * g_t'))) * (X' * X)^(-1)

        The cluster-robust covariance sums $$g_t$$ within each of G clusters and scales the sandwich by G / (G - 1) * (n -
        1) / ($$n - k$$). Each coefficient's t-statistic divides it by its standard error, and the $$R^2$$ is the share of
        the variance of y the regression explains:

        - t = hat(beta_j) / SE(hat(beta_j))
        - R^2 = 1 - e' * e / sum(t=1..n, (y_t - mean(y))^2)

        The p-values come from a Student-t distribution with $$n - k$$ degrees of freedom for the classical covariance and
        from the standard normal distribution for the robust ones, which are asymptotic results. A p-value below the
        chosen significance level (such as 0.05) means the coefficient differs from zero. The coefficients stay unbiased
        when the errors are heteroskedastic, but the classical standard errors do not: a robust covariance such as HC1
        (or HC3 in small samples) fixes them, and HAC when the errors are also autocorrelated. Squaring the residuals
        lets a few extreme returns, such as those of a crash, set the line.

        The Huber M-Estimator of Huber (1964) is a robust regression: it minimizes a loss that is quadratic for small
        residuals, like least squares, and linear for large ones, so that a few extreme returns do not dominate the
        coefficients.

        The formula for the Huber M-Estimator starts from the residuals $$e_t$$ of the current fit and their robust scale
        s, the median absolute residual scaled to a standard deviation for normal errors:

        - s = Median(abs(e_t)) / 0.6745

        Each observation gets a weight $$w_t$$ from Huber's psi function of its scaled residual $$u_t$$, which leaves
        residuals within 1.345 scales untouched and caps larger ones at that bound:

        - u_t = e_t / s
        - psi(u_t) = u_t if abs(u_t) <= 1.345
        - psi(u_t) = 1.345 * sign(u_t) if abs(u_t) > 1.345
        - w_t = psi(u_t) / u_t

        The coefficients are the weighted least squares fit with the weights in the diagonal matrix W, with y the
        dependent series and X the independent series plus a constant column, repeated from the OLS fit until the sum of
        the Huber losses of the scaled residuals stops changing:

        - hat(beta) = (X' * W * X)^(-1) * X' * W * y

        The covariance is Huber's (1981) first covariance, with k coefficients, n observations and $$psi_d$$ the
        derivative of $$psi$$, and every coefficient's z-statistic divides it by its standard error:

        - K = 1 + (k / n) * var(psi_d(u)) / mean(psi_d(u))^2
        - cov(hat(beta)) = K^2 * s^2 * (sum(t=1..n, psi(u_t)^2) / (n - k)) / (sum(t=1..n, psi_d(u_t)) / n)^2 * (X' *
          X)^(-1)
        - z = hat(beta_j) / SE(hat(beta_j))

        The z-statistics have p-values from the standard normal distribution. The bound of 1.345 keeps 95% of the
        efficiency of least squares when the errors are normal. Huber's weights never reach zero, so an extreme outlier
        keeps some pull, and like every M-estimator it does not protect against an extreme value of an independent
        ticker (a leverage point).

        Read the Huber coefficients against the Ordinary Least Squares ones: where they differ, a few large residuals
        pull the least squares fit, and the Huber fit shows the slope that the bulk of the observations supports. The
        z-statistics are the usual ones for a robust fit, so a coefficient can be significant in one fit and not in the
        other, which says more about the outliers than about the relation.

        The Tukey Bisquare M-Estimator of Beaton and Tukey (1974) is a robust regression whose weights fall smoothly to
        zero:
        an observation whose residual lies beyond about 4.7 standard deviations is ignored entirely.

        The formula for the Tukey Bisquare M-Estimator starts from the residuals $$e_t$$ of the current fit and their
        robust scale s, the median absolute residual scaled to a standard deviation for normal errors:

        - s = Median(abs(e_t)) / 0.6745

        Each observation gets a weight $$w_t$$ from Tukey's bisquare $$psi$$ function of its scaled residual $$u_t$$,
        which shrinks residuals more the larger they are and sets those beyond 4.685 scales to zero:

        - u_t = e_t / s
        - psi(u_t) = u_t * (1 - (u_t / 4.685)^2)^2 if abs(u_t) <= 4.685
        - psi(u_t) = 0 if abs(u_t) > 4.685
        - w_t = psi(u_t) / u_t

        The coefficients are the weighted least squares fit with the weights in the diagonal matrix W, with y the
        dependent series and X the independent series plus a constant column, repeated from the OLS fit until the sum of
        the bisquare losses of the scaled residuals stops changing:

        - hat(beta) = (X' * W * X)^(-1) * X' * W * y

        The covariance is Huber's (1981) first covariance, with k coefficients, n observations and $$psi_d$$ the
        derivative of $$psi$$, and every coefficient's z-statistic divides it by its standard error:

        - K = 1 + (k / n) * var(psi_d(u)) / mean(psi_d(u))^2
        - cov(hat(beta)) = K^2 * s^2 * (sum(t=1..n, psi(u_t)^2) / (n - k)) / (sum(t=1..n, psi_d(u_t)) / n)^2 * (X' *
          X)^(-1)
        - z = hat(beta_j) / SE(hat(beta_j))

        The z-statistics have p-values from the standard normal distribution. The bound of 4.685 keeps 95% of the
        efficiency of least squares when the errors are normal. Ignoring the largest residuals makes it the most
        resistant to outliers of these estimators, but its loss is not convex, so the fit depends on its start and can
        settle on another solution when the data are far from a straight line.

        For more information about the methods, see the following papers:

        - Ordinary Least Squares: White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator and a
        Direct Test for Heteroskedasticity." Econometrica, 48(4), 817-838.
        - Ordinary Least Squares: MacKinnon, J.G. and White, H. (1985). "Some Heteroskedasticity-Consistent Covariance
        Matrix Estimators with Improved Finite Sample Properties." Journal of Econometrics, 29(3), 305-325.
        - Ordinary Least Squares: Newey, W.K. & West, K.D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity
        and Autocorrelation Consistent Covariance Matrix." Econometrica, 55(3), 703-708.
        - Huber M-Estimator: Huber, P.J. (1964). "Robust Estimation of a Location Parameter." Annals of Mathematical
        Statistics, 35(1), 73-101.
        - Tukey Bisquare M-Estimator: Beaton, A.E. and Tukey, J.W. (1974). "The Fitting of Power Series, Meaning
        Polynomials, Illustrated on Band-Spectroscopic Data." Technometrics, 16(2), 147-185.
        - Huber M-Estimator, Tukey Bisquare M-Estimator: Huber, P.J. (1981). "Robust Statistics." Wiley, section 7.6.

        Also known as:
        - Ordinary Least Squares: OLS, least squares regression
        - Huber M-Estimator: Huber regression, M-estimation
        - Tukey Bisquare M-Estimator: Tukey bisquare regression, Tukey biweight, biweight regression

        Referenced against:
        - statsmodels, OLS (Ordinary Least Squares): https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
        - statsmodels, RLM (Huber M-Estimator, Tukey Bisquare M-Estimator): https://www.statsmodels.org/stable/generated/statsmodels.robust.robust_linear_model.RLM.html

        Args:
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
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            cov_type (str, optional): Which covariance estimator to use for the standard errors.
            Options are: "nonrobust" (classical, assumes homoskedastic errors), "HC0", "HC1",
            "HC2", "HC3" (heteroskedasticity-robust), "cluster" (cluster-robust, requires
            `clusters`), "HAC" (Newey-West, heteroskedasticity-and-autocorrelation-consistent,
            uses `lags`).
            Use `get_heteroskedasticity_test` to check for heteroskedasticity and
            `get_ljung_box_test` to check for autocorrelation first. Defaults to "nonrobust".
            clusters (pd.Series | None, optional): The cluster label for each observation
            (e.g. a coarser time bucket derived from the return index, to correct for
            within-period correlation), required when `cov_type="cluster"`. Aligned to the
            regression's own index before use, so it may be indexed by the full period
            index even though the regression drops periods with missing data. Defaults
            to None.
            lags (int | None, optional): The maximum lag to include when estimating the
            HAC (Newey-West) covariance matrix, only used when `cov_type="HAC"`. Defaults to
            None, meaning the Newey & West (1994) rule of thumb `floor(4 * (n / 100)^(2/9))`
            with `n` the number of observations.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The estimator. Options are: "ols" (Ordinary Least Squares, the
            least squares fit), "huber" (Huber M-Estimator, robust regression with Huber's weights),
            "bisquare" (Tukey Bisquare M-Estimator, robust regression with Tukey's bisquare weights). The
            robust regressions take the default cov_type only. Defaults to "ols".

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error, t-Statistic, P-Value),
            indexed by regressor name.

        Notes:
        - The dependent series y is the `column` (Return by default) of `dependent_ticker` and X the
          `column` of `independent_tickers`, plus a constant column when `add_constant` is True.
        - `cov_type` selects the covariance of the Ordinary Least Squares fit, and L is `lags` for HAC.
          The HAC covariance has no small-sample degrees-of-freedom correction (statsmodels' default), so
          its standard errors are slightly smaller than those of software that scales them by n / (n - k).
        - The robust regressions iterate until the sum of the losses changes by less than 1e-8, and their
          z-statistics are reported in the t-Statistic column.
        - `get_heteroskedasticity_test` checks for heteroskedasticity and `get_ljung_box_test` for
          autocorrelation of the residuals.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # XOM (the first ticker) is dependent; USO and the Benchmark are independent.
        # dependent_ticker and independent_tickers choose others, cov_type='HC1' gives
        # heteroskedasticity-robust and cov_type='HAC' (with lags) Newey-West standard errors.
        toolkit.econometrics.get_ols(include_benchmark=True)
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |        0.0005 |           0.0004 |        1.5073 |     0.132 |
        | USO       |        0.4877 |           0.0172 |       28.4182 |     0     |
        | Benchmark |        0.3659 |           0.0333 |       10.9953 |     0     |
        """
        check_option("method", method, ("ols", "huber", "bisquare"))
        if method != "ols" and (cov_type != "nonrobust" or clusters is not None):
            raise InvalidArgumentError(
                "The robust regressions have their own covariance; leave cov_type at "
                "'nonrobust' and clusters at None."
            )

        dependent_given = dependent_ticker is not None
        period = period if period else "daily"
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )
        # Without a dependent ticker the first series is explained by the others, which is
        # named with the sample so a regression of several series is never read the wrong way.
        if not dependent_given and not returns.empty:
            logger.warning(
                "dependent_ticker was not given, so %s is regressed on %s over %d observations "
                "from %s to %s.",
                dependent_ticker,
                ", ".join(independent_tickers),
                len(returns),
                returns.index[0],
                returns.index[-1],
                extra=QUALIFIES_ANSWER,
            )

        # Positionally aligned by the fit, so it has to be reindexed onto the regression's own index first -- `returns` has already dropped any period with missing data, which a caller-supplied cluster label will not have.  # noqa: E501
        aligned_clusters = (
            clusters.reindex(returns.index) if clusters is not None else None
        )

        if method != "ols":
            return apply_rounding(
                regression_model.regression_summary_table(
                    regression_model.get_robust_regression(
                        returns[dependent_ticker],
                        returns[independent_tickers],
                        add_constant=add_constant,
                        method=method,
                    )
                ),
                rounding if rounding is not None else self._rounding,
            )

        result = regression_model.get_ols(
            returns[dependent_ticker],
            returns[independent_tickers],
            add_constant=add_constant,
            cov_type=cov_type,
            clusters=aligned_clusters,
            lags=lags,
        )

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_wls(
        self,
        weights: pd.Series | str = "feasible",
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        cov_type: str = "nonrobust",
        clusters: pd.Series | None = None,
        lags: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Weighted Least Squares (WLS) regression: OLS of the dependent ticker on the
        independent tickers that gives noisier periods less weight.

        Weighted Least Squares (WLS) is a regression that gives every observation its own weight. When the error
        variance differs across observations (heteroskedasticity) with a known or estimable structure,
        $$var(e_i) = sigma^2 / w_i$$, ordinary least squares remains unbiased but is no longer the most efficient
        estimator. WLS
        restores efficiency by minimising the weighted sum of squared residuals, so noisier observations (low weight)
        count less than precise ones (high weight).

        One use is down-weighting periods of high volatility, so that a few turbulent periods do not dominate
        the estimated relationship. By default the weights are estimated from the regression itself with the feasible
        GLS procedure of Wooldridge (2016): the logarithm of the squared OLS residuals is regressed on the independent
        tickers, and each period's weight is one over the exponential of its fitted value, the inverse of its estimated
        error variance.

        The formula for the Weighted Least Squares regression is as follows:

        - hat(beta) = (X' * W * X)^(-1) * X' * W * y
        - cov(hat(beta)) = hat(sigma)^2 * (X' * W * X)^(-1)
        - hat(sigma)^2 = sum(t=1..n, w_t * e_t^2) / (n - k)
        - t = hat(beta_j) / SE(hat(beta_j))

        Where y is the dependent series, X the independent series plus a constant, W the diagonal matrix of the
        weights $$w_t$$, $$e_t$$ the residuals, n the number of observations and k the number of coefficients. This is the
        same as OLS of $$sqrt(w_t) * y_t$$ on $$sqrt(w_t) * x_t$$. With the non-robust covariance, the t-statistics have
        p-values from a Student-t distribution with $$n - k$$ degrees of freedom.

        With equal weights WLS reduces to OLS. A heteroskedasticity test shows whether heteroskedasticity is present
        before choosing WLS over OLS.

        For more information about the feasible weights, see the following book:

        - Wooldridge, J.M. (2016). "Introductory Econometrics: A Modern Approach", 6th
        edition, Section 8.4. Cengage Learning.

        Also known as: weighted regression, feasible WLS.

        Referenced against:
        - statsmodels, WLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.WLS.html

        Args:
            weights (pd.Series | str, optional): The (positive) weight of each observation,
            aligned to the same period index as the return data (e.g. `1 / rolling_variance`),
            or "feasible" to estimate them from the regression's own residuals with the
            feasible GLS procedure of Wooldridge (2016). Defaults to "feasible".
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
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            cov_type (str, optional): Which covariance estimator to use, applied to the weighted/
            transformed problem -- see `get_ols`'s `cov_type` for the full list of options.
            Defaults to "nonrobust".
            clusters (pd.Series | None, optional): The cluster label for each observation,
            required when `cov_type="cluster"`. Defaults to None.
            lags (int | None, optional): The maximum lag to include when estimating the
            HAC (Newey-West) covariance matrix, only used when `cov_type="HAC"`. Defaults to
            None, meaning the Newey & West (1994) rule of thumb (see `get_ols`).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error, t-Statistic, P-Value),
            indexed by regressor name.

        Notes:
        - y is the dependent ticker's column (Return by default) and X the independent tickers' column plus a
          constant, on the dates where the returns and the weights all have data.
        - The covariance is the non-robust one by default. The robust estimators have p-values from the standard
          normal distribution, and HAC is the Newey-West estimator without a small-sample correction.
        - Related measures: `get_heteroskedasticity_test`, `get_ols`, `get_gls`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # AAPL (the first ticker) is dependent, MSFT is independent; the weights are estimated
        toolkit.econometrics.get_wls(period="weekly")
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |        0.0012 |           0.0019 |        0.6252 |    0.5324 |
        | MSFT      |        0.636  |           0.0597 |       10.6573 |    0      |
        """
        period = period if period else "daily"
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        estimate_weights = isinstance(weights, str)
        if estimate_weights and weights != "feasible":
            raise InvalidArgumentError(
                f"weights must be a Series of weights or 'feasible', received '{weights}'."
            )

        to_align = [returns[dependent_ticker], returns[independent_tickers]]
        if not estimate_weights:
            to_align.append(weights.rename("__weights__"))
        if clusters is not None:
            to_align.append(clusters.rename("__clusters__"))

        aligned = pd.concat(to_align, axis=1, join="inner").dropna()
        aligned_clusters = aligned.pop("__clusters__") if clusters is not None else None
        # Estimated weights come from the same observations as the regression they weight.
        aligned_weights = (
            regression_model.get_feasible_weights(
                aligned.iloc[:, 0], aligned[independent_tickers], add_constant
            )
            if estimate_weights
            else aligned.pop("__weights__")
        )

        result = regression_model.get_wls(
            aligned.iloc[:, 0],
            aligned[independent_tickers],
            aligned_weights,
            add_constant=add_constant,
            cov_type=cov_type,
            clusters=aligned_clusters,
            lags=lags,
        )

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_gls(
        self,
        omega: pd.DataFrame | str = "ar1",
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Generalized Least Squares (GLS) regression: least squares of the dependent ticker
        on the independent tickers that accounts for errors that are correlated over time.

        Generalized Least Squares (GLS) is a regression that accounts for errors that are correlated with each other.
        It generalises weighted least squares to an arbitrary error covariance matrix, $$Var(e) = sigma^2 * Omega$$. Where
        weighted least squares only corrects for heteroskedasticity (a diagonal Omega), GLS also corrects for
        correlation between the errors of different observations, such as autocorrelation over time (a non-diagonal
        Omega). Aitken (1935) showed that under a correctly specified Omega it
        is the most efficient linear unbiased estimator.

        By default Omega is estimated from the regression itself as an AR(1) error structure, eₜ = ρ·eₜ₋₁ + uₜ: ρ is
        the slope of the OLS residuals on their own lag and Ωᵢⱼ = ρ^|i - j|, which makes this the Prais-Winsten
        estimator. Any other structure can be supplied.

        The formula for the Generalized Least Squares regression is as follows:

        - hat(beta) = (X' * Omega^(-1) * X)^(-1) * X' * Omega^(-1) * y
        - cov(hat(beta)) = hat(sigma)^2 * (X' * Omega^(-1) * X)^(-1)
        - hat(sigma)^2 = e' * Omega^(-1) * e / (n - k)

        Where y is the dependent series, X the independent series plus a constant (when a constant is added), e the
        residuals, n the number of observations and k the number of coefficients.

        Read the GLS coefficients as the same quantities as the Ordinary Least Squares ones: autocorrelated errors
        leave both estimators unbiased for the same coefficients, and what changes is their standard error. A
        Durbin-Watson test helps establish whether the residuals are autocorrelated in the first place. The AR(1)
        correction is estimated from the OLS residuals, so a large gap between the GLS and OLS coefficients means
        the correction moved the estimates, and the fit should be checked before either is trusted.

        For more information about the method, see the following paper:

        - Aitken, A.C. (1935). "On Least Squares and Linear Combinations of Observations."
        Proceedings of the Royal Society of Edinburgh, 55, 42-48.
        - Prais, S.J. and Winsten, C.B. (1954). "Trend Estimators and Serial Correlation."
        Cowles Commission Discussion Paper No. 383.

        Also known as: GLS, Prais-Winsten.

        Referenced against:
        - statsmodels, GLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.GLS.html

        Args:
            omega (pd.DataFrame | str, optional): The (symmetric, positive-definite) error
            covariance structure, up to a scalar, shape `(n, n)`, or "ar1" to estimate an
            AR(1) structure from the regression's own residuals (Prais-Winsten). Defaults
            to "ar1".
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
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error, t-Statistic, P-Value),
            indexed by regressor name.

        Notes:
        - y is the dependent ticker's column (Return by default) and X the independent tickers' column, plus a
          constant when one is added. A covariance structure other than the AR(1) is passed as omega.
        - Related measures: `get_durbin_watson_test`, `get_wls`, `get_ols`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # AAPL (the first ticker) is dependent, MSFT is independent; Omega is estimated (AR(1))
        toolkit.econometrics.get_gls(period="weekly")
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |        0.0012 |           0.0017 |        0.7273 |    0.4677 |
        | MSFT      |        0.6313 |           0.0576 |       10.9572 |    0      |
        """
        period = period if period else "daily"
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        if isinstance(omega, str):
            if omega != "ar1":
                raise InvalidArgumentError(
                    f"omega must be a DataFrame or 'ar1', received '{omega}'."
                )
            omega_values = regression_model.get_ar1_covariance(
                returns[dependent_ticker], returns[independent_tickers], add_constant
            )
        else:
            omega_values = omega.to_numpy()

        result = regression_model.get_gls(
            returns[dependent_ticker],
            returns[independent_tickers],
            omega_values,
            add_constant=add_constant,
        )

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_binary_choice_regression(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        method: Literal["logit", "probit"] = "logit",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a binary choice regression: how the probability that the dependent ticker's return is
        positive depends on the independent tickers, with the Logistic or the Probit Regression.

        A binary choice regression explains an outcome that is either 1 or 0, here whether the dependent ticker's return
        is positive, with one or more other series. A linear regression on such an outcome can predict probabilities below
        0 or above 1; a binary choice model passes the linear combination of the independent tickers through a
        distribution function, which maps any value onto the range from 0 to 1. A binary choice model is fitted by maximum
        likelihood. It answers whether an asset tends to be up when the others move a certain way, rather than by how
        much, which is what a linear regression estimates. The coefficients are per unit of the independent ticker's
        return, and a unit is a return of 100%. With returns of the same period as regressors the model describes
        co-movement and predicts nothing; a forecast needs regressors known in advance, such as the returns of the
        previous period.

        The Logit Model, introduced by Berkson (1944), uses the logistic function as its link: the log-odds of a
        positive return, $$ln(p / (1 - p))$$ for a probability p, are linear in the independent tickers.

        The formula for the Logit Model first turns the dependent ticker's return $$r_t$$ into the binary outcome $$y_t$$:

        - y_t = 1 if r_t > 0
        - y_t = 0 if r_t <= 0

        The probability $$p_t$$ that $$y_t$$ is 1 is the logistic function of the independent tickers $$x_t$$ (plus a
        constant) times the coefficients beta:

        - p_t = 1 / (1 + exp(-x_t' * beta))

        The coefficients maximize the log-likelihood of the observed outcomes:

        - hat(beta) = argmax(sum(y_t * ln(p_t) + (1 - y_t) * ln(1 - p_t)))

        McFadden's Pseudo $$R^2$$ compares the log-likelihood of the fit, $$ln(L(hat(beta)))$$, with that of a model with
        a constant only, $$ln(L_0)$$:

        - Pseudo R^2 = 1 - ln(L(hat(beta))) / ln(L_0)

        The coefficients are changes in the log-odds: a one-unit increase in an independent ticker changes the log-odds
        of a positive return by its coefficient, holding the others fixed, so a positive coefficient means a higher
        probability of a positive return. A Logit coefficient of 90 on the benchmark means the log-odds of an up period
        rise by about 0.9 for every 1% the benchmark moves. A p-value below the chosen significance level (such as 0.05)
        means the coefficient differs from zero. The Pseudo $$R^2$$ is not on the scale of the $$R^2$$ of a linear
        regression.

        The Probit Model, introduced by Bliss (1934), uses the standard normal distribution function as its link: the
        outcome is 1 when a latent normal variable, linear in the independent tickers, is positive.

        The formula for the Probit Model first turns the dependent ticker's return $$r_t$$ into the binary outcome
        $$y_t$$:

        - y_t = 1 if r_t > 0
        - y_t = 0 if r_t <= 0

        The probability $$p_t$$ that $$y_t$$ is 1 is the standard normal distribution function $$Phi$$ of the independent
        tickers $$x_t$$ (plus a constant) times the coefficients beta:

        - p_t = Phi(x_t' * beta)

        The coefficients maximize the log-likelihood of the observed outcomes:

        - hat(beta) = argmax(sum(y_t * ln(p_t) + (1 - y_t) * ln(1 - p_t)))

        McFadden's Pseudo $$R^2$$ compares the log-likelihood of the fit, $$ln(L(hat(beta)))$$, with that of a model with
        a constant only, $$ln(L_0)$$:

        - Pseudo R^2 = 1 - ln(L(hat(beta))) / ln(L_0)

        A positive coefficient means a higher probability of a positive return, but its size is a shift of the latent
        normal variable, not a change in the log-odds, $$ln(p / (1 - p))$$ for a probability p, that a Logit coefficient
        measures. A p-value below the chosen significance level (such as 0.05) means the coefficient differs from zero.
        The logistic and the standard normal distribution functions have a similar shape, so the Probit and Logit Model
        give similar fitted probabilities and their coefficients differ mainly in scale (the logistic distribution has a
        standard deviation of $$pi / sqrt(3)$$, about 1.8). The Probit Model underlies two-step estimators such as the
        selection correction of Heckman (1979).

        For more information about the methods, see the following papers:

        - Logit Model: Berkson, J. (1944). "Application of the Logistic Function to Bio-Assay." Journal of the American
        Statistical Association, 39(227), 357-365.
        - Probit Model: Bliss, C.I. (1934). "The Method of Probits." Science, 79(2037), 38-39.
        - Probit Model: Heckman, J.J. (1979). "Sample Selection Bias as a Specification Error." Econometrica, 47(1),
        153-161.

        Also known as:
        - Logit Model: logistic regression, logit regression, binary response model
        - Probit Model: probit regression, binary response model

        Args:
            dependent_ticker (str | None, optional): The dependent asset (whose
            up/down direction is predicted). Defaults to None, meaning the Toolkit
            instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to derive returns from. Defaults to
            "Return".
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            method (str, optional): The link function. Options are: "logit" (Logit Model, the logistic
            function), "probit" (Probit Model, the standard normal distribution function). Defaults to
            "logit".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error, z-Statistic, P-Value),
            indexed by regressor name.

        Notes:
        - The dependent variable is derived as `1` if the dependent ticker's return in the given
        period is positive, `0` otherwise -- this method predicts the *direction*, not the
        magnitude, of the dependent asset's return.
        - The return $$r_t$$ is the `column` (Return by default) of `dependent_ticker` and $$x_t$$ the `column` of
          `independent_tickers`, plus a constant when `add_constant` is True. The coefficients are solved by
          Newton-Raphson (statsmodels Logit and Probit).
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        # AAPL (the first ticker) is dependent; the Benchmark is independent
        toolkit.econometrics.get_binary_choice_regression(include_benchmark=True)
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   z-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |       -0.0273 |           0.15   |       -0.1819 |    0.8556 |
        | Benchmark |      164.812  |          25.4105 |        6.486  |    0      |
        """
        check_option("method", method, ("logit", "probit"))

        period = period if period else "daily"
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        direction = (returns[dependent_ticker] > 0).astype(float)

        model = (
            regression_model.get_probit_regression
            if method == "probit"
            else regression_model.get_logistic_regression
        )
        result = model(
            direction, returns[independent_tickers], add_constant=add_constant
        )

        return apply_rounding(
            regression_model.binary_regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_quantile_regression(
        self,
        dependent_ticker: str | None = None,
        independent_tickers: str | list[str] | None = None,
        include_benchmark: bool = False,
        tau: float = 0.5,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        n_bootstrap: int = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Quantile Regression: how a quantile of the dependent ticker, such as its worst 5% of
        returns, depends on the independent tickers.

        Quantile Regression (Koenker and Bassett, 1978) estimates how a chosen quantile of the dependent series, such
        as its worst 5% of returns, depends on the independent series, where ordinary least squares estimates how its
        average (conditional mean) does. It minimises an asymmetric ("pinball") loss that is smallest at the
        conditional tau-quantile.

        At the median (a quantile of 0.5) this is the median regression, which is far less sensitive to outliers than
        OLS. Fitting at several quantiles (for example 0.05, 0.5 and 0.95) shows how the whole distribution of returns
        responds to the independent tickers, for example whether an asset's sensitivity to the market is larger in
        sell-offs (low quantiles) than in normal periods, which is directly relevant for downside risk.

        The formula for the Quantile Regression is as follows:

        - hat(beta_tau) = argmin(sum(t=1..n, tau * max(u_t, 0) + (1 - tau) * max(-u_t, 0)))
        - u_t = y_t - x_t' * beta

        Where $$tau$$ is the quantile, $$y_t$$ the dependent series, $$x_t$$ the independent series plus a constant (when
        a constant is added), $$beta$$ the coefficients and $$u_t$$ the residuals over n observations.

        Comparing the coefficients at a low quantile with those at the median, or with the OLS betas, shows whether
        the sensitivity to the market rises in sell-offs. Read the significance of a coefficient from its standard error:
        one more than about two standard errors from zero is significant at the 5% level.

        For more information about the method, see the following paper:

        - Koenker, R., & Bassett, G. (1978). "Regression Quantiles." Econometrica, 46(1),
        33-50.

        Also known as: QR.

        Args:
            dependent_ticker (str | None, optional): The dependent (predicted) asset.
            Defaults to None, meaning the Toolkit instance's first ticker.
            independent_tickers (str | list[str] | None, optional): The independent
            (predictor) asset(s). Defaults to None, meaning every other ticker in
            the Toolkit instance besides `dependent_ticker`.
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default independent ticker(s) (has no effect when independent_tickers is given
            explicitly). Defaults to False.
            tau (float, optional): The quantile to fit, in (0, 1). Defaults to 0.5 (the median).
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            n_bootstrap (int, optional): The number of bootstrap resamples used for coefficient
            standard errors, overriding `statsmodels`' default analytic (kernel density-based)
            standard errors. Defaults to 0 (use the analytic standard errors).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error), indexed by regressor name.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - $$tau$$ is 0.5 by default, y is the dependent ticker's column (Return by default) and X the independent tickers'
          column.
        - The standard errors come from statsmodels' kernel sandwich estimator (Epanechnikov kernel, Hall-Sheather
          bandwidth), or, with bootstrap replicates, are the standard deviation (with $$n - 1$$ in the denominator) of
          $$hat(beta_tau)$$ over the B resampled-pairs fits.
        - Related measures: `get_ols`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BAC", "KRE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # BAC (the first ticker) is dependent; KRE and the Benchmark are independent.
        # tau=0.05 describes how the worst 5% of days respond.
        toolkit.econometrics.get_quantile_regression(include_benchmark=True, tau=0.05)
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |
        |:----------|--------------:|-----------------:|
        | Intercept |       -0.0146 |           0.0006 |
        | KRE       |        0.5291 |           0.0485 |
        | Benchmark |        0.3949 |           0.1133 |
        """
        period = period if period else "daily"
        dependent_ticker, independent_tickers = self._resolve_dependent_independent(
            dependent_ticker=dependent_ticker,
            independent_tickers=independent_tickers,
            include_benchmark=include_benchmark,
        )
        returns = self._get_series_column(
            period, column, [dependent_ticker, *independent_tickers]
        )

        result = regression_model.get_quantile_regression(
            returns[dependent_ticker],
            returns[independent_tickers],
            tau=tau,
            add_constant=add_constant,
            n_bootstrap=n_bootstrap,
        )

        return apply_rounding(
            regression_model.quantile_regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_fama_macbeth_regression(
        self,
        factor_tickers: str | list[str] | None = None,
        asset_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Fama-MacBeth (1973) two-pass cross-sectional regression: the risk premium of every
        factor ticker, and whether it is priced across the asset tickers.

        The Fama-MacBeth (1973) regression estimates the risk premium of a factor: how much investors are paid per
        unit of exposure to it, and whether it is priced across a cross-section of test assets. It runs in two passes.
        The time-series pass regresses each asset's returns on the factors to estimate its factor loadings (betas).
        The cross-sectional pass then regresses every period's returns of all assets on those betas, which gives one
        estimate of each factor's risk premium per period.

        The risk premium is the average of the per-period estimates, and its standard error comes from how much those
        estimates vary over time, which accounts for correlation between the assets' residuals without having to
        model it.

        The formula for the Fama-MacBeth regression is as follows:

        - R_{i,t} = alpha_i + beta_i' * F_t + e_{i,t}
        - R_{i,t} = gamma_{0,t} + gamma_t' * beta_i + u_{i,t}
        - hat(gamma) = mean(gamma_t)
        - SE(hat(gamma)) = std(gamma_t) / sqrt(T)
        - t = hat(gamma) / SE(hat(gamma))

        Where $$R_{i,t}$$ is the return of asset i in period t and $$F_t$$ the factors. The first pass runs for each asset
        i over the full sample, the second for each period t ($$gamma_{0,t}$$ only when a constant is added). The risk
        premium $$hat(gamma)$$ and its standard error (with $$n - 1$$ in the denominator) are taken over the T periods,
        with p-values from a Student-t distribution with $$T - 1$$ degrees of freedom.

        A significant positive premium means investors are compensated for exposure to the factor. The returns are not
        in excess of the risk-free rate, so the intercept is the return of a zero-beta asset, which should be close to
        the risk-free rate if the factors price the assets. The first-pass betas are estimates, which makes the
        second-pass standard errors too small; the Shanken (1992) correction, not applied here, widens them.

        For more information about the method, see the following papers:

        - Fama, E.F. & MacBeth, J.D. (1973). "Risk, Return, and Equilibrium: Empirical Tests."
        Journal of Political Economy, 81(3), 607-636.
        - Shanken, J. (1992). "On the Estimation of Beta-Pricing Models." Review of Financial
        Studies, 5(1), 1-33.
        - Cochrane, J.H. (2005). "Asset Pricing." Princeton University Press, Chapter 12.

        Also known as: two-pass regression, Fama-MacBeth procedure.

        Args:
            factor_tickers (str | list[str] | None, optional): The ticker(s) whose
            returns are used as the risk factor(s) (e.g. "Benchmark" for a
            single-factor/CAPM-style test). Defaults to None, meaning `["Benchmark"]`.
            asset_tickers (str | list[str] | None, optional): The ticker(s) forming the
            cross-section of test assets. Defaults to None, meaning every Toolkit
            ticker (including "Benchmark") not already used as a factor.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to regress on. Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept in the
            second-pass cross-sectional regression. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Risk Premium, Standard Error, t-Statistic,
            P-Value), indexed by factor name (plus "Intercept" if present).

        Notes:
        - The cross-sectional second pass needs strictly more assets than factors
        (plus an intercept, when a constant is added) to be identified -- with only a
        couple of Toolkit tickers loaded, either leave out the constant or (better)
        construct the Toolkit with many tickers, since Fama-MacBeth is fundamentally a
        many-asset cross-sectional technique, not a limitation of this method's implementation.
        - The asset tickers are the cross-section of test assets and the factor tickers the risk factors, with R the
          asset tickers' column (Return by default) and F the factor tickers' column (the Benchmark by default).
        - The first pass uses a single full-sample set of betas (the textbook variant), not the original
          rolling-window betas.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "KO", "WMT", "CAT", "NEE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # The Benchmark (the default factor) is the single risk factor and the ten
        # stocks are the test assets.
        toolkit.econometrics.get_fama_macbeth_regression(period="monthly")
        ```

        Which returns:

        |           |   Risk Premium |   Standard Error |   t-Statistic |   P-Value |
        |:----------|---------------:|-----------------:|--------------:|----------:|
        | Intercept |         0.0066 |           0.0058 |        1.1514 |    0.2543 |
        | Benchmark |         0.0101 |           0.008  |        1.2661 |    0.2105 |
        """
        period = period if period else "daily"
        factor_tickers = (
            [factor_tickers]
            if isinstance(factor_tickers, str)
            else (
                list(factor_tickers)
                if factor_tickers is not None
                else [BENCHMARK_TICKER]
            )
        )

        if asset_tickers is None:
            asset_tickers = [
                ticker
                for ticker in self._get_tickers(include_benchmark=True)
                if ticker not in factor_tickers
            ]
        else:
            asset_tickers = (
                [asset_tickers]
                if isinstance(asset_tickers, str)
                else list(asset_tickers)
            )

        returns = self._get_series_column(
            period, column, [*asset_tickers, *factor_tickers]
        )

        result = fama_macbeth_model.get_fama_macbeth_regression(
            returns[asset_tickers],
            returns[factor_tickers],
            add_constant=add_constant,
        )

        return apply_rounding(
            fama_macbeth_model.fama_macbeth_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    def _get_panel_data(
        self,
        independent_tickers: str | list[str] | None,
        independent_column: str | None,
        dependent_tickers: str | list[str] | None,
        period: str | None,
        column: str,
        include_benchmark: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """
        Shared input-shaping step for `get_fixed_effects`/`get_random_effects`/
        `get_hausman_test`: unlike every other regression method in this module
        (which pairs one dependent ticker with one or more independent tickers,
        all on equal footing), panel data methods need a genuine entity dimension
        that a handful of single ticker return series don't have on their own.

        This module treats `dependent_tickers` (defaulting to every ticker in the
        `Toolkit` instance, without "Benchmark" unless `include_benchmark` is True, minus
        `independent_tickers` if given) as the panel of ENTITIES -- e.g. a panel of stocks -- and supports
        two, mutually exclusive ways of building the regressor `x`:

        - `independent_tickers`: a COMMON, time-varying factor (or factors),
        broadcast identically to every entity at each point in time -- e.g. a
        market benchmark, mirroring a Fama-French-style factor regression.
        - `independent_column`: a PER-ENTITY regressor -- each entity's own value
        of a different historical data column (e.g. `"Volume"` explaining
        `"Return"`), rather than an external, shared series.

        Both describe "does X explain Y across a panel of stocks, controlling for
        stock fixed effects," but they are not interchangeable for every estimator
        here: `independent_tickers` carries no BETWEEN-entity variation once
        broadcast to every entity over the same dates (this `Toolkit`'s historical
        data is always aligned onto a common calendar across tickers), which makes
        Random Effects'/the Hausman test's between-entity regression step exactly
        rank-deficient (the entity-mean of a broadcast series is identical for
        every entity, perfectly collinear with the intercept). `independent_column`
        does not have this problem, since different entities genuinely have
        different average Volume (or whichever column), and so is the more
        reliable choice for `get_random_effects`/`get_hausman_test`, while
        `independent_tickers` remains natural (and works for every estimator here,
        including these two, granted enough cross-entity variation) for
        `get_fixed_effects`'s canonical Fama-French-style use case.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame, list[str]]: `y` shaped entity (ticker)
            x time (a wide `pd.DataFrame`, accepted as-is by
            `panel_data_model.get_fixed_effects`/`get_random_effects`), `x` in the
            same shape (single regressor) or `(entity, time)`-MultiIndexed (multiple
            `independent_tickers`), and the resolved list of dependent (entity)
            tickers.

        Raises:
            ValueError: If both or neither of `independent_tickers`/
            `independent_column` are given, the period is invalid, or no dependent
            (entity) tickers remain.
        """
        if independent_tickers is not None and independent_column is not None:
            raise InvalidArgumentError(
                "Provide exactly one of independent_tickers (a common factor "
                "broadcast to every entity) or independent_column (a per-entity "
                "regressor taken from each dependent ticker's own data)."
            )
        if independent_tickers is None and independent_column is None:
            raise InvalidArgumentError(
                "Random Effects and the Hausman test need a regressor that differs between the "
                "tickers, so they have no default: a common factor such as the Benchmark is the "
                "same for every ticker and leaves the between-ticker regression without a slope. "
                "Please pass independent_column (each ticker's own column, such as 'Volume') or "
                "independent_tickers."
            )

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        columns = list(
            self._historical_data[period].columns.get_level_values(0).unique()
        )
        check_option("column", column, columns)
        if independent_column is not None:
            check_option("independent_column", independent_column, columns)

        # The raw slice: panel methods need each entity's own NaN pattern on the full date index.
        prices = self._historical_data[period][column].loc[
            self._start_date : self._end_date
        ]

        if independent_tickers is not None:
            independent_tickers = (
                [independent_tickers]
                if isinstance(independent_tickers, str)
                else list(independent_tickers)
            )

            # The factor is read from the loaded data, so it has to be one of its tickers.
            missing = [ticker for ticker in independent_tickers if ticker not in prices]
            if missing:
                raise InvalidArgumentError(
                    f"independent_tickers {', '.join(missing)} are not among the loaded "
                    "tickers: add them to the tickers, or use 'Benchmark' for the "
                    "benchmark."
                )

            if dependent_tickers is None:
                dependent_tickers = [
                    ticker
                    for ticker in prices.columns
                    if ticker not in independent_tickers
                    and (include_benchmark or ticker != BENCHMARK_TICKER)
                ]
            else:
                dependent_tickers = (
                    [dependent_tickers]
                    if isinstance(dependent_tickers, str)
                    else list(dependent_tickers)
                )

            if not dependent_tickers:
                raise InvalidArgumentError(
                    "No dependent (entity) tickers remain after excluding "
                    "independent_tickers -- provide dependent_tickers explicitly."
                )

            y_panel = prices[dependent_tickers].T
            factor_values = prices[independent_tickers]
            x_panel = pd.concat(
                {entity: factor_values for entity in dependent_tickers},
                names=["entity", "time"],
            )
        else:
            if dependent_tickers is None:
                dependent_tickers = [
                    ticker
                    for ticker in prices.columns
                    if include_benchmark or ticker != BENCHMARK_TICKER
                ]
            else:
                dependent_tickers = (
                    [dependent_tickers]
                    if isinstance(dependent_tickers, str)
                    else list(dependent_tickers)
                )

            if not dependent_tickers:
                raise InvalidArgumentError(
                    "No dependent (entity) tickers -- provide dependent_tickers "
                    "explicitly."
                )

            independent_prices = self._historical_data[period][independent_column].loc[
                self._start_date : self._end_date
            ]

            y_panel = prices[dependent_tickers].T
            x_series = independent_prices[dependent_tickers].T.stack()
            x_series.name = independent_column
            x_panel = x_series.to_frame()

        return y_panel, x_panel, dependent_tickers

    @handle_errors
    def get_fixed_effects(
        self,
        independent_tickers: str | list[str] | None = None,
        independent_column: str | None = None,
        dependent_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        entity_effects: bool = True,
        time_effects: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Fixed Effects ("within") estimator: how a panel of dependent tickers moves with a
        regressor within every ticker, after removing what is specific to each ticker or date.

        The Fixed Effects ("within") estimator fits a regression on a panel: many entities, such as every stock in the
        Toolkit, observed over time. It removes any purely entity-specific, time-invariant characteristic, such as a
        stock's typical risk premium, by demeaning every variable by its entity's mean before estimating the
        coefficients. What remains is how each entity moves with the regressor within its own history. Two-way fixed
        effects also remove what is specific to each date.

        The regressor is either a common factor applied identically to every entity at each date, such as a market
        benchmark, mirroring a Fama-French-style factor regression, or a regressor per entity: each entity's own value
        of a different historical data column, such as whether the volume explains the return across the panel.

        The formula for the Fixed Effects estimator is as follows:

        - Y_{i,t} = y_{i,t} - bar(y_i)
        - X_{i,t} = x_{i,t} - bar(x_i)
        - hat(beta_FE) = (X' * X)^(-1) * X' * Y
        - alpha_i = bar(y_i) - bar(x_i)' * hat(beta_FE)
        - lambda_t = mean(y_{i,t} - x_{i,t}' * hat(beta_FE))

        Where $$y_{i,t}$$ and $$x_{i,t}$$ are the dependent series and the regressor of entity i on date t, and
        $$bar(y_i)$$ and $$bar(x_i)$$ their means over the dates of entity i (entity effects); time effects also remove
        each date's mean. The estimate has no separate constant. $$alpha_i$$ is the Entity Effect and $$lambda_t$$ the
        Time Effect, the mean over the entities of date t. Without a regressor given, the common factor is the Benchmark's
        column, so the slope is a beta shared by every ticker of the panel.

        $$hat(beta_FE)$$ is identified only by how each ticker moves around its own average, so it answers a within-ticker
        question (when this ticker's volume is above its usual level, is its return higher too?) rather than a
        cross-sectional one (do tickers with a high volume earn more?). The Entity Effects are each ticker's average
        level once the regressor is accounted for; with returns as the dependent series they read as the average
        return per period that the regressor does not explain, much like the alpha of a regression of one ticker.
        Mundlak (1978) showed that the Fixed Effects estimate is what Random Effects gives once the entity means of
        the regressors are added as controls. Fixed Effects therefore stays consistent when the entity effects are
        related to the regressor, which Random Effects does not, at the price of a larger standard error; the Hausman
        test weighs the two.

        The demeaning has its costs. Anything constant within a ticker, such as its sector, country or listing, is
        absorbed by the entity effects and cannot be estimated, and a regressor that hardly varies within the tickers
        leaves the slope resting on little variation, with a wide standard error. The standard errors are the
        unadjusted ones, which treat every observation as independent. Tickers observed on the same dates share the
        same news, so their errors are correlated across the panel, and a ticker's errors can be correlated over time;
        Petersen (2009) shows that standard errors that ignore either correlation are biased downwards in finance
        panels, so the t-statistic tends to overstate the significance. Time effects absorb the part of that common
        news that hits every ticker alike.

        Also known as: within estimator, FE, least squares dummy variable (LSDV) estimator.

        For more information, see the following sources:

        - Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data." Econometrica,
          46(1), 69-85.
        - Petersen, M.A. (2009). "Estimating Standard Errors in Finance Panel Data Sets: Comparing
          Approaches." The Review of Financial Studies, 22(1), 435-480.
        - Wooldridge, J.M. (2010). "Econometric Analysis of Cross Section and Panel Data." MIT Press,
          2nd edition, chapter 10.

        Referenced against:
        - linearmodels, PanelOLS: https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.PanelOLS.html

        Args:
            independent_tickers (str | list[str] | None, optional): The factor
            ticker(s), whose `column` values are broadcast identically to every
            entity at each date. Mutually exclusive with `independent_column`. Defaults to None,
            which uses the Benchmark unless `independent_column` is given.
            independent_column (str | None, optional): A different historical data
            column, taken per-entity from each of `dependent_tickers`' own data, to
            use as the regressor. Mutually exclusive with `independent_tickers`. Defaults to None.
            dependent_tickers (str | list[str] | None, optional): The panel of
            entity tickers to explain. Defaults to None, meaning every ticker in
            the `Toolkit` instance (other than `independent_tickers`, if given).
            period (str, optional): The data frequency (daily, weekly, monthly,
            quarterly, or yearly). Defaults to "daily".
            column (str, optional): The dependent variable's historical data
            column. Defaults to "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            entities. Defaults to False.
            entity_effects (bool, optional): Whether to control for time-invariant
            entity-specific characteristics. Defaults to True.
            time_effects (bool, optional): Whether to control for entity-invariant,
            time-specific shocks. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error,
            t-Statistic, P-Value) for the regressor(s), indexed by name, with the
            recovered entity (and/or time) fixed-effect intercepts appended as
            additional rows (only the Coefficient column is populated for those).

        Raises:
            ValueError: If both `independent_tickers` and `independent_column` are
            given, or (see `panel_data_model.
            get_fixed_effects`) if there are not enough observations for the
            requested fixed effects, or the fixed effects absorb the regressor: the
            common factor of `independent_tickers` is identical for every entity at
            each date, so it cannot be combined with `time_effects=True`.

        Notes:
        - Requires linearmodels (`pip install financetoolkit[econometrics]`).
        - $$y_{i,t}$$ is each dependent ticker's column (Return by default). The common factor is given with
          `independent_tickers` and the per-entity regressor with `independent_column`; exactly one of the two is
          provided. Entity effects are on and time effects off by default.
        - The model is fitted with linearmodels' PanelOLS with the unadjusted covariance. The model function
          `panel_data_model.get_fixed_effects` explains the formula and its references in more depth.
        - Related measures: `get_random_effects`, `get_hausman_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "SHEL", "BP", "TTE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_fixed_effects(independent_tickers="Benchmark")
        ```

        Which returns:

        |                     |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:--------------------|--------------:|-----------------:|--------------:|----------:|
        | Benchmark           |        0.5798 |           0.0183 |       31.6869 |         0 |
        | Entity Effect: BP   |        0.0004 |                  |               |           |
        | Entity Effect: CVX  |        0.0004 |                  |               |           |
        | Entity Effect: SHEL |        0.0005 |                  |               |           |
        | Entity Effect: TTE  |        0.0004 |                  |               |           |
        | Entity Effect: XOM  |        0.0008 |                  |               |           |
        """
        # The market factor, as in the other regressions, unless a regressor is given.
        if independent_tickers is None and independent_column is None:
            independent_tickers = [BENCHMARK_TICKER]

        y_panel, x_panel, dependent_tickers = self._get_panel_data(
            independent_tickers,
            independent_column,
            dependent_tickers,
            period,
            column,
            include_benchmark=include_benchmark,
        )

        result = panel_data_model.get_fixed_effects(
            y_panel, x_panel, entity_effects=entity_effects, time_effects=time_effects
        )

        rounding = rounding if rounding is not None else self._rounding
        summary = regression_model.regression_summary_table(result["regression"])

        if result["entity_effects"] is not None:
            entity_rows = pd.DataFrame({"Coefficient": result["entity_effects"]})
            entity_rows.index = [
                f"Entity Effect: {entity}" for entity in entity_rows.index
            ]
            summary = pd.concat([summary, entity_rows])

        if result["time_effects"] is not None:
            time_rows = pd.DataFrame({"Coefficient": result["time_effects"]})
            time_rows.index = [f"Time Effect: {time}" for time in time_rows.index]
            summary = pd.concat([summary, time_rows])

        return apply_rounding(summary, rounding)

    @handle_errors
    def get_random_effects(
        self,
        independent_tickers: str | list[str] | None = None,
        independent_column: str | None = None,
        dependent_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Random Effects estimator: how a panel of dependent tickers moves with a regressor
        when every ticker's own effect is random and unrelated to it, by Swamy-Arora feasible
        Generalized Least Squares.

        The Random Effects estimator fits a regression on a panel of entities observed over time, treating every
        entity's own effect as random and unrelated to the regressor. Unlike Fixed Effects, it keeps and estimates a
        single, population-average intercept rather than one intercept per entity. It is more efficient than Fixed
        Effects if the entity effects are indeed uncorrelated with the regressors. The Swamy-Arora feasible
        Generalized Least Squares estimator only partly demeans every variable, by a share $$theta_i$$ that grows with the
        variance of the entity effects.

        The formula for the Random Effects estimator is as follows:

        - theta_i = 1 - sqrt(sigma_epsilon^2 / (sigma_epsilon^2 + T_i * sigma_u^2))
        - Y_{i,t} = y_{i,t} - theta_i * bar(y_i)
        - X_{i,t} = x_{i,t} - theta_i * bar(x_i)
        - Constant_i = 1 - theta_i
        - hat(beta_RE) = (X' * X)^(-1) * X' * Y

        Where $$sigma_epsilon^2$$ and $$sigma_u^2$$ are the Swamy-Arora estimates of the idiosyncratic and the entity
        variance components, $$y_{i,t}$$ and $$x_{i,t}$$ the dependent series and the regressor of entity i on date t, and
        $$bar(y_i)$$ and $$bar(x_i)$$ their means over its $$T_i$$ dates. The constant column becomes $$Constant_i$$, and
        $$hat(beta_RE)$$ is the OLS fit on the quasi-demeaned data.

        With $$theta_i$$ close to 0 the estimate approaches pooled OLS, with $$theta_i$$ close to 1 the Fixed Effects
        estimate. Random Effects uses both the variation within each ticker over time and the variation between the
        tickers' averages, which is where its smaller standard errors come from. The Intercept is the average level of
        the dependent series across the panel once the regressor is accounted for; with returns, the average return
        per period that the regressor does not explain.

        Everything rests on the entity effects being unrelated to the regressors. When a ticker's own effect moves
        with the regressor (tickers with a high volume also being those with a high average return, say), the between
        variation mixes that link into the slope and Random Effects is inconsistent, while Fixed Effects, which uses
        only the within variation, is not (Mundlak, 1978). The Hausman test checks exactly this assumption. The
        variance of the entity effects is estimated from the spread of the tickers' averages, so a panel of a handful
        of tickers gives an imprecise $$sigma_u^2$$. When the estimate comes out negative it is set to zero, $$theta_i$$
        becomes 0 and the result is pooled OLS. A common factor on a common calendar has the same average for every
        ticker and gives the between step nothing to work with, which is why a regressor per ticker suits this
        estimator better. The standard errors are the unadjusted ones and treat every observation as independent;
        returns of tickers on the same dates share news, which makes such standard errors too small in finance panels
        (Petersen, 2009).

        Also known as: RE, GLS panel estimator, Swamy-Arora estimator.

        For more information, see the following sources:

        - Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data." Econometrica,
          46(1), 69-85.
        - Petersen, M.A. (2009). "Estimating Standard Errors in Finance Panel Data Sets: Comparing
          Approaches." The Review of Financial Studies, 22(1), 435-480.

        - Swamy, P.A.V.B. and Arora, S.S. (1972). "The Exact Finite Sample Properties of the Estimators
          of Coefficients in the Error Components Regression Models." Econometrica, 40(2), 261-275.
        - Wooldridge, J.M. (2010). "Econometric Analysis of Cross Section and Panel Data." MIT Press,
          2nd edition, chapter 10.

        Referenced against:
        - linearmodels, RandomEffects: https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.RandomEffects.html

        Args:
            independent_tickers (str | list[str] | None, optional): The factor
                ticker(s), whose `column` values are broadcast identically to every
                entity at each date. Mutually exclusive with `independent_column`, one of the two is required. Defaults to None.
                Since this `Toolkit` instance's historical data is aligned onto a
                common calendar across tickers, a broadcast factor's entity mean is
                identical for every entity, leaving no between-entity variation to
                identify Random Effects' between-regression step -- prefer
                `independent_column` here unless `dependent_tickers` genuinely differ
                in their date coverage (e.g. different listing histories).
            independent_column (str | None, optional): A different historical data
                column, taken per-entity from each of `dependent_tickers`' own data, to
                use as the regressor. Mutually exclusive with `independent_tickers`, one of the two is required. Defaults to None.
            dependent_tickers (str | list[str] | None, optional): The panel of
                entity tickers to explain. Defaults to None, meaning every ticker in
                the `Toolkit` instance (other than `independent_tickers`, if given).
            period (str, optional): The data frequency (daily, weekly, monthly,
                quarterly, or yearly). Defaults to "daily".
            column (str, optional): The dependent variable's historical data
                column. Defaults to "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                entities. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
                results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error,
            t-Statistic, P-Value), indexed by regressor name plus "Intercept".

        Raises:
            ValueError: If both or neither of `independent_tickers`/
            `independent_column` are given, or (see `panel_data_model.
            get_random_effects`) if there are not enough entities or observations
            to estimate the model.

        Notes:
        - Requires linearmodels (`pip install financetoolkit[econometrics]`).
        - $$y_{i,t}$$ is each dependent ticker's column (Return by default), and the panel is shaped from the dependent
          tickers and `independent_tickers` or `independent_column` as in `get_fixed_effects`.
        - The model is fitted with linearmodels' RandomEffects. The model function `panel_data_model.get_random_effects`
          explains the formula, its references and how it compares to Fixed Effects in more depth.
        - Related measures: `get_fixed_effects`, `get_hausman_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM", "BAC", "C", "WFC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_random_effects(independent_tickers="Benchmark")
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |        0.0003 |           0.0002 |        1.7193 |    0.0856 |
        | Benchmark |        0.9788 |           0.0183 |       53.4928 |    0      |
        """
        y_panel, x_panel, dependent_tickers = self._get_panel_data(
            independent_tickers,
            independent_column,
            dependent_tickers,
            period,
            column,
            include_benchmark=include_benchmark,
        )

        result = panel_data_model.get_random_effects(y_panel, x_panel)

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_hausman_test(
        self,
        independent_tickers: str | list[str] | None = None,
        independent_column: str | None = None,
        dependent_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        variance: str = "separate",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Hausman specification test: whether the Fixed Effects and Random Effects
        fits of a panel of dependent tickers differ by more than chance, so that Random Effects is
        inconsistent.

        The Hausman specification test asks whether the Fixed Effects and Random Effects fits of a panel differ by
        more than chance: the null hypothesis is that the entity effects are uncorrelated with the regressors, so both
        estimators are consistent and Random Effects is the efficient one, the alternative that they are correlated,
        so Random Effects is inconsistent while Fixed Effects remains consistent. It decides which of the two
        estimators to use.

        The formula for the Hausman test is as follows:

        - H = D' * (var(hat(beta_FE)) - var(hat(beta_RE)))^(-1) * D
        - D = hat(beta_FE) - hat(beta_RE)
        - V_{FE,efficient} = var(hat(beta_FE)) * s_RE^2 / s_FE^2
        - V_{RE,consistent} = var(hat(beta_RE)) * s_FE^2 / s_RE^2

        Where $$hat(beta_FE)$$ and $$hat(beta_RE)$$ are the Fixed Effects (with entity effects only) and Random Effects
        estimates of the k slope coefficients the two models share, var their covariances and $$s_FE^2$$ and $$s_RE^2$$
        their disturbance variances (a pseudo-inverse is used when the difference is singular). With the efficient
        variance, $$var(hat(beta_FE))$$ is replaced by $$V_{FE,efficient}$$, and with the consistent variance
        $$var(hat(beta_RE))$$ by $$V_{RE,consistent}$$, so both rest on one disturbance variance (Stata's sigmamore and
        sigmaless). H is chi-squared with k degrees of freedom.

        Random Effects is rejected when the p-value is below 0.05. A negative H means that the difference of the
        variances is not positive definite in the sample: the P-Value and the preference are then NaN, and the
        efficient or consistent variance gives a statistic.

        The idea of Hausman (1978) is general: when one estimator is consistent under both the null and the
        alternative and another is consistent and efficient only under the null, their difference is close to zero
        under the null, and its variance is simply the difference of the two variances. A large H therefore means the
        two slopes disagree by more than their sampling error allows. Mundlak (1978) gives the reason they disagree:
        Random Effects mixes the variation between the tickers' averages into the slope, and when the entity effects
        are correlated with the regressor that between variation is contaminated, while the within variation that
        Fixed Effects uses is not.

        A rejection says that Random Effects is inconsistent and the Fixed Effects slope is the one to read. A
        non-rejection does not prove the entity effects are unrelated to the regressor: it only says the data cannot
        tell the two slopes apart, which is also what happens when both are estimated imprecisely, so a short or
        narrow panel rarely rejects. The test inherits the assumptions of both fits, among them errors that are
        independent across tickers and dates; returns of tickers on the same dates share news, and the unadjusted
        variances then understate the uncertainty of both slopes (Petersen, 2009). A small difference of the
        variances can also make H very large or negative from noise alone, which is why the efficient and the
        consistent variance, both resting on one disturbance variance, exist. A common factor on a common calendar
        gives Random Effects no variation between the tickers, so a regressor per ticker gives the more meaningful
        test.

        Also known as: fixed versus random effects test.

        For more information, see the following papers:

        - Hausman, J.A. (1978). "Specification Tests in Econometrics." Econometrica, 46(6), 1251-1271.
        - Mundlak, Y. (1978). "On the Pooling of Time Series and Cross Section Data." Econometrica,
          46(1), 69-85.
        - Petersen, M.A. (2009). "Estimating Standard Errors in Finance Panel Data Sets: Comparing
          Approaches." The Review of Financial Studies, 22(1), 435-480.

        Referenced against:
        - linearmodels, PanelOLS: https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.PanelOLS.html
        - linearmodels, RandomEffects: https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.RandomEffects.html

        Args:
            independent_tickers (str | list[str] | None, optional): The factor
            ticker(s), whose `column` values are broadcast identically to every
            entity at each date. Mutually exclusive with `independent_column`, one of the two is required. Defaults to None.
            independent_column (str | None, optional): A different historical data
            column, taken per-entity from each of `dependent_tickers`' own data, to
            use as the regressor. Mutually exclusive with `independent_tickers`, one of the two is required. Defaults to None.
            dependent_tickers (str | list[str] | None, optional): The panel of
            entity tickers to explain. Defaults to None, meaning every ticker in
            the `Toolkit` instance (other than `independent_tickers`, if given).
            period (str, optional): The data frequency (daily, weekly, monthly,
            quarterly, or yearly). Defaults to "daily".
            column (str, optional): The dependent variable's historical data
            column. Defaults to "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            entities. Defaults to False.
            variance (str, optional): The variances compared. Options are: "separate" (each
            model's own), "efficient" (both based on the residual variance of Random Effects),
            "consistent" (both based on the residual variance of Fixed Effects). Defaults to
            "separate".
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Hausman statistic, its degrees of freedom, its p-value,
            and whether Fixed Effects is preferred over Random Effects at the 5%
            level (NaN with the P-Value when the statistic is negative).

        Raises:
            ValueError: If both or neither of `independent_tickers`/
            `independent_column` are given, or (see `panel_data_model.
            get_hausman_test`) if there are not enough observations or entities to
            fit either model, or the two estimators share no common regressors to
            compare.

        Notes:
        - Requires linearmodels (`pip install financetoolkit[econometrics]`).
        - $$hat(beta_FE)$$ comes from `get_fixed_effects` with entity effects only and $$hat(beta_RE)$$ from
          `get_random_effects`, with the panel shaped by `independent_tickers` or `independent_column` as there;
          `independent_column` is generally the more reliable choice for this test.
        - The model function `panel_data_model.get_hausman_test` explains the formula and its references in more depth.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_hausman_test(independent_column="Volume", period="weekly")
        ```

        Which returns:

        |                           |   Value |
        |:--------------------------|--------:|
        | Hausman Statistic         |  0.5866 |
        | Degrees of Freedom        |  1      |
        | P-Value                   |  0.4438 |
        | Prefer Fixed Effects (5%) |  0      |
        """
        y_panel, x_panel, dependent_tickers = self._get_panel_data(
            independent_tickers,
            independent_column,
            dependent_tickers,
            period,
            column,
            include_benchmark=include_benchmark,
        )

        result = panel_data_model.get_hausman_test(y_panel, x_panel, variance=variance)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )
