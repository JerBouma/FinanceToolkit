"""Forecasting Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.econometrics.forecasting import (
    forecast_evaluation_model,
    smoothing_model,
    time_series_model,
)
from financetoolkit.econometrics.helpers import BENCHMARK_TICKER, get_seasonal_periods
from financetoolkit.helpers import handle_portfolio
from financetoolkit.risk.volatility import garch_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_alpha,
    validate_window,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    PERIODS_PER_YEAR,
    apply_rounding,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()

PERIODS = ["daily", "weekly", "monthly", "quarterly", "yearly"]

# The GARCH-family variance models the model confidence set can compare: those of the returns alone.
VOLATILITY_GARCH_METHODS = [
    method
    for method in garch_model.GARCH_FAMILY_VARIANCE_PARAMETERS
    if method != "realized"
]

# A GARCH fit needs at least 100 returns (as rugarch's ugarchfit), so its window is two years with that minimum.  # noqa: E501
MINIMUM_GARCH_WINDOW = 100


def _garch_window_size(period: str) -> int:
    """Two years of observations with a minimum of 100, the default window of a GARCH fit."""
    return max(2 * PERIODS_PER_YEAR[period], MINIMUM_GARCH_WINDOW)


@filter_shown_columns
@track_sources
class ForecastingEconometrics:
    """
    Forecasts and their evaluation: ARIMA, exponential smoothing, Theta, VAR and VECM forecasts, the seasonal decomposition (STL, MSTL, classical), impulse responses (also by local projections), variance decomposition, Diebold-Yilmaz connectedness, RMSE, MAE, out-of-sample validation, the Diebold-Mariano, Mincer-Zarnowitz, Clark-West, Berkowitz, Hong-Li and directional accuracy tests, the model confidence set and the data-snooping tests (Reality Check, SPA, StepM).
    """

    @handle_portfolio
    @handle_errors
    def get_diebold_mariano_test(
        self,
        period: str | None = None,
        method_a: str = "ewma",
        method_b: str = "rolling",
        window: int = 22,
        lambda_: float = 0.94,
        loss: str = "squared",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Diebold-Mariano (1995) test per asset: whether one of two volatility
        forecasting methods predicts the realized (squared return) Variance more accurately.

        The Diebold-Mariano test asks whether two forecasts of the same series are equally accurate: the null
        hypothesis is that their expected losses are equal, the alternative that one of them is more accurate. Here it
        compares two ways of forecasting the same asset's next-day variance, the exponentially weighted moving average
        (EWMA) and a plain rolling-window variance, to find whether one is significantly more accurate than the other
        for that asset.

        The test takes the difference of the losses of the two forecasts in every period and asks whether its mean
        differs from zero. The squared return is a noisy stand-in for the true variance. Patton (2011) shows that the
        squared-error loss still ranks two volatility forecasts correctly with such a proxy, while the absolute-error
        loss can rank them the wrong way round, so the squared-error loss is the safer choice.

        The formula for the Diebold-Mariano test is as follows:

        - sigma_t^2 = lambda * sigma(t-1)^2 + (1 - lambda) * r(t-1)^2
        - d_t = L(r_t^2 - f_{a,t}) - L(r_t^2 - f_{b,t})
        - DM = mean(d) / sqrt(gamma_0 / n) * sqrt((n - 1) / n)
        - gamma_0 = sum(t=1..n, (d_t - mean(d))^2) / n
        - P Value = 2 * (1 - T_{n-1}(abs(DM)))

        Where $$r_t$$ is the return, $$r_t^2$$ the realized variance and $$sigma_t^2$$ the EWMA forecast with the decay
        $$lambda$$, so the forecast for t uses returns up to $$t - 1$$. The rolling forecast is the sample variance (with
        $$n - 1$$ in the denominator) of the returns in a window up to $$t - 1$$. $$f_{a,t}$$ and $$f_{b,t}$$ are the two
        forecasts, $$d_t$$ the difference of their losses over n periods, and the loss L is squared ($$e^2$$) or absolute
        ($$abs(e)$$). DM includes the Harvey, Leybourne and Newbold (1997) correction for a one-step horizon, and
        $$T_{n-1}$$ is the distribution function of the Student-t distribution with $$n - 1$$ degrees of freedom.

        The first method, $$f_a$$, is the EWMA forecast and the second, $$f_b$$, the rolling variance unless chosen
        otherwise. A negative statistic means the first method had the smaller losses and a positive one the second; a
        p-value below the significance level says the difference in accuracy is unlikely to be chance. A p-value above it
        does not make the two forecasts equally good, only indistinguishable on this sample, which with a noisy proxy such
        as the squared return takes a long history. The test compares the forecasts, not the models behind them, and holds
        for a fixed pair chosen in advance: picking the best of many forecasts first calls for a correction for data
        snooping.

        For more information about the method, see the following papers:

        - Diebold, F.X., & Mariano, R.S. (1995). "Comparing Predictive Accuracy."
        Journal of Business & Economic Statistics, 13(3), 253-263.
        - Patton, A.J. (2011). "Volatility Forecast Comparison Using Imperfect Volatility
        Proxies." Journal of Econometrics, 160(1), 246-256.
        - Harvey, D., Leybourne, S., & Newbold, P. (1997). "Testing the Equality of
        Prediction Mean Squared Errors." International Journal of Forecasting, 13(2),
        281-291.

        Also known as: DM test.

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily", since `window` is expressed in return observations of this
            frequency.
            method_a (str, optional): The first volatility forecasting method. Options are: "ewma"
            (RiskMetrics EWMA), "rolling" (rolling sample variance). Defaults to "ewma".
            method_b (str, optional): The second (competing) volatility forecasting method. Options are:
            "ewma" (RiskMetrics EWMA), "rolling" (rolling sample variance). Defaults to "rolling".
            window (int, optional): The rolling window size used by the rolling method, at least 2.
            Defaults to 22 (approximately one trading month).
            lambda_ (float, optional): The decay factor used by the EWMA method. Defaults to 0.94.
            loss (str, optional): The loss function to compare forecast errors with. Options are:
            "squared" (squared error), "absolute" (absolute error). Defaults to "squared".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Diebold-Mariano statistic, its p-value, the mean loss differential (negative
            favors `method_a`) and the number of observations used, per asset.

        Notes:
        - Both forecasts for period t use only the returns up to, and including, period $$t - 1$$, so this
        is a genuinely out-of-sample forecast comparison rather than an in-sample fit comparison.
        - Each asset uses its own return history, so an asset with a shorter history does not shorten
        the comparison of the others.
        - Like `Risk.get_var_backtest`, this is calculated over the full return history rather than the
        `within_period` slices used elsewhere in this module, since the rolling/EWMA forecasts need more
        history than a single sub-period provides.
        - $$lambda$$ is 0.94 and the rolling window 22 returns by default.
        - Related measures: `Risk.get_ewma_volatility`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "SHEL", "BP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_diebold_mariano_test(method_a="ewma", method_b="rolling")
        ```

        Which returns:

        |                           |       XOM |       CVX |      SHEL |        BP |
        |:--------------------------|----------:|----------:|----------:|----------:|
        | Diebold-Mariano Statistic |   -3.8972 |   -4.9425 |   -1.8516 |   -1.2994 |
        | P-Value                   |    0.0001 |    0      |    0.0643 |    0.1941 |
        | Mean Loss Differential    |    0      |    0      |    0      |    0      |
        | Observations              | 1232      | 1232      | 1232      | 1232      |
        """
        validate_window("window", window, 2)
        if method_a not in ("ewma", "rolling") or method_b not in ("ewma", "rolling"):
            raise InvalidArgumentError(
                "method_a and method_b must be 'ewma' or 'rolling'."
            )

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )

        actual = returns**2
        forecast_a = forecast_evaluation_model.get_volatility_forecast(
            returns, method_a, window, lambda_
        )
        forecast_b = forecast_evaluation_model.get_volatility_forecast(
            returns, method_b, window, lambda_
        )

        result = forecast_evaluation_model.get_diebold_mariano_test(
            actual, forecast_a, forecast_b, loss=loss, horizon=1
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_mincer_zarnowitz_test(
        self,
        period: str | None = None,
        method: str = "ewma",
        window: int = 22,
        lambda_: float = 0.94,
        lags: int = 0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Mincer-Zarnowitz test per asset: whether a volatility forecast is unbiased
        and efficient, judged by regressing the realized variance on the forecast.

        The Mincer-Zarnowitz test asks whether a forecast is unbiased and efficient: the null hypothesis is that a
        regression of the realized values on the forecast has an intercept of 0 and a slope of 1, so the realized
        value is on average what was forecast, and the alternative is that it does not. For a volatility forecast, the
        realized value is the realized variance, measured by the squared return.

        The formula for the Mincer-Zarnowitz test is as follows:

        - Realized Variance_t = r_t^2
        - sigma_t^2 = lambda * sigma(t-1)^2 + (1 - lambda) * r(t-1)^2
        - r_t^2 = a + b * hat(sigma_t)^2 + e_t
        - W = D' * cov(hat(beta))^(-1) * D
        - D = hat(beta) - beta_0
        - F = W / 2

        Where $$r_t$$ is the return and $$sigma_t^2$$ the EWMA forecast with the decay $$lambda$$, so the forecast for t
        uses returns up to $$t - 1$$; the rolling forecast is the sample variance (with $$n - 1$$ in the denominator) of
        the returns in a window up to $$t - 1$$. The regression is fitted by least squares, with $$hat(beta)$$ the fitted
        a and b and $$beta_0$$ their values 0 and 1, so W is the Wald statistic of $$a = 0$$ and $$b = 1$$, and F is
        F-distributed with 2 and
        $$n - 2$$ degrees of freedom. $$cov(hat(beta))$$ is the ordinary least squares covariance, or the Newey-West
        covariance.

        A slope below 1 means the forecast moves more than the variance that follows (it overreacts), above 1 that it
        moves too little. The R-squared shows how much of the variation in the realized variance the forecast
        explains, the measure Andersen and Bollerslev (1998) judge volatility forecasts of the same asset by. The
        squared return is a noisy measure of the variance, so the R-squared stays low even for a good forecast.

        For more information about the method, see the following papers:

        - Mincer, J.A. and Zarnowitz, V. (1969). "The Evaluation of Economic Forecasts." In
        Economic Forecasts and Expectations: Analysis of Forecasting Behavior and Performance,
        NBER, 3-46.
        - Andersen, T.G. and Bollerslev, T. (1998). "Answering the Skeptics: Yes, Standard
        Volatility Models do Provide Accurate Forecasts." International Economic Review, 39(4),
        885-905.

        Also known as: MZ regression, Mincer-Zarnowitz regression.

        Referenced against:
        - statsmodels, RegressionResults.wald_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.wald_test.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily", since `window` is expressed in return observations of this
            frequency.
            method (str, optional): The volatility forecasting method. Options are: "ewma"
            (RiskMetrics EWMA), "rolling" (rolling sample variance). Defaults to "ewma".
            window (int, optional): The rolling window size used by the rolling method, at least 2.
            Defaults to 22 (approximately one trading month).
            lambda_ (float, optional): The decay factor used by the EWMA method. Defaults to 0.94.
            lags (int, optional): The Newey-West lags of the covariance of the coefficients, 0 for
            the ordinary least squares covariance. Defaults to 0.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The intercept, slope, R-squared, F-statistic, its p-value and the number of
            observations per asset.

        Notes:
        - The forecasts for period t use only the returns up to period $$t - 1$$, as in
        `get_diebold_mariano_test`, which compares two of these forecasts with each other.
        - Each asset uses its own return history.
        - $$lambda$$ is 0.94 and the rolling window 22 returns by default; the Newey-West covariance applies with lags
          above 0 (0 by default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "SHEL", "BP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_mincer_zarnowitz_test(lags=5)
        ```

        Which returns:

        |              |       XOM |       CVX |      SHEL |        BP |
        |:-------------|----------:|----------:|----------:|----------:|
        | Intercept    |    0.0001 |    0.0001 |    0.0002 |    0.0002 |
        | Slope        |    0.4378 |    0.6155 |    0.1938 |    0.2136 |
        | R Squared    |    0.0447 |    0.0331 |    0.0218 |    0.0204 |
        | F-Statistic  |   18.1866 |    4.1724 |   73.5504 |   75.3465 |
        | P-Value      |    0      |    0.0156 |    0      |    0      |
        | Observations | 1253      | 1253      | 1253      | 1253      |
        """
        validate_window("window", window, 2)
        validate_window("lags", lags, 0)
        check_option("method", method, ("ewma", "rolling"))

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )

        forecast = forecast_evaluation_model.get_volatility_forecast(
            returns, method, window, lambda_
        )

        result = forecast_evaluation_model.get_mincer_zarnowitz_test(
            returns**2, forecast, lags=lags
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_clark_west_test(
        self,
        period: str | None = None,
        window: int = 252,
        lags: int = 0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Clark-West test per asset: whether an autoregressive forecast predicts the
        next return better than the historical average, the model it nests.

        The Clark-West test asks whether a larger forecasting model predicts better than a smaller model nested in it:
        the null hypothesis is that both are equally accurate, the one-sided alternative that the larger model is more
        accurate. Here the smaller model is the historical average, the benchmark of return predictability (Welch and
        Goyal, 2008), and the larger one the AR(1) forecast, which adds yesterday's return as a predictor.

        The larger model has to estimate a slope that is zero when returns are unpredictable, which adds noise to its
        forecasts, so comparing the plain mean squared prediction errors (as the Diebold-Mariano test does) favours
        the historical average too much. Clark and West correct the larger model's errors for that noise.

        The formula for the Clark-West test is as follows:

        - hat(y_{1,t}) = sum(i=1..`window`, r(t-i)) / `window`
        - hat(y_{2,t}) = a + b * r(t-1)
        - f_t = (r_t - hat(y_{1,t}))^2 - ((r_t - hat(y_{2,t}))^2 - (hat(y_{1,t}) - hat(y_{2,t}))^2)
        - CW = mean(f) / SE(mean(f))
        - SE(mean(f)) = s / sqrt(n)
        - P Value = 1 - Phi(CW)

        Where $$r_t$$ is the return, $$hat(y_{1,t})$$ the historical average of the returns in the window up to $$t - 1$$
        and $$hat(y_{2,t})$$ the AR(1) forecast, with a and b fitted by least squares on the pairs of returns in that
        window. $$f_t$$ is the adjusted difference of the squared errors over n forecasts, s its standard deviation (ddof
        = 1) and $$Phi$$ the standard normal distribution function.

        The p-value is one-sided: a positive statistic above 1.645 (5%) means the AR(1) forecast is better.

        For more information about the method, see the following papers:

        - Clark, T.E. and West, K.D. (2007). "Approximately Normal Tests for Equal Predictive
        Accuracy in Nested Models." Journal of Econometrics, 138(1), 291-311.
        - Welch, I. and Goyal, A. (2008). "A Comprehensive Look at the Empirical Performance of
        Equity Premium Prediction." The Review of Financial Studies, 21(4), 1455-1508.

        Also known as: CW test, MSPE-adjusted test, nested forecast comparison.

        Shares similar logic:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly, or yearly).
            Defaults to "daily", since `window` is expressed in return observations of this
            frequency.
            window (int, optional): The number of returns (or pairs of returns) both forecasts are
            estimated on, at least 3. Defaults to 252.
            lags (int, optional): The Newey-West lags of the standard error, 0 for the ordinary one.
            Defaults to 0.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            assets tested. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Clark-West statistic, its one-sided p-value, the mean squared
            prediction errors of the historical average and the AR(1) forecast, the adjusted one of
            the AR(1) forecast and the number of observations per asset.

        Notes:
        - Both forecasts are out of sample: the forecast for period t uses the returns up to $$t - 1$$
        only. They are the forecasts `get_directional_accuracy_test` evaluates by their sign.
        - Each asset uses its own return history.
        - The window is 252 returns by default. With lags above 0 (0 by default) the standard error is its Newey-West
          version.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "BTCUSD", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_clark_west_test(period="weekly", window=104)
        ```

        Which returns:

        |                            |    ^GSPC |   BTCUSD |      TLT |
        |:---------------------------|---------:|---------:|---------:|
        | Clark-West Statistic       |  -1.0092 |   1.7101 |  -0.2758 |
        | P-Value                    |   0.8436 |   0.0436 |   0.6086 |
        | MSPE Restricted            |   0.0007 |   0.0083 |   0.0004 |
        | MSPE Unrestricted          |   0.0007 |   0.0082 |   0.0004 |
        | MSPE Unrestricted Adjusted |   0.0007 |   0.0081 |   0.0004 |
        | Observations               | 416      | 417      | 416      |
        """
        validate_window("window", window, 3)
        validate_window("lags", lags, 0)

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )

        result = forecast_evaluation_model.get_clark_west_test(
            returns,
            forecast_evaluation_model.get_return_forecast(returns, "momentum", window),
            forecast_evaluation_model.get_return_forecast(
                returns, "autoregressive", window
            ),
            lags=lags,
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_local_projections(
        self,
        independent_ticker: str | None = None,
        period: str | None = None,
        column: str = "Return",
        periods: int = 10,
        lags: int = 1,
        cumulative: bool = False,
        confidence: float = 0.95,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the impulse response of every ticker to a shock in another by local
        projections: how much a ticker moves 0, 1, 2, ... periods after a one-unit move in the
        shock ticker (the independent ticker, the Benchmark by default), with a confidence band.

        Local projections (Jordà, 2005) estimate an impulse response, how much a series moves 0, 1, 2, ... periods after
        a one-unit move in another series, the shock, with a separate regression for each horizon: the series h periods
        ahead on the shock today, with lags of both as controls. No VAR has to describe the whole system, so a
        misspecified one does not carry its errors into the later horizons.

        The formula for the local projections is as follows:

        - y(t+h) = alpha_h + beta_h * s_t + sum(l=1..p, gamma_{h,l} * y(t-l) + delta_{h,l} * s(t-l)) + epsilon(t+h)
        - Y(t+h) = sum(j=0..h, y(t+j))
        - Lower Band_h = beta_h - z * SE(beta_h)
        - Upper Band_h = beta_h + z * SE(beta_h)
        - z = Phi_inv((1 + `confidence`) / 2)

        Where y is the series, s the shock, $$h = 0$$, ..., H the horizon and p the number of lags. The cumulative
        response puts $$Y(t+h)$$ on the left instead of $$y(t+h)$$. The response at horizon h is $$beta_h$$, with SE the
        Newey-West standard error with $$h + 1$$ lags and $$Phi_inv$$ the standard normal quantile function.

        On returns, the response at horizon 0 is close to the beta to the shock ticker, and the later horizons show
        whether the move continues or reverses. The cumulative response is that of the sum of the returns up to each
        horizon, close to the response of the price.

        For more information about the method, see the following paper:

        - Jordà, Ò. (2005). "Estimation and Inference of Impulse Responses by Local
        Projections." American Economic Review, 95(1), 161-182.

        Also known as: local projection impulse response, LP-IRF, Jordà local projections.

        Referenced against:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            independent_ticker (str | None, optional): The ticker whose move is the shock.
                Defaults to None, which takes "Benchmark" when the data has it and the first
                ticker otherwise.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to "Return".
            periods (int, optional): The last horizon H, the number of periods ahead to trace the
                response out to. Defaults to 10.
            lags (int, optional): The lags of the ticker and the shock used as controls. Defaults
                to 1.
            cumulative (bool, optional): Whether to trace the cumulative response, the response of
                the price for returns. Defaults to False.
            confidence (float, optional): The confidence level of the band. Defaults to 0.95.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The response, its standard error, the lower and upper band and the
            observations of every other ticker (columns) per horizon (rows, 0 = impact).

        Notes:
        - Each ticker is paired with the shock ticker on the dates both have.
        - The response is to a move of 1 in the shock's units, so for returns to a 100% return;
        multiply by a typical move (such as 0.01) to read it as the response to a 1% move.
        - y is the ticker's column (Return by default) and s that of the shock ticker, the independent ticker (the
          Benchmark by default). H is 10 periods and p 1 lag by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLE", "XLK", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_local_projections(period="weekly", periods=4)["TLT"]
        ```

        Which returns:

        |   Horizon |   Response |   Standard Error |   Lower |   Upper |   Observations |
        |----------:|-----------:|-----------------:|--------:|--------:|---------------:|
        |         0 |    -0.0408 |           0.0515 | -0.1419 |  0.0602 |            520 |
        |         1 |    -0.0201 |           0.0591 | -0.136  |  0.0958 |            519 |
        |         2 |     0.0009 |           0.0462 | -0.0896 |  0.0914 |            518 |
        |         3 |     0.0125 |           0.039  | -0.064  |  0.0889 |            517 |
        |         4 |     0.0031 |           0.0399 | -0.0752 |  0.0814 |            516 |
        """
        if not 0 < confidence < 1:
            raise InvalidArgumentError(
                f"confidence is a level between 0 and 1, such as 0.95, not {confidence!r}."
            )
        validate_window("periods", periods, 0)
        validate_window("lags", lags, 0)

        period = period if period else "daily"
        series = self._get_series_column(period, column)

        if independent_ticker is None:
            independent_ticker = (
                BENCHMARK_TICKER
                if BENCHMARK_TICKER in series.columns
                else self._tickers[0]
            )
        check_option("independent_ticker", independent_ticker, list(series.columns))

        result = pd.concat(
            {
                ticker: time_series_model.get_local_projections(
                    *self._get_shared_pair(series, ticker, independent_ticker, column),
                    horizons=periods,
                    lags=lags,
                    cumulative=cumulative,
                    confidence=confidence,
                )
                for ticker in series.columns
                if ticker != independent_ticker
            },
            axis=1,
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_arima_forecast(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        p: int = 1,
        d: int = 1,
        q: int = 1,
        forecast_steps: int = 5,
        add_constant: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        select_order: bool = False,
    ) -> pd.DataFrame:
        """
        Fit an ARIMA(p, d, q) model to every ticker's price series and forecast it: the future
        path of each series from its own past values and past forecast errors.

        An ARIMA(p, d, q) model, the Box-Jenkins model, forecasts a series from its own past values and past forecast
        errors. It differences the series d times to remove a (stochastic) trend, then fits an
        autoregressive-moving-average model to the result, with p past values and q past errors.

        The formula for the ARIMA model is as follows:

        - y_t = Delta^d * Y_t
        - y_t - mu = sum(i=1..p, phi_i * (y(t-i) - mu)) + epsilon_t + sum(j=1..q, theta_j * epsilon(t-j))
        - hat(Y_{T+h}) = E(Y_{T+h})

        Where $$Y_t$$ is the level of the series, $$y_t$$ that level differenced d times, $$mu$$ the mean ($$d = 0$$) or
        drift ($$d >= 1$$) of $$y_t$$ when a constant is added and 0 otherwise, $$phi_i$$ and $$theta_j$$ the
        autoregressive and moving-average coefficients and $$epsilon_t$$ the forecast error. The model is fitted by exact
        Maximum Likelihood via the Kalman filter. The forecast is the conditional mean given $$Y_1$$, ..., $$Y_T$$ for
        every step h ahead, in levels.

        The order can also be chosen for every series with the stepwise search of Hyndman and Khandakar (2008), without
        seasonality:

        - d: the series is differenced until the KPSS test no longer rejects stationarity at 5%, at most
          twice
        - p and q: from the lowest AICc = -2·ln L + 2m + 2m(m + 1) / (n - m - 1), m the parameters, of
          ARIMA(2, d, 2), (1, d, 0), (0, d, 1) and (1, d, 1), then moving p and/or q by ±1 while that
          lowers the AICc, with 1 ≤ p + q ≤ 5
        - The constant is kept only for d ≤ 1

        Box and Jenkins (1970) built the approach as a cycle of identification, estimation and diagnostic checking:
        difference the series until it looks stationary, pick p and q from the autocorrelations, fit, and check that
        the residuals are white noise before forecasting. The stepwise search automates the first two steps, with the
        KPSS test of Kwiatkowski, Phillips, Schmidt and Shin (1992) for d and the small-sample corrected AIC of
        Hurvich and Tsai (1989) for p and q; the third, the check of the residuals, is still the user's (the
        Ljung-Box test does it).

        The forecast is a conditional mean, the single most likely path, not a range of outcomes. For a price level
        with $$d = 1$$ the series is a random walk plus short-lived corrections, so the forecast quickly settles into a
        straight line: the last price plus the drift for every step ahead, with the autoregressive and moving-average
        terms adding a small adjustment over the first few steps only. That straight line is the honest answer for a
        price that follows a random walk, not a sign of a fault, and it means ARIMA adds little to a forecast of a
        liquid asset's price beyond the drift. The drift itself is the average change over the history fitted, so a
        strong rally in the sample extends into the forecast, which is why removing the constant can give a more
        cautious forecast of a price level.

        The model assumes a constant variance and a linear, stable process. Volatility clustering, structural breaks
        and regime changes break that, and the fitted coefficients then describe an average of periods that may not
        resemble the next one. A high order fits the sample closely but forecasts worse, as noisy coefficients
        compound over the horizon; the information criteria guard against that only within the orders they compare.
        Forecast accuracy shows only out of sample, which the forecast error measures and the Diebold-Mariano test
        compare across models; exponential smoothing is the main alternative family for forecasting a single series,
        and a Vector Autoregression forecasts several series jointly.

        Also known as: Box-Jenkins model, auto ARIMA.

        For more information, see the following sources:

        - Box, G.E.P. and Jenkins, G.M. (1970). "Time Series Analysis: Forecasting and Control."
          Holden-Day.
        - Hurvich, C.M. and Tsai, C.-L. (1989). "Regression and Time Series Model Selection in Small
          Samples." Biometrika, 76(2), 297-307.
        - Kwiatkowski, D., Phillips, P.C.B., Schmidt, P. and Shin, Y. (1992). "Testing the Null
          Hypothesis of Stationarity Against the Alternative of a Unit Root." Journal of Econometrics,
          54(1-3), 159-178.
        - Hyndman, R.J. and Khandakar, Y. (2008). "Automatic Time Series Forecasting: The
        forecast Package for R." Journal of Statistical Software, 27(3), 1-22.

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to fit. Defaults to
            "Adj Close".
            p (int, optional): The autoregressive order. Defaults to 1.
            d (int, optional): The number of times to difference the series. Defaults
            to 1 (the typical choice for a non-stationary price level series).
            q (int, optional): The moving-average order. Defaults to 1.
            forecast_steps (int, optional): The number of periods ahead to forecast.
            Defaults to 5.
            add_constant (bool, optional): Whether to estimate the mean of the
            differenced series (its drift for `d >= 1`). Defaults to True -- see
            `time_series_model.get_arima_forecast` for when to set this to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers forecast. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            select_order (bool, optional): Whether to choose p, d and q per ticker with the
            Hyndman-Khandakar search, ignoring `p`, `d` and `q`. Defaults to False.

        Returns:
            pd.DataFrame: The `forecast_steps`-ahead forecast, one column per ticker,
            indexed `1, ..., forecast_steps` (periods ahead, not a continuation of the
            historical date index). Each ticker's ARIMA model is fit independently on
            its own history; a ticker without enough data has an empty (NaN) column.

        Notes:
        - See `time_series_model.get_arima_forecast`'s `Notes` for this estimator's
        practical limitations (in particular, keep `p + q` small).
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - The order search fits 10 to 30 models per ticker and takes several seconds per ticker
          of daily data; the order chosen for every ticker is logged.
        - $$Y_t$$ is the column level (Adj Close by default), with $$d = 1$$ and p = q = 1 by default; the stepwise search
          runs with `select_order`.
        - The model is fitted with statsmodels' ARIMA. The model function `time_series_model.get_arima_forecast`
          explains the formula, the estimation and its practical caveats in more depth.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_arima_forecast(forecast_steps=10)
        ```

        Which returns:

        |   Step |   GCUSD |
        |-------:|--------:|
        |      1 | 4348.31 |
        |      2 | 4348.36 |
        |      3 | 4350.81 |
        |      4 | 4352.45 |
        |      5 | 4354.36 |
        |      6 | 4356.18 |
        |      7 | 4358.03 |
        |      8 | 4359.87 |
        |      9 | 4361.72 |
        |     10 | 4363.56 |
        """
        period = period if period else "daily"
        # Each ARIMA fit drops the missing values of its own series, so a series observed
        # at other dates does not cut the others down to the shared rows.
        prices = self._get_series_column(period, column)

        tickers = self._get_tickers(include_benchmark=include_benchmark)

        forecasts = {}
        for ticker in tickers:
            # Each ticker is fitted on its own history; one without enough data of its
            # own gets an empty column instead of failing the other tickers.
            try:
                order = (p, d, q)
                constant = add_constant
                if select_order:
                    order = time_series_model.get_arima_order(
                        prices[ticker], add_constant=add_constant
                    )
                    constant = add_constant and order[1] <= 1
                    logger.info("ARIMA%s selected for %s.", order, ticker)
                forecasts[ticker] = time_series_model.get_arima_forecast(
                    prices[ticker],
                    p=order[0],
                    d=order[1],
                    q=order[2],
                    forecast_steps=forecast_steps,
                    add_constant=constant,
                )["forecast"]
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning("No ARIMA forecast for %s: %s", ticker, error)

        if not forecasts:
            raise ValueError("None of the tickers has enough data for an ARIMA fit.")

        result = pd.DataFrame(forecasts).reindex(columns=tickers)
        result.index.name = "Step"

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_exponential_smoothing_forecast(
        self,
        method: Literal["simple", "holt", "damped", "holt_winters", "theta"] = "simple",
        period: str | None = None,
        column: str = "Adj Close",
        forecast_steps: int = 5,
        seasonal_periods: int | None = None,
        confidence: float = 0.95,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Forecast every asset with exponential smoothing or the Theta method: a weighted average of
        its past values, with weights that fall off exponentially, extended with a trend and a
        season, and the prediction interval around it.

        Exponential smoothing forecasts a series with a weighted average of its past values whose weights fall off
        exponentially with their age, so the latest values count most and old ones fade without ever being cut off. It
        was developed in the 1950s for inventory and sales forecasting, where it needed little computation and adapted
        to changes in the level of demand. The methods differ in the parts they track: a level, a trend, a trend that
        fades and a seasonal pattern. Each is fitted here as a state space model with additive errors (Hyndman, Koehler,
        Ord and Snyder, 2008) by maximum likelihood, which gives the smoothing parameters and a prediction interval
        around the forecast that widens with the horizon. Exponential smoothing and the Theta Method serve as baselines
        that a more elaborate model has to beat. For a price that follows a random walk, the forecasts say little
        beyond the last price: the prediction interval is the more informative part.

        The Simple Exponential Smoothing (SES) of Brown (1959) tracks only the level of a series: it suits a series
        without a trend or season, whose mean wanders over time.

        The formula for the Simple Exponential Smoothing updates the level $$ell_t$$, the smoothed value of the series
        $$y_t$$, as a weighted average of the newest value and the previous level, with the smoothing parameter alpha
        between 0 and 1:

        - ell_t = alpha * y_t + (1 - alpha) * ell(t-1)

        The forecast for every horizon h is the last level:

        - hat(y_{t+h}) = ell_t

        An alpha close to 1 follows the latest value, so the forecast is close to the last observation; an alpha close
        to 0 averages over a long history. The forecast is flat, so it lags behind a series with a trend.

        The Holt Linear Trend Method of Holt (1957) adds a trend to the level, so that the forecast continues the recent
        direction of the series instead of staying flat.

        The formula for the Holt Linear Trend Method updates the level $$ell_t$$ of the series $$y_t$$ as a weighted
        average of the newest value and the previous level moved on by the previous trend b, with $$alpha$$ between 0 and
        1:

        - ell_t = alpha * y_t + (1 - alpha) * (ell(t-1) + b(t-1))

        The trend $$b_t$$ is a weighted average of the latest change in the level and the previous trend, with beta
        between 0 and 1:

        - b_t = beta * (ell_t - ell(t-1)) + (1 - beta) * b(t-1)

        The forecast h periods ahead extends the last level along the last trend:

        - hat(y_{t+h}) = ell_t + h * b_t

        The forecast is a straight line, which suits a series with a steady trend. Trends rarely last indefinitely, so
        at long horizons the forecast tends to overshoot.

        The Damped Trend Method of Gardner and McKenzie (1985) adds a damping parameter $$phi$$ to the trend of the Holt
        Linear Trend Method, so that the trend fades with the horizon. It answers the tendency of a linear trend to
        overshoot at long horizons.

        The formula for the Damped Trend Method updates the level $$ell_t$$ of the series $$y_t$$ as a weighted average of
        the newest value and the previous level moved on by the damped previous trend b, with $$alpha$$ between 0 and 1
        and $$phi$$ between 0 and 1:

        - ell_t = alpha * y_t + (1 - alpha) * (ell(t-1) + phi * b(t-1))

        The trend $$b_t$$ is a weighted average of the latest change in the level and the damped previous trend, with beta
        between 0 and 1:

        - b_t = beta * (ell_t - ell(t-1)) + (1 - beta) * phi * b(t-1)

        The forecast h periods ahead adds the trend damped by $$phi$$ for every period ahead:

        - hat(y_{t+h}) = ell_t + sum(i=1..h, phi^i) * b_t

        The forecast follows the trend at short horizons and levels off at $$ell_t + phi / (1 - phi) * b_t$$ at long ones.
        A $$phi$$ close to 1 gives the Holt Linear Trend Method, a $$phi$$ close to 0 a flat forecast.

        The Holt-Winters Method of Winters (1960) adds a seasonal pattern of m periods to the level and trend of Holt
        (1957):
        the season is additive, a fixed amount above or below the trend at each position in the season.

        The formula for the Holt-Winters Method updates the level $$ell_t$$ as a weighted average of the newest value of
        the series $$y_t$$ without its seasonal part s and the previous level moved on by the previous trend b, with alpha
        between 0 and 1:

        - ell_t = alpha * (y_t - s(t-m)) + (1 - alpha) * (ell(t-1) + b(t-1))

        The trend $$b_t$$ is a weighted average of the latest change in the level and the previous trend, with beta
        between 0 and 1:

        - b_t = beta * (ell_t - ell(t-1)) + (1 - beta) * b(t-1)

        The seasonal part $$s_t$$ is a weighted average of the newest deviation from the level and trend and the seasonal
        part one season of m periods earlier, with $$gamma$$ between 0 and 1:

        - s_t = gamma * (y_t - ell(t-1) - b(t-1)) + (1 - gamma) * s(t-m)

        The forecast h periods ahead, up to one season, extends the level along the trend and adds the seasonal part of
        that position in the season:

        - hat(y_{t+h}) = ell_t + h * b_t + s(t+h-m)

        It suits a series with a stable seasonal pattern, such as monthly sales or energy demand. A season that
        grows with the level of the series fits better on its logarithm.

        The Theta Method of Assimakopoulos and Nikolopoulos (2000) splits a series into lines of different curvature,
        the theta lines, forecasts each and combines them. Hyndman and Billah (2003) showed that its standard form is
        the Simple Exponential Smoothing with a drift of half the slope of a straight line fitted to the series. It was
        the most accurate method of the M3 forecasting competition (Makridakis and Hibon, 2000).

        The formula for the Theta Method smooths the series $$y_t$$ with Simple Exponential Smoothing into the level
        $$ell_t$$, with $$alpha$$ between 0 and 1:

        - ell_t = alpha * y_t + (1 - alpha) * ell(t-1)

        The forecast h periods ahead adds half the slope $$b_0$$ of a straight line fitted to the series by least squares,
        with a correction for the t values the smoothing started from:

        - hat(y_{t+h}) = ell_t + b_0 * (h - 1 + 1 / alpha - (1 - alpha)^t / alpha) / 2

        The forecast rises or falls with the average slope of the whole sample, so it continues a long trend but reacts
        slowly when the trend turns. A seasonal series is deseasonalized before the fit and reseasonalized after.

        For more information, see the following sources:

        - Simple Exponential Smoothing: Brown, R.G. (1959). "Statistical Forecasting for Inventory Control."
        McGraw-Hill.
        - Holt Linear Trend Method, Holt-Winters Method: Holt, C.C. (1957). "Forecasting Seasonals and Trends by
        Exponentially Weighted Moving Averages." ONR Memorandum 52, Carnegie Institute of Technology. Reprinted in the
        International Journal of Forecasting, 20(1), 5-10 (2004).
        - Holt-Winters Method: Winters, P.R. (1960). "Forecasting Sales by Exponentially Weighted Moving Averages."
        Management Science, 6(3), 324-342.
        - Damped Trend Method: Gardner, E.S. and McKenzie, E. (1985). "Forecasting Trends in Time Series." Management
        Science, 31(10), 1237-1246.
        - Simple Exponential Smoothing, Holt Linear Trend Method, Damped Trend Method, Holt-Winters Method: Hyndman,
        R.J., Koehler, A.B., Ord, J.K. and Snyder, R.D. (2008). "Forecasting with Exponential Smoothing: The State Space
        Approach." Springer.
        - Theta Method: Assimakopoulos, V. and Nikolopoulos, K. (2000). "The theta model: a decomposition approach to
        forecasting." International Journal of Forecasting, 16(4), 521-530.
        - Theta Method: Hyndman, R.J. and Billah, B. (2003). "Unmasking the Theta method." International Journal of
        Forecasting, 19(2), 287-290.
        - Theta Method: Makridakis, S. and Hibon, M. (2000). "The M3-Competition: results, conclusions and
        implications." International Journal of Forecasting, 16(4), 451-476.

        Also known as:
        - Simple Exponential Smoothing: SES, ETS(A,N,N)
        - Holt Linear Trend Method: Holt's linear trend method, Holt's method, double exponential smoothing, ETS(A,A,N)
        - Damped Trend Method: damped trend exponential smoothing, damped Holt method, ETS(A,Ad,N)
        - Holt-Winters Method: Holt-Winters additive method, triple exponential smoothing, seasonal exponential
        smoothing, ETS(A,A,A)
        - Theta Method: Theta model, simple exponential smoothing with drift

        Shares similar logic:
        - statsmodels, ETSModel (Simple Exponential Smoothing, Holt Linear Trend Method, Damped Trend Method, Holt-Winters Method): https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSModel.html
        - statsmodels, ThetaModel (Theta Method): https://www.statsmodels.org/stable/generated/statsmodels.tsa.forecasting.theta.ThetaModel.html

        Args:
            method (str, optional): The method. Options are: "simple" (Simple Exponential Smoothing, a
                level), "holt" (Holt Linear Trend Method, a level and a trend), "damped" (Damped Trend Method,
                a trend that fades), "holt_winters" (Holt-Winters Method, a level, a trend and an additive
                season), "theta" (Theta Method, smoothing with drift). Defaults to "simple".
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to forecast. Defaults to "Adj Close".
            forecast_steps (int, optional): The number of periods ahead to forecast. Defaults to 5.
            seasonal_periods (int | None, optional): The periods in a season of the Holt-Winters
                and Theta methods. Defaults to None, which takes a year of observations from the
                spacing of the dates (252 trading days, 52 weeks, 12 months, 4 quarters).
            confidence (float, optional): The confidence of the prediction interval. Defaults to 0.95.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset the Forecast and the Lower and Upper Bound of its prediction
            interval, indexed by the steps ahead 1, ..., `forecast_steps`.

        Notes:
        - Each asset is fitted on its own history; one without enough data (ten values, or two
          seasons for Holt-Winters) is logged and left out.
        - The series $$y_t$$ is `column` (Adj Close by default) and the season m is `seasonal_periods`. The
          parameters $$alpha$$, $$beta$$, $$gamma$$ and $$phi$$ and the initial states are fitted by maximum likelihood
          (statsmodels ETSModel and ThetaModel), and the Lower and Upper Bound are the prediction interval
          at `confidence` (95% by default). The interval of the Theta Method is that of Simple Exponential
          Smoothing with drift.
        - The seasonal states of the Holt-Winters Method start from a classical decomposition of the first
          years (the heuristic of Hyndman et al., 2008). The Theta Method deseasonalizes the series by a
          classical decomposition (multiplicative for positive data) when its autocorrelation at the season is
          significant at 10%.
        - The exponential smoothing model of `get_out_of_sample_validation` measures how often the prediction interval
          held on data the method was not fitted on.
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_exponential_smoothing_forecast(method="damped")["AAPL"]
        ```

        Which returns:

        |   Step |   Forecast |   Lower Bound |   Upper Bound |
        |-------:|-----------:|--------------:|--------------:|
        |      1 |    270.916 |       264.906 |       276.926 |
        |      2 |    270.916 |       262.416 |       279.416 |
        |      3 |    270.916 |       260.505 |       281.326 |
        |      4 |    270.916 |       258.895 |       282.937 |
        |      5 |    270.915 |       257.475 |       284.356 |
        """
        check_option(
            "method", method, ["simple", "holt", "damped", "holt_winters", "theta"]
        )
        validate_alpha(1 - confidence)
        period = period if period else "daily"
        data = self._filter_benchmark(
            self._get_series_column(period, column), include_benchmark=include_benchmark
        )

        forecasts = {}
        for ticker in data.columns:
            series = data[ticker].dropna()
            try:
                forecasts[ticker] = smoothing_model.get_exponential_smoothing_forecast(
                    series,
                    method=method,
                    seasonal_periods=(
                        get_seasonal_periods(series.index, seasonal_periods)
                        if method in ["holt_winters", "theta"]
                        else None
                    ),
                    forecast_steps=forecast_steps,
                    confidence=confidence,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning(
                    "No exponential smoothing forecast for %s: %s", ticker, error
                )

        if not forecasts:
            raise ValueError("None of the assets has enough data for a forecast.")

        return apply_rounding(
            pd.concat(forecasts, axis=1),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_seasonal_decomposition(
        self,
        method: Literal["stl", "mstl", "classical"] = "stl",
        period: str | None = None,
        column: str = "Adj Close",
        seasonal_periods: int | list[int] | None = None,
        robust: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Decompose every series into its trend, its seasonal pattern and the remainder, and give
        the seasonally adjusted series: how much of a move is the usual pattern of the time of
        year (or week) and how much is news.

        A seasonal decomposition splits a series into a trend, the slow movement of its level; a seasonal part, the
        pattern that repeats every year, quarter or week; and a remainder, what neither explains. The series without its
        seasonal part is the seasonally adjusted series, the form in which statistical offices publish many
        macroeconomic series, as it shows whether a change is more than the usual pattern of the time of year. Series
        published without seasonal adjustment, such as retail sales, employment, energy demand and consumer prices,
        still hold their seasonal pattern. The decompositions here are additive, the
        parts add up to the series, so a pattern that grows with the level of the series fits better on its logarithm.
        The trend and the season near the ends of the sample are the least certain and move as new data arrives.

        The Seasonal-Trend Decomposition Based on Loess (STL) of Cleveland, Cleveland, McRae and Terpenning (1990)
        estimates the trend and the season with local regressions (Loess) in turn. Unlike the Classical Decomposition it
        lets the seasonal pattern change slowly over the years, gives a trend up to the last date and, in its robust
        form, keeps outliers from bending the season.

        The formula for the Seasonal-Trend Decomposition Based on Loess splits the series $$x_t$$ into the trend $$T_t$$,
        the seasonal part $$S_t$$ and the remainder $$R_t$$:

        - x_t = T_t + S_t + R_t

        In an inner loop, the series without its trend is smoothed by Loess separately for every position in the season,
        which gives $$S_t$$, and the series without $$S_t$$ is smoothed by Loess into $$T_t$$. In the outer, robust loop
        the observations with a large remainder get lower (bisquare) weights and the inner loop runs again, so outliers
        end up in the remainder rather than in the season. The seasonally adjusted series is $$x_t - S_t$$.

        The decomposition is descriptive: it shows how large the seasonal swings are and whether they change, and it
        makes the seasonally adjusted series comparable from one month (or quarter) to the next. The spans of the Loess
        smoothers set how fast the trend and the season may change, and a different choice gives a different split.

        The Multiple Seasonal-Trend Decomposition Based on Loess (MSTL) of Bandara, Hyndman and Bergmeir (2021) extends
        STL to a series with several seasonal patterns at once, such as daily data with a weekly and a yearly season.

        The formula for the Multiple Seasonal-Trend Decomposition Based on Loess splits the series $$x_t$$ into the trend
        $$T_t$$, k seasonal parts $$S_{i,t}$$ of $$m_1$$ to $$m_k$$ periods, from the shortest season to the longest,
        and the remainder $$R_t$$:

        - x_t = T_t + sum(i=1..k, S_{i,t}) + R_t

        It runs STL for each season in turn, from the shortest, on the series without the other seasonal parts, and
        repeats the round twice so that the seasons settle. The seasonally adjusted series is $$x_t$$ minus every seasonal
        part.

        Each season has its own part, which shows how much of the variation each pattern explains. Seasons whose lengths
        are multiples of each other, or a long season with few repetitions in the sample, are hard to separate.

        The Classical Decomposition estimates the trend with a centred moving average over one season and the seasonal
        part with the average deviation from that trend at each position in the season. It is the oldest form of
        seasonal adjustment and the base of the methods that followed, such as X-11.

        The formula for the Classical Decomposition starts from the trend $$T_t$$, the centred moving average of the
        series $$x_t$$ over a season of m periods; for an even $$m = 2 * k$$ it is the 2 x m moving average, which gives
        the two ends half weight:

        - T_t = (x(t-k) / 2 + sum(j=1-k..k-1, x(t+j)) + x(t+k) / 2) / m

        For an odd $$m = 2 * k + 1$$ it is the plain average of the m values around t:

        - T_t = sum(j=-k..k, x(t+j)) / m

        The seasonal part $$S_t$$ is the average $$A_p$$ of the detrended series $$x_t - T_t$$ over the dates at the same
        position p in the season as t, minus the average of those m averages, so the season sums to zero:

        - S_t = A_p - sum(q=1..m, A_q) / m

        The remainder is what the trend and the season leave:

        - R_t = x_t - T_t - S_t

        The classical seasonal part repeats the same pattern every year, so a season that changes over time shows up in
        the remainder rather than in the season. The trend is missing for the first and last k dates, and the moving
        average bends around outliers, which then end up in the season. Read the seasonal part as an average pattern,
        not as a forecast of this year's swing.

        For more information, see the following papers:

        - Seasonal-Trend Decomposition Based on Loess: Cleveland, R.B., Cleveland, W.S., McRae, J.E. and Terpenning, I.
        (1990). "STL: A Seasonal-Trend Decomposition Procedure Based on Loess." Journal of Official Statistics, 6(1),
        3-73.
        - Multiple Seasonal-Trend Decomposition Based on Loess: Bandara, K., Hyndman, R.J. and Bergmeir, C. (2021).
        "MSTL: A Seasonal-Trend Decomposition Algorithm for Time Series with Multiple Seasonal Patterns."
        arXiv:2107.13462.
        - Classical Decomposition: Hyndman, R.J. and Athanasopoulos, G. (2021). "Forecasting: Principles and Practice."
        3rd edition, OTexts, section 3.4.

        Also known as:
        - Seasonal-Trend Decomposition Based on Loess: STL, STL decomposition
        - Multiple Seasonal-Trend Decomposition Based on Loess: MSTL, multiple seasonal decomposition
        - Classical Decomposition: classical seasonal decomposition, moving average decomposition

        Shares similar logic:
        - statsmodels, STL (Seasonal-Trend Decomposition Based on Loess): https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
        - statsmodels, MSTL (Multiple Seasonal-Trend Decomposition Based on Loess): https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.MSTL.html

        Referenced against:
        - statsmodels, seasonal_decompose (Classical Decomposition): https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html

        Args:
            method (str, optional): The method. Options are: "stl" (Seasonal-Trend Decomposition Based on
                Loess, STL), "mstl" (Multiple Seasonal-Trend Decomposition Based on Loess, several seasons),
                "classical" (Classical Decomposition, moving averages). Defaults to "stl".
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to decompose. Defaults to "Adj Close".
            seasonal_periods (int | list[int] | None, optional): The periods in the season, or a
                list of them for MSTL (such as [5, 21] for a week and a month of trading days).
                Defaults to None, which takes a year of observations from the spacing of the
                dates (252 trading days, 52 weeks, 12 months, 4 quarters).
            robust (bool, optional): Whether STL and MSTL down-weight outliers. Defaults to True.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and date the Trend, the Seasonal part (a "Seasonal m" column per
            season with several MSTL seasons), the Remainder and the Seasonally Adjusted series.

        Notes:
        - A series needs two full seasons; one with fewer values is logged and left out.
        - The series $$x_t$$ is `column` (Adj Close by default) and the season m is `seasonal_periods`. STL and
          MSTL use statsmodels' default spans, and `robust` switches their outer loop on or off.
        - The trend and season near the ends of the sample move as new data arrives.
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLE", "XLU"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_seasonal_decomposition(period="monthly")["XLE"].tail(12)
        ```

        Which returns:

        | Date    |   Trend |   Seasonal |   Remainder |   Seasonally Adjusted |
        |:--------|--------:|-----------:|------------:|----------------------:|
        | 2025-01 | 42.0379 |    -1.189  |      0.7307 |               42.7686 |
        | 2025-02 | 42.0466 |     0.3014 |      0.8258 |               42.8723 |
        | 2025-03 | 42.0752 |     2.4826 |      0.1241 |               42.1993 |
        | 2025-04 | 42.1088 |    -1.4475 |     -2.1713 |               39.9375 |
        | 2025-05 | 42.1428 |    -3.2566 |      0.0963 |               42.2391 |
        | 2025-06 | 42.1768 |    -0.805  |     -0.4912 |               41.6856 |
        | 2025-07 | 42.2108 |     0.8304 |     -1.0037 |               41.207  |
        | 2025-08 | 42.2454 |     1.4042 |     -0.0793 |               42.1661 |
        | 2025-09 | 42.2817 |     0.8484 |      0.3015 |               42.5832 |
        | 2025-10 | 42.3205 |     0.0777 |      0.4453 |               42.7658 |
        | 2025-11 | 42.3625 |     2.0401 |     -0.4313 |               41.9312 |
        | 2025-12 | 42.4079 |     0.3568 |      1.0765 |               43.4843 |
        """
        check_option("method", method, ["stl", "mstl", "classical"])
        period = period if period else "daily"
        data = self._filter_benchmark(
            self._get_series_column(period, column), include_benchmark=include_benchmark
        )

        decompositions = {}
        for ticker in data.columns:
            series = data[ticker].dropna()
            try:
                decompositions[ticker] = smoothing_model.get_seasonal_decomposition(
                    series,
                    seasonal_periods=(
                        seasonal_periods
                        if isinstance(seasonal_periods, list)
                        else get_seasonal_periods(series.index, seasonal_periods)
                    ),
                    method=method,
                    robust=robust,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning("No seasonal decomposition for %s: %s", ticker, error)

        if not decompositions:
            raise ValueError("None of the assets has two seasons of data.")

        return apply_rounding(
            pd.concat(decompositions, axis=1).reindex(data.index),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_var_forecast(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int | str = 1,
        forecast_steps: int = 5,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Vector Autoregression (VAR) across every ticker and forecast it: how the tickers
        move together, each driven by the past values of all of them.

        A Vector Autoregression (VAR) models several series jointly: each series is regressed on past values of all of
        them, including its own. Each asset's future can therefore depend on its own history and on the history of the
        others, without deciding in advance which one drives which.

        The formula for the Vector Autoregression is as follows:

        - Y_t = c + sum(l=1..`lags`, Phi_l * Y(t-l)) + e_t
        - hat(Y_{T+h}) = c + sum(l=1..`lags`, Phi_l * hat(Y_{T+h-l}))
        - hat(Y_s) = Y_s if s <= T

        Where $$Y_t$$ holds the values of all tickers at time t, c the constants, each $$Phi_l$$ a matrix of coefficients,
        $$e_t$$ the errors and T the last observation. Each equation is an OLS regression on a constant and the lagged
        values of all tickers. Because every equation has the same regressors, the model is estimated exactly by a
        separate OLS regression per ticker. Forecasts are produced by running the fitted equations forward one step at a
        time, feeding each forecast back in as the most recent lag.

        The coefficients show how shocks spread between assets: a significant coefficient of one ticker's lagged return
        in the equation of another means the first moves ahead of the second. A VAR assumes stationary series, so
        returns are generally more suitable than prices, and for returns the forecast reverts within a few steps to
        the average return, as their autocorrelations are small. The value of the model then lies less in the forecast
        than in the impulse responses and variance decomposition built on it, which trace how a shock to one asset
        spreads to the others. Every lag adds a coefficient for every pair of tickers, so a few lags on many tickers
        already spend a lot of observations; the lag order selection weighs that with information criteria. For price
        levels that are cointegrated, the Vector Error Correction Model keeps the long-run relation a VAR on returns
        leaves out.

        For more information about the method, see the following paper:

        - Sims, C.A. (1980). "Macroeconomics and Reality." Econometrica, 48(1), 1-48.

        Also known as: VAR model, vector autoregressive model.

        Referenced against:
        - statsmodels, VAR: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to
            "Return".
            lags (int | str, optional): The VAR order, or the information criterion that
            selects it from 1 to 10 (see `get_var_lag_order`): "aic" (Akaike), "bic"
            (Schwarz), "hq" (Hannan-Quinn), "fpe" (final prediction error). Defaults to 1.
            forecast_steps (int, optional): The number of periods ahead to forecast.
            Defaults to 5.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The `forecast_steps`-ahead forecast, one column per ticker,
            indexed `1, ..., forecast_steps` (periods ahead).

        Notes:
        - Unlike `get_vecm_forecast`, this operates on `column` directly (typically
        "Return", a stationary series) rather than price levels -- a VAR in levels is
        misspecified for non-stationary series (see
        `cointegration_model.get_johansen_cointegration`); use `get_vecm_forecast`
        instead if the assets' price levels are cointegrated.
        - $$Y_t$$ holds every ticker's column (Return by default), with 1 lag by default.
        - Related measures: `get_impulse_response_function`, `get_variance_decomposition`, `get_granger_causality`,
          `get_unit_root_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^VIX", "^VIX3M"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_var_forecast(column="Adj Close", forecast_steps=20)
        ```

        Which returns:

        |   Step |    ^VIX |   ^VIX3M |
        |-------:|--------:|---------:|
        |      1 | 15.2738 |  18.3697 |
        |      2 | 15.5632 |  18.5402 |
        |      3 | 15.8222 |  18.6935 |
        |      4 | 16.0539 |  18.8314 |
        |      5 | 16.2614 |  18.9557 |
        |      6 | 16.4473 |  19.0679 |
        |      7 | 16.6141 |  19.1693 |
        |      8 | 16.7638 |  19.261  |
        |      9 | 16.8983 |  19.3441 |
        |     10 | 17.0192 |  19.4196 |
        |     11 | 17.1281 |  19.4882 |
        |     12 | 17.2262 |  19.5506 |
        |     13 | 17.3147 |  19.6077 |
        |     14 | 17.3947 |  19.6599 |
        |     15 | 17.4671 |  19.7077 |
        |     16 | 17.5326 |  19.7517 |
        |     17 | 17.5922 |  19.7921 |
        |     18 | 17.6463 |  19.8295 |
        |     19 | 17.6957 |  19.8641 |
        |     20 | 17.7407 |  19.8962 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        result = time_series_model.get_var_forecast(
            returns[tickers],
            lags=time_series_model.get_var_lags(returns[tickers], lags),
            forecast_steps=forecast_steps,
        )

        return result["forecast"].pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_var_lag_order(
        self,
        period: str | None = None,
        column: str = "Return",
        max_lag: int = 10,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the information criteria of a Vector Autoregression (VAR) across every ticker
        for every lag order: how many past periods the VAR forecast needs.

        The lag order of a Vector Autoregression is the number of past periods each of its equations uses. More lags
        always fit the sample better but cost k² coefficients each, with k the number of tickers. Information criteria
        weigh the fit against those coefficients, and the order with the lowest value is the one to use.

        The formula for the information criteria is as follows:

        - AIC(p) = ln(Det(hat(Sigma_p))) + 2 * m / T
        - m = p * k^2 + k
        - BIC(p) = ln(Det(hat(Sigma_p))) + ln(T) * m / T
        - HQ(p) = ln(Det(hat(Sigma_p))) + 2 * ln(ln(T)) * m / T
        - FPE(p) = ((T + k * p + 1) / (T - k * p - 1))^k * Det(hat(Sigma_p))

        Where p is the lag order, every order is fitted on the same T observations (those after the largest order
        tried), Σ̂ₚ = E'E / T is the residual covariance of the VAR(p) with a constant, m the number of coefficients,
        k the number of tickers and Det the determinant.

        The BIC and HQ pick the true order as the sample grows; the AIC and FPE tend to pick longer lags, which can
        suit forecasting.

        For more information about the method, see the following books and papers:

        - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis."
        Springer, section 4.3.
        - Akaike, H. (1974). "A New Look at the Statistical Model Identification." IEEE
        Transactions on Automatic Control, 19(6), 716-723.
        - Schwarz, G. (1978). "Estimating the Dimension of a Model." Annals of Statistics,
        6(2), 461-464.
        - Hannan, E.J. and Quinn, B.G. (1979). "The Determination of the Order of an
        Autoregression." Journal of the Royal Statistical Society, Series B, 41(2), 190-195.

        Also known as: VAR lag selection, VAR order selection.

        Referenced against:
        - statsmodels, VAR.select_order: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.select_order.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to "Return".
            max_lag (int, optional): The largest lag order. Defaults to 10.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the tickers
            modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The AIC, BIC, HQ and FPE per lag order from 0 to `max_lag`.

        Notes:
        - The VAR is fitted on every ticker's column (Return by default) for every order up to `max_lag`, and
          `get_var_forecast(lags="bic")` picks the order directly.
        - Related measures: `get_var_forecast`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^VIX", "^VIX3M"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_var_lag_order(column="Adj Close", max_lag=5)
        ```

        Which returns:

        |   Lags |     AIC |     BIC |      HQ |     FPE |
        |-------:|--------:|--------:|--------:|--------:|
        |      0 |  3.7466 |  3.7549 |  3.7497 | 42.3787 |
        |      1 | -1.6974 | -1.6728 | -1.6882 |  0.1832 |
        |      2 | -1.7054 | -1.6644 | -1.69   |  0.1817 |
        |      3 | -1.7018 | -1.6443 | -1.6802 |  0.1824 |
        |      4 | -1.6974 | -1.6235 | -1.6696 |  0.1832 |
        |      5 | -1.6945 | -1.6042 | -1.6605 |  0.1837 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        return apply_rounding(
            time_series_model.get_var_lag_order(returns[tickers], max_lags=max_lag),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_var_diagnostics(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int | str = 1,
        max_lag: int = 10,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the diagnostics of a Vector Autoregression (VAR) across every ticker: whether
        the VAR forecast is stable and whether its residuals are free of
        autocorrelation, normal and without volatility clustering.

        The diagnostics of a Vector Autoregression check whether the fitted model can be trusted: whether it is stable,
        and whether its residuals are free of autocorrelation, normal and without volatility clustering. Each residual
        test has the absence of its problem as the null hypothesis. The stability check takes the moduli of the
        eigenvalues of the companion matrix of the coefficient matrices $$A_1$$, ..., $$A_p$$: the VAR is stable when the
        largest is below 1.

        The formula for the residual tests is as follows:

        - Q = T^2 * sum(j=1..h, Tr(C_j' * C_0^(-1) * C_j * C_0^(-1)) / (T - j))
        - w_t = P^(-1) * (u_t - bar(u))
        - b_1 = sum(t=1..T, w_t^3) / T
        - b_2 = sum(t=1..T, w_t^4) / T - 3
        - JB = T * b_1' * b_1 / 6 + T * b_2' * b_2 / 24
        - R_m^2 = 1 - 2 * Tr(hat(Omega) * hat(Omega_0)^(-1)) / (k * (k + 1))
        - LM = T_a * k * (k + 1) * R_m^2 / 2

        Where k is the number of tickers, T the observations of the fit, p its lags, uₜ its residuals and Cⱼ = Σₜ uₜuₜ₋ⱼ'
        / T their autocovariances. Q is the portmanteau (Hosking) statistic, chi-squared with $$k^2 * (h - p)$$ degrees of
        freedom up to the lag h, and Tr the trace. The normality (Lütkepohl) test uses P with $$P * P'$$ the residual
        covariance and $$b_1$$ and $$b_2$$ the skewness and excess kurtosis of every component of $$w_t$$, the powers
        taken element by element; JB is chi-squared with 2k degrees of freedom. The ARCH (multivariate LM) test regresses
        the distinct elements of $$u_t * u_t'$$ (vech) on a constant and its $$q = 5$$ lags, with $$hat(Omega)$$ and
        $$hat(Omega_0)$$ the residual
        covariances of that regression and of the constant only; LM is over its $$T_a$$ observations and chi-squared with
        $$q * k^2 * (k + 1)^2 / 4$$ degrees of freedom.

        A VAR whose largest root reaches 1 explodes or wanders instead of returning to its mean, so its forecasts and
        impulse responses do not settle. Autocorrelated residuals say it needs more lags. Non-normal residuals and
        volatility clustering leave the coefficients valid but make the classical standard errors and forecast
        intervals too narrow.

        For more information about the method, see the following books and papers:

        - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis."
        Springer, sections 2.1.1, 4.4, 4.5 and 16.5.
        - Hosking, J.R.M. (1980). "The Multivariate Portmanteau Statistic." Journal of the
        American Statistical Association, 75(371), 602-608.

        Also known as: VAR residual diagnostics, VAR stability check.

        Referenced against:
        - statsmodels, VARResults.is_stable, test_whiteness and test_normality: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to "Return".
            lags (int | str, optional): The VAR order, or the information criterion that selects
            it, as in `get_var_forecast`. Defaults to 1.
            max_lag (int, optional): The autocorrelation lags h of the portmanteau test, more
            than the VAR order. Defaults to 10.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the tickers
            modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The largest root modulus and whether the VAR is stable, then the statistic,
            degrees of freedom and p-value of the portmanteau, normality and ARCH tests.

        Notes:
        - The ARCH test has 5·k²(k + 1)² / 4 degrees of freedom, 45 for two tickers, so it needs a long
          sample; without enough observations for the regression it is NaN.
        - The VAR is the one of `get_var_forecast`, and h is `max_lag` (10 by default).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^VIX", "^VIX3M"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_var_diagnostics(lags="bic")
        ```

        Which returns:

        |                                |         Value |
        |:-------------------------------|--------------:|
        | Largest Root Modulus           |     0.1361    |
        | Stable                         |     1         |
        | Portmanteau Statistic          |    50.7538    |
        | Portmanteau Degrees of Freedom |    36         |
        | Portmanteau P-Value            |     0.0524    |
        | Normality Statistic            | 18869.1       |
        | Normality Degrees of Freedom   |     4         |
        | Normality P-Value              |     0         |
        | ARCH Statistic                 |   465.623     |
        | ARCH Degrees of Freedom        |    45         |
        | ARCH P-Value                   |     2.797e-71 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        var_result = time_series_model.get_var_forecast(
            returns[tickers],
            lags=time_series_model.get_var_lags(returns[tickers], lags),
        )
        result = time_series_model.get_var_diagnostics(var_result, lags=max_lag)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_impulse_response_function(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int = 1,
        periods: int = 10,
        orthogonalized: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Impulse Response Function (IRF) of a Vector Autoregression across every
        ticker: how a shock to each ticker propagates through the whole system over the periods
        ahead.

        An Impulse Response Function (IRF) traces how a shock to one series of a Vector Autoregression propagates
        through the whole system over the periods ahead: the response of every ticker to a shock in every ticker,
        including itself. Rather than forecasting the levels forward, it shows the dynamics the VAR has estimated. The
        shock is one standard deviation of the orthogonalized innovation by default and a unit shock to the
        reduced-form residual otherwise.

        The formula for the Impulse Response Function is as follows:

        - Psi_n = sum(l=1..min(n, p), Phi_l * Psi_{n-l})
        - Sigma_u = hat(U)' * hat(U) / (T - k * p - 1)
        - Sigma_u = P * P'
        - Theta_n = Psi_n * P
        - Response_{i,j}(n) = Theta_{n,i,j}

        Where $$Psi_n$$ are the moving-average matrices of the VAR(p), starting from the identity matrix, $$Phi_l$$ its coefficient matrices, $$hat(U)$$ its
        residuals over T observations of k tickers, $$Sigma_u$$ their covariance and P its lower-triangular Cholesky
        factor. $$Theta_n = Psi_n * P$$ is orthogonalized (a one-standard-deviation shock); without orthogonalization
        $$Theta_n = Psi_n$$ (a unit reduced-form shock). The response of ticker i, n periods after a shock to ticker j, is
        the (i, j) element of $$Theta_n$$.

        Because the orthogonalized shocks come from a Cholesky factor, the order of the tickers is an identifying
        assumption.

        Sims (1980) put impulse responses at the centre of the analysis of Vector Autoregressions: the coefficient
        matrices of a VAR are hard to read on their own, while the response of every series to a shock shows what the
        system as a whole implies. Each response is in the unit of the column modelled, so with returns a response of
        0.002 at horizon 1 says that one period after a typical shock to ticker j, ticker i's return is 0.2 percentage
        points higher than it would otherwise have been. The impact response at horizon 0 shows how the tickers move
        together within the period, and responses that die out quickly mark a system whose shocks are absorbed fast,
        as returns of liquid assets tend to be; summing the responses gives the cumulative effect on the price.

        The Cholesky ordering is the main way the function misleads. The first ticker's shock moves every other
        ticker within the period, while the last ticker's shock moves none of the others on impact, so the same data
        can show a strong spillover from one ticker to another in one ordering and almost none in the reverse;
        Lütkepohl (2005) discusses this choice. With returns of tickers that trade at the same time there is usually
        no economic ordering, so a conclusion that only holds in one ordering is fragile. The generalized impulse
        responses of Pesaran and Shin (1998) do not depend on the ordering; the Diebold-Yilmaz connectedness builds on
        them. The responses also inherit the VAR: too few lags leave dynamics in the residuals, a VAR on price levels
        rather than returns makes the responses persist almost indefinitely, and without standard errors a small
        response is not distinguishable from zero.

        Also known as: IRF.

        For more information, see the following sources:

        - Sims, C.A. (1980). "Macroeconomics and Reality." Econometrica, 48(1), 1-48.
        - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis." Springer.
        - Pesaran, H.H. and Shin, Y. (1998). "Generalized Impulse Response Analysis in Linear Multivariate
          Models." Economics Letters, 58(1), 17-29.

        Referenced against:
        - statsmodels, VARResults.irf: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.irf.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to
            "Return".
            lags (int, optional): The VAR order. Defaults to 1.
            periods (int, optional): The number of periods ahead to trace the response
            out to. Defaults to 10.
            orthogonalized (bool, optional): Whether to orthogonalize the shocks via a
            Cholesky decomposition of the residual covariance matrix -- see
            `time_series_model.get_impulse_response_function`. Defaults to True.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Each shock ticker's response table, one column per response
            ticker, concatenated side by side under a top-level column per shock
            ticker, indexed `0, ..., periods` (horizon, `0` = impact response).

        Notes:
        - The ordering of the tickers modeled determines which ticker is treated as
        contemporaneously prior to the others. That ordering follows the Toolkit
        instance's own ticker order and is not configurable here -- reorder the
        Toolkit instance's tickers themselves to change the Cholesky identification
        order -- see `time_series_model.get_impulse_response_function`'s `Notes`.
        - The VAR is fitted on every ticker's column (Return by default) with $$p = 1$$ lag by default, and n runs from 0
          to the number of periods.
        - The model function `time_series_model.get_impulse_response_function` explains the formula and the Cholesky
          orthogonalization in more depth.
        - Related measures: `get_var_forecast`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^VIX", "^OVX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_impulse_response_function(column="Adj Close", periods=20)
        ```

        Which returns:

        |   Horizon |   ^VIX ^VIX        |   ^VIX ^OVX        |   ^OVX ^VIX        |   ^OVX ^OVX        |
        |----------:|-------------------:|-------------------:|-------------------:|-------------------:|
        |         0 |             1.8147 |             1.122  |             0      |             2.4283 |
        |         1 |             1.6949 |             1.1722 |             0.0222 |             2.2316 |
        |         2 |             1.5841 |             1.209  |             0.0411 |             2.0525 |
        |         3 |             1.4816 |             1.2343 |             0.0569 |             1.8894 |
        |         4 |             1.3867 |             1.2495 |             0.0702 |             1.7408 |
        |         5 |             1.2987 |             1.2561 |             0.0811 |             1.6053 |
        |         6 |             1.2171 |             1.2554 |             0.09   |             1.4815 |
        |         7 |             1.1414 |             1.2483 |             0.0971 |             1.3685 |
        |         8 |             1.071  |             1.2359 |             0.1026 |             1.2652 |
        |         9 |             1.0055 |             1.2191 |             0.1069 |             1.1707 |
        |        10 |             0.9446 |             1.1985 |             0.1099 |             1.0842 |
        |        11 |             0.8879 |             1.1749 |             0.112  |             1.0049 |
        |        12 |             0.835  |             1.1488 |             0.1132 |             0.9322 |
        |        13 |             0.7856 |             1.1207 |             0.1136 |             0.8655 |
        |        14 |             0.7396 |             1.091  |             0.1134 |             0.8042 |
        |        15 |             0.6965 |             1.0601 |             0.1126 |             0.7479 |
        |        16 |             0.6563 |             1.0284 |             0.1114 |             0.6961 |
        |        17 |             0.6187 |             0.9961 |             0.1098 |             0.6483 |
        |        18 |             0.5835 |             0.9635 |             0.1078 |             0.6043 |
        |        19 |             0.5505 |             0.9309 |             0.1056 |             0.5638 |
        |        20 |             0.5195 |             0.8983 |             0.1032 |             0.5263 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        var_result = time_series_model.get_var_forecast(
            returns[tickers], lags=lags, forecast_steps=1
        )
        result = time_series_model.get_impulse_response_function(
            var_result, periods=periods, orthogonalized=orthogonalized
        )

        return apply_rounding(
            time_series_model.irf_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_variance_decomposition(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int = 1,
        periods: int = 10,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the (orthogonalized) Forecast Error Variance Decomposition (FEVD) of a Vector
        Autoregression across every ticker: which share of each ticker's forecast error variance
        comes from the shock of each ticker.

        The Forecast Error Variance Decomposition (FEVD) of a Vector Autoregression splits the variance of each
        ticker's forecast error at every horizon into the shares that come from the shock of each ticker. It is built
        from the orthogonalized impulse responses: the share of a shock is the part of the squared responses it
        accounts for.

        The formula for the Forecast Error Variance Decomposition is as follows:

        - Theta_n = Psi_n * P
        - omega_{i,j}(h) = sum(n=0..h-1, Theta_{n,i,j}^2) / sum(m=1..k, sum(n=0..h-1, Theta_{n,i,m}^2))

        Where $$Theta_n$$ are the orthogonalized moving-average matrices of the impulse response function, from the
        moving-average matrices $$Psi_n$$ of the VAR(p) and the Cholesky factor P of its residual covariance,
        $$Theta_{n,i,j}$$ their (i, j) element and k the number of tickers. $$omega_{i,j}(h)$$ is the share of ticker j's
        shock in ticker i's h-step forecast error variance.

        A large own-shock share at short horizons that decays as the horizon grows marks a ticker that is self-driven
        at first and increasingly explained by the rest of the system over time.

        Sims (1980) introduced the decomposition alongside the impulse responses as a way to read a Vector
        Autoregression. The shares are decimals that sum to 1 for every ticker and horizon, so 0.3 for ticker j in
        ticker i's row at horizon 5 says that 30% of the uncertainty of ticker i's five-step forecast comes from
        ticker j's shocks. They answer which tickers matter for which, rather than in which direction, as squared
        responses lose their sign.

        The shares depend on the Cholesky ordering in the same way the orthogonalized impulse responses do: the
        common part of two tickers' shocks within a period is credited entirely to the ticker ordered first, so a
        ticker that comes first looks more influential and one that comes last more dependent than the data alone
        says (Lütkepohl, 2005). For returns that move together on the same day this can dominate the result. The
        generalized decomposition of Pesaran and Shin (1998), on which the Diebold-Yilmaz connectedness rests, avoids
        the ordering at the cost of shares that need rescaling to sum to 1. With returns the shares usually settle
        after a few periods, as the responses die out, so long horizons add little beyond the first ones.

        Also known as: FEVD, variance decomposition.

        For more information, see the following sources:

        - Sims, C.A. (1980). "Macroeconomics and Reality." Econometrica, 48(1), 1-48.
        - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis." Springer.
        - Pesaran, H.H. and Shin, Y. (1998). "Generalized Impulse Response Analysis in Linear Multivariate
          Models." Economics Letters, 58(1), 17-29.

        Referenced against:
        - statsmodels, VARResults.fevd: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.fevd.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to
            "Return".
            lags (int, optional): The VAR order. Defaults to 1.
            periods (int, optional): The forecast horizon to decompose out to.
            Defaults to 10.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Each response ticker's variance-share table (one column per
            shock ticker, rows summing to 1), concatenated side by side under a
            top-level column per response ticker, indexed `1, ..., periods` (horizon).

        Notes:
        - See `get_impulse_response_function`'s `Notes` on the Cholesky ordering --
        the same identifying assumption applies here.
        - The VAR is fitted on every ticker's column (Return by default) with $$p = 1$$ lag by default, and the shares are
          calculated for every horizon $$h = 1$$ up to the number of periods.
        - The model function `time_series_model.get_variance_decomposition` explains the formula in more depth.
        - Related measures: `get_impulse_response_function`, `get_var_forecast`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^VIX", "^GVZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_variance_decomposition(column="Adj Close", periods=20)
        ```

        Which returns:

        |   Horizon |   ^VIX ^VIX        |   ^VIX ^GVZ        |   ^GVZ ^VIX        |   ^GVZ ^GVZ        |
        |----------:|-------------------:|-------------------:|-------------------:|-------------------:|
        |         1 |             1      |             0      |             0.1846 |             0.8154 |
        |         2 |             1      |             0      |             0.194  |             0.806  |
        |         3 |             0.9999 |             0.0001 |             0.2031 |             0.7969 |
        |         4 |             0.9998 |             0.0002 |             0.2119 |             0.7881 |
        |         5 |             0.9997 |             0.0003 |             0.2205 |             0.7795 |
        |         6 |             0.9996 |             0.0004 |             0.2288 |             0.7712 |
        |         7 |             0.9994 |             0.0006 |             0.2369 |             0.7631 |
        |         8 |             0.9992 |             0.0008 |             0.2446 |             0.7554 |
        |         9 |             0.9991 |             0.0009 |             0.2521 |             0.7479 |
        |        10 |             0.9988 |             0.0012 |             0.2593 |             0.7407 |
        |        11 |             0.9986 |             0.0014 |             0.2661 |             0.7339 |
        |        12 |             0.9984 |             0.0016 |             0.2727 |             0.7273 |
        |        13 |             0.9981 |             0.0019 |             0.279  |             0.721  |
        |        14 |             0.9979 |             0.0021 |             0.285  |             0.715  |
        |        15 |             0.9976 |             0.0024 |             0.2907 |             0.7093 |
        |        16 |             0.9974 |             0.0026 |             0.2961 |             0.7039 |
        |        17 |             0.9971 |             0.0029 |             0.3012 |             0.6988 |
        |        18 |             0.9969 |             0.0031 |             0.3061 |             0.6939 |
        |        19 |             0.9966 |             0.0034 |             0.3107 |             0.6893 |
        |        20 |             0.9963 |             0.0037 |             0.3151 |             0.6849 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        returns = self._get_series_column(period, column, tickers)

        var_result = time_series_model.get_var_forecast(
            returns[tickers], lags=lags, forecast_steps=1
        )
        result = time_series_model.get_variance_decomposition(
            var_result, periods=periods
        )

        return apply_rounding(
            time_series_model.variance_decomposition_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_connectedness(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int = 1,
        periods: int = 10,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Diebold-Yilmaz connectedness of the tickers: how much of each ticker's forecast error
        variance comes from shocks to the other tickers, in total, from and to each ticker and between each
        pair.

        Connectedness, as Diebold and Yilmaz define it, measures how much of each series' forecast error variance
        comes from shocks to the other series: in total, from and to each series and between each pair. A Vector
        Autoregression is fitted on the series, and its Generalized Forecast Error Variance Decomposition (Pesaran and
        Shin, 1998) at a horizon is read as a network: the share in row i and column j is how much ticker j transmits
        to ticker i. Unlike the orthogonalized variance decomposition, the generalized decomposition does not depend
        on the order of the tickers. On returns it measures return spillovers, on volatilities volatility spillovers.

        The formula for the connectedness is as follows:

        - theta_{i,j}(H) = sum(h=0..H-1, (e_i' * Psi_h * Sigma * e_j)^2) / (sigma_{j,j} * sum(h=0..H-1, e_i' * Psi_h * Sigma * Psi_h' * e_i))
        - S_{i,j}(H) = theta_{i,j}(H) / sum(j=1..N, theta_{i,j}(H))
        - From Others_i = sum(j=1..N, S_{i,j}(H)) - S_{i,i}(H)
        - To Others_j = sum(i=1..N, S_{i,j}(H)) - S_{j,j}(H)
        - Net_i = To Others_i - From Others_i
        - Total Connectedness = sum(i=1..N, From Others_i) / N

        Where $$Psi_h$$ are the moving-average matrices of the VAR ($$Psi_0 = I$$), $$Sigma$$ the residual covariance
        matrix with diagonal $$sigma_{j,j}$$, $$e_i$$ the i-th unit vector, $$S_{i,j}(H)$$ the normalized share, H the
        horizon and N the number of tickers.

        Every value is a decimal: a total connectedness of 0.45 means 45% of the forecast error variance comes from
        shocks to other tickers. A total connectedness that rises sharply marks a crisis, when shocks travel between
        markets; a positive net connectedness marks a transmitter of shocks and a negative one a receiver.

        For more information about the method, see the following papers:

        - Diebold, F.X. and Yilmaz, K. (2009). "Measuring Financial Asset Return and Volatility Spillovers,
        with Application to Global Equity Markets." The Economic Journal, 119(534), 158-171.
        - Diebold, F.X. and Yilmaz, K. (2012). "Better to Give than to Receive: Predictive Directional
        Measurement of Volatility Spillovers." International Journal of Forecasting, 28(1), 57-66.
        - Diebold, F.X. and Yilmaz, K. (2014). "On the Network Topology of Variance Decompositions: Measuring
        the Connectedness of Financial Firms." Journal of Econometrics, 182(1), 119-134.
        - Pesaran, H.H. and Shin, Y. (1998). "Generalized Impulse Response Analysis in Linear Multivariate
        Models." Economics Letters, 58(1), 17-29.

        Also known as: spillover index, Diebold-Yilmaz spillover table.

        Shares similar logic:
        - statsmodels, VARResults.ma_rep: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.ma_rep.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to "Return".
            lags (int, optional): The VAR order. Defaults to 1.
            periods (int, optional): The forecast horizon H. Defaults to 10.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the tickers modeled
            jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The connectedness table of Diebold and Yilmaz: the pairwise shares (receiving ticker
            in the rows, transmitting ticker in the columns) with a "From Others" column and "To Others" and
            "Net" rows. The total connectedness is where the "To Others" row meets the "From Others" column.

        Notes:
        - The VAR uses the dates every ticker has a value on, and is the one of `get_var_forecast`.
        - The generalized decomposition is checked against one built from statsmodels' VAR moving-average
        matrices and residual covariance, which agree to machine precision.
        - The VAR is fitted on every ticker's column (Return by default) with 1 lag by default, and H is the number of
          periods (10 by default).
        - Related measures: `get_variance_decomposition`, `get_rolling_connectedness`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JPM", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_connectedness()
        ```

        Which returns:

        |           |   AAPL |    MSFT |     JPM |     XOM |   From Others |
        |:----------|-------:|--------:|--------:|--------:|--------------:|
        | AAPL      | 0.6385 |  0.2579 |  0.0771 |  0.0265 |        0.3615 |
        | MSFT      | 0.2691 |  0.6597 |  0.0644 |  0.0068 |        0.3403 |
        | JPM       | 0.0893 |  0.0725 |  0.7402 |  0.0979 |        0.2598 |
        | XOM       | 0.0314 |  0.0061 |  0.1124 |  0.8501 |        0.1499 |
        | To Others | 0.3898 |  0.3365 |  0.2539 |  0.1312 |        0.2778 |
        | Net       | 0.0283 | -0.0038 | -0.0058 | -0.0187 |               |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        data = self._get_series_column(period, column, tickers)

        var_result = time_series_model.get_var_forecast(
            data[tickers], lags=lags, forecast_steps=1
        )
        result = time_series_model.get_connectedness(var_result, periods=periods)

        return apply_rounding(
            time_series_model.connectedness_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    @transform_result
    def get_rolling_connectedness(
        self,
        period: str | None = None,
        column: str = "Return",
        lags: int = 1,
        periods: int = 10,
        window: int = 200,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Diebold-Yilmaz connectedness of the tickers over a rolling window: how the total
        connectedness and each ticker's net connectedness move over time.

        Rolling connectedness follows the Diebold-Yilmaz connectedness of the tickers over time: how the total
        connectedness and each ticker's net connectedness move. Every window of observations gets its own Vector
        Autoregression and its own Generalized Forecast Error Variance Decomposition, dated by the last observation of
        the window, so a value only uses data up to its date. Diebold and Yilmaz (2012) use 200-day windows and a
        10-day horizon.

        The formula for the rolling connectedness is as follows:

        - Total Connectedness_t = sum(i=1..N, sum(j=1..N, S_{i,j,t}(H)) - S_{i,i,t}(H)) / N
        - Net_{i,t} = sum(j=1..N, S_{j,i,t}(H) - S_{i,j,t}(H))

        Where $$S_{i,j,t}(H)$$ is the normalized generalized variance share of ticker i's H-step forecast error variance
        due to shocks to ticker j, from the VAR fitted on the window of observations up to t, and N the number of
        tickers. The Total Connectedness and the Net Connectedness are decimals.

        A total connectedness that jumps marks a period in which shocks travel between the tickers (2008 in Diebold and
        Yilmaz, 2012);
        a ticker whose net connectedness turns positive becomes a transmitter of shocks.

        For more information about the method, see the following papers:

        - Diebold, F.X. and Yilmaz, K. (2012). "Better to Give than to Receive: Predictive Directional
        Measurement of Volatility Spillovers." International Journal of Forecasting, 28(1), 57-66.
        - Pesaran, H.H. and Shin, Y. (1998). "Generalized Impulse Response Analysis in Linear Multivariate
        Models." Economics Letters, 58(1), 17-29.

        Also known as: rolling spillover index, dynamic connectedness.

        Shares similar logic:
        - statsmodels, VARResults.ma_rep: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.ma_rep.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to "Return".
            lags (int, optional): The VAR order. Defaults to 1.
            periods (int, optional): The forecast horizon H. Defaults to 10.
            window (int, optional): The number of observations of every VAR fit. Defaults to 200.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the tickers modeled
            jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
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
            pd.DataFrame: The total connectedness in the "Total" column and each ticker's net connectedness in
            a column named after it, one row per window end date.

        Notes:
        - Every date fits a VAR and decomposes it, which takes a few thousandths of a second, so five years of
        daily data take about ten seconds.
        - Every window holds 200 observations by default, and its VAR is fitted on every ticker's column (Return by
          default) with 1 lag by default, with H the number of periods (10 by default).
        - Related measures: `get_connectedness`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JPM", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_rolling_connectedness().tail()
        ```

        Which returns:

        |            |   Total |   AAPL |   MSFT |    JPM |     XOM |
        |:-----------|--------:|-------:|-------:|-------:|--------:|
        | 2025-12-24 |  0.4027 | 0.0403 | 0.0093 | 0.0237 | -0.0734 |
        | 2025-12-26 |  0.4015 | 0.041  | 0.0083 | 0.0233 | -0.0726 |
        | 2025-12-29 |  0.3938 | 0.0409 | 0.0066 | 0.0225 | -0.0699 |
        | 2025-12-30 |  0.3948 | 0.0408 | 0.0098 | 0.0223 | -0.0728 |
        | 2025-12-31 |  0.3954 | 0.0401 | 0.0097 | 0.0233 | -0.0731 |
        """
        period = period if period else "daily"
        validate_window("window", window, minimum=2)
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        data = self._get_series_column(period, column, tickers)

        result = time_series_model.get_rolling_connectedness(
            data[tickers], lags=lags, periods=periods, window=window
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_vecm_forecast(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        lags: int = 1,
        forecast_steps: int = 5,
        significance: float = 0.05,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Vector Error Correction Model (VECM) across every (cointegrated) ticker and forecast
        it: how the prices move back towards their long-run equilibrium while following their
        short-run dynamics.

        A Vector Error Correction Model (VECM) describes prices that are cointegrated: each wanders on its own, but a
        combination of them returns to a long-run equilibrium. It keeps a VAR's short-run dynamics while also letting
        each asset's price change react to how far the system sits from that equilibrium, the cointegrating
        relationships among the tickers.

        The formula for the Vector Error Correction Model is as follows:

        - Delta Y_t = alpha * beta' * Y(t-1) + sum(i=1..k, Gamma_i * Delta Y(t-i)) + c + epsilon_t

        Where $$Y_t$$ holds every ticker's level and $$Delta Y_t$$ its change, $$beta' * Y(t-1)$$ are the deviations from
        the cointegrating relations, $$alpha$$ how strongly each price reacts to them, $$Gamma_i$$ the short-run
        coefficients of k lags and c a constant outside the cointegrating relation (an unrestricted constant), fitted by
        Maximum Likelihood. The rank r, the number of columns of alpha and beta, is the number of leading Johansen trace
        statistics (with a constant and the lagged differences) that exceed their critical value at the significance
        level, at least one. The forecast runs the fitted recursion forward, in levels.

        Engle and Granger (1987) showed that cointegrated series always have such an error-correction form, and
        Johansen (1988, 1991) gave the maximum likelihood estimates of alpha and beta and the trace test that sets the
        rank. Reading the result starts from alpha: a ticker with a large adjustment coefficient does the correcting
        when the system is away from equilibrium, while one with an adjustment close to zero leads and the others
        follow it. A forecast from a VECM therefore bends back towards the equilibrium relation, unlike a forecast of
        each price on its own, and the further the latest prices sit from that relation, the stronger the pull in the
        first steps.

        The model stands or falls with the cointegration. The trace test has low power in short samples and is
        sensitive to the lag length and the deterministic terms, so the rank, and with it the forecast, can change
        with a few more observations or one more lag; a relation found in one window can break in the next, as when a
        merger, index change or change in business model separates two stocks that moved together before. With the
        rank r, any r combinations of the cointegrating vectors describe the same equilibrium, so the individual
        coefficients of beta are only meaningful after a normalization. The model is fitted on price levels, not
        returns, so the input needs to be the levels of series that are themselves non-stationary; for tickers that
        are not cointegrated, a Vector Autoregression on their returns is the model to use.

        Also known as: VECM, vector error correction model.

        For more information, see the following papers:

        - Johansen, S. (1988). "Statistical Analysis of Cointegration Vectors." Journal of Economic
          Dynamics and Control, 12(2-3), 231-254.

        - Engle, R.F. and Granger, C.W.J. (1987). "Co-integration and Error Correction: Representation,
          Estimation, and Testing." Econometrica, 55(2), 251-276.
        - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian
          Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.

        Referenced against:
        - statsmodels, VECM: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.VECM.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to model. Defaults to
            "Adj Close" -- a VECM needs price LEVELS (non-stationary, cointegrated
            series), not returns, the same input `get_johansen_cointegration` expects.
            lags (int, optional): The number of lagged first differences to
            include as short-run dynamics. Defaults to 1.
            forecast_steps (int, optional): The number of periods ahead to forecast.
            Defaults to 5.
            significance (float, optional): The significance level (one of 0.01, 0.05,
            0.10) at which the Johansen trace test determines the cointegrating rank.
            Defaults to 0.05.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers modeled jointly. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The `forecast_steps`-ahead forecast, on the price-level
            scale, one column per ticker, indexed `1, ..., forecast_steps` (periods
            ahead).

        Raises:
            ValueError: If the Johansen test does not reject a cointegrating rank of 0
            for the Toolkit instance's tickers at `significance` -- a VECM is not
            appropriate for non-cointegrated assets; use `get_var_forecast` on their
            returns instead.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - $$Y_t$$ is every ticker's column level (Adj Close by default), with $$k = 1$$ lag and a significance level of 5%
          by default.
        - The model is fitted with statsmodels' VECM. The model function `time_series_model.get_vecm_forecast` explains
          the formula, the estimation and its verification in more depth, and the cointegrating relationships come
          from `cointegration_model.get_johansen_cointegration`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GOOGL", "GOOG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # The two share classes of Alphabet are cointegrated: their prices cannot drift apart.
        toolkit.econometrics.get_vecm_forecast()
        ```

        Which returns:

        |   Step |   GOOGL |    GOOG |
        |-------:|--------:|--------:|
        |      1 | 312.569 | 313.359 |
        |      2 | 312.75  | 313.56  |
        |      3 | 312.929 | 313.753 |
        |      4 | 313.109 | 313.948 |
        |      5 | 313.288 | 314.142 |
        """
        period = period if period else "daily"
        tickers = self._get_tickers(include_benchmark=include_benchmark)
        prices = self._get_series_column(period, column, tickers)

        result = time_series_model.get_vecm_forecast(
            prices[tickers],
            lags=lags,
            forecast_steps=forecast_steps,
            significance=significance,
        )

        return result["forecast"].pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_forecast_error(
        self,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        method: Literal["rmse", "mae"] = "rmse",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the forecast error between every pair of tickers: how far apart the two series
        are in a typical period, as the Root Mean Squared Error or the Mean Absolute Error.

        A forecast error measure sums up how far a forecast lies from the values it forecasts in one number, in the
        units of the series itself. Here it compares two tickers directly, one taken as the forecast of the other: a
        simple, tracking-error style measure of how closely two series move together, such as a fund and its index or
        two listings of the same asset. A lower value means the two series track each other more closely. On returns the
        measure is per period, so a daily value is multiplied by the square root of 252 to annualize it, as a tracking
        error is; on prices it stays in price units and has no annual equivalent.

        The Root Mean Squared Error (RMSE) is the square root of the average squared difference between a series and its
        forecast, here a second ticker. It is the forecast error measure that least squares minimizes.

        The formula for the Root Mean Squared Error is as follows:

        - RMSE = sqrt(sum(t=1..n, (a_t - b_t)^2) / n)

        Where $$a_t$$ and $$b_t$$ are the values of the two series on the n dates where both have one. For a fund
        against its index it comes close to the tracking error but is not the same: the tracking error is the standard
        deviation of the return differences, which leaves out their average, while the Root Mean Squared Error includes
        it.

        A lower Root Mean Squared Error means the two series stayed closer together in the typical period, and zero
        means they were identical over the dates. Because the differences are squared, a few large gaps can dominate
        it: the RMSE is never smaller than the MAE, and a gap well above the MAE shows that.

        The Mean Absolute Error (MAE) is the average absolute difference between a series and its forecast, here a second
        ticker: every difference counts in proportion to its size.

        The formula for the Mean Absolute Error is as follows:

        - MAE = sum(t=1..n, abs(a_t - b_t)) / n

        Where $$a_t$$ and $$b_t$$ are the values of the two series on the n dates where both have one.

        A lower Mean Absolute Error means the two series stayed closer together, as the average gap in the units of the
        series, and it is less sensitive to occasional outliers than the RMSE. Read it as the typical gap between the
        two series, and read the RMSE next to it, since the gap between the two shows how uneven the differences are.

        For more information, see the following paper:

        - Root Mean Squared Error, Mean Absolute Error: Hyndman, R.J. and Koehler, A.B. (2006). "Another Look at
        Measures of Forecast Accuracy." International Journal of Forecasting, 22(4), 679-688.

        Also known as:
        - Root Mean Squared Error: RMSE, RMSD, root mean squared deviation
        - Mean Absolute Error: MAE

        Referenced against:
        - statsmodels, rmse (Root Mean Squared Error): https://www.statsmodels.org/stable/generated/statsmodels.tools.eval_measures.rmse.html
        - statsmodels, meanabs (Mean Absolute Error): https://www.statsmodels.org/stable/generated/statsmodels.tools.eval_measures.meanabs.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to compare. Defaults to
            "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
            tickers paired up. Defaults to False.
            method (str, optional): The error measure. Options are: "rmse" (Root Mean Squared
            Error), "mae" (Mean Absolute Error). Defaults to "rmse".
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The RMSE or the MAE (named "RMSE" or "MAE"), indexed by unordered
            `(Ticker A, Ticker B)` pair.

        Notes:
        - The series $$a_t$$ and $$b_t$$ are the two tickers' `column` (Return by default).
        - The tracking error is `Performance.get_tracking_error`. To evaluate a forecasting model (ARIMA,
          VAR or exponential smoothing) rather than one asset as a naive forecast of another, use
          `get_out_of_sample_validation`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["IVV", "VOO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_forecast_error(include_benchmark=True)
        ```

        Which returns:

        |     |           |   RMSE |
        |:----|:----------|-------:|
        | IVV | VOO       | 0.0004 |
        | IVV | Benchmark | 0.0009 |
        | VOO | Benchmark | 0.001  |
        """
        check_option("method", method, ("rmse", "mae"))

        period = period if period else "daily"
        returns = self._get_series_column(period, column)

        error = (
            forecast_evaluation_model.get_mae
            if method == "mae"
            else forecast_evaluation_model.get_rmse
        )
        values = {
            (ticker_a, ticker_b): error(returns[ticker_a], returns[ticker_b])
            for ticker_a, ticker_b in self._all_unordered_pairs(
                include_benchmark=include_benchmark
            )
        }

        name = method.upper()

        if not values:
            raise InvalidArgumentError(
                f"The {name} compares two series, a forecast and the actual values, so it "
                "needs at least two tickers (or include_benchmark=True for the benchmark)."
            )

        result = pd.Series(values, name=name)
        result.index = result.index.set_names(["Ticker A", "Ticker B"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_out_of_sample_validation(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        model: str = "arima",
        train_fraction: float = 0.8,
        p: int = 1,
        d: int = 1,
        q: int = 1,
        add_constant: bool = True,
        lags: int = 1,
        other_tickers: list[str] | None = None,
        method: str = "simple",
        seasonal_periods: int | None = None,
        confidence: float = 0.95,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the out-of-sample forecast error of an ARIMA, VAR or exponential smoothing forecast of every
        ticker: its RMSE and MAE on a holdout the model was not fitted on, next to those of the naive forecast,
        and for exponential smoothing how often its prediction interval held.

        Out-of-sample validation measures how well a model forecasts data it was not fitted on. The model is fitted
        only on a training portion of the history and forecasts the held-out remainder, and the forecast is scored
        against what actually happened with the Root Mean Squared Error (RMSE) and the Mean Absolute Error (MAE).
        The same holdout is also forecast with the naive forecast, the last value of the training sample for every
        step, and the errors of the model are divided by those of the naive forecast.

        The model is either an ARIMA fitted on each ticker's own training series, a VAR fitted on the training
        series of each ticker together with the other tickers, of which only the ticker's own forecast is scored
        against its holdout, or one of the exponential smoothing methods or the Theta method, fitted on each ticker's
        own training series.

        The exponential smoothing methods and the Theta method also give a prediction interval, which is meant to
        contain the realized value with a given confidence. Two more rows say whether it did: the Coverage, the share
        of the holdout within the interval, and the Interval Score, the average width of the interval plus a penalty
        for every value outside it.

        The formula for the out-of-sample validation is as follows:

        - Training Size = floor(`train_fraction` * n)
        - RMSE = sqrt(sum((Y_t - hat(Y_t))^2) / H)
        - MAE = sum(abs(Y_t - hat(Y_t))) / H
        - Naive RMSE = sqrt(sum((Y_t - Y_T)^2) / H)
        - Naive MAE = sum(abs(Y_t - Y_T)) / H
        - Relative RMSE = RMSE / Naive RMSE
        - Relative MAE = MAE / Naive MAE
        - Miss_t = max(L_t - Y_t, Y_t - U_t, 0)
        - Coverage = sum(1 - sign(Miss_t)) / H_b
        - Interval Score = sum(U_t - L_t + 2 * Miss_t / (1 - c)) / H_b

        Where n is the number of observations, the training sample the first of them, $$Y_t$$ the level of the series,
        $$Y_T$$ its last value in the training sample and $$hat(Y_t)$$ the H-step forecast of the model fitted on the
        training sample only, over the remaining H observations of the holdout, over which all sums run. $$L_t$$ and
        $$U_t$$ are the lower and upper bound of the prediction interval, $$Miss_t$$ is how far the level lies outside
        them and c is the confidence of the interval. The Coverage
        and Interval Score run over the $$H_b$$ observations of the holdout that have both bounds.

        The errors are in the units of the series, and a lower value means a more accurate forecast.

        The Relative RMSE and Relative MAE say whether the model was worth using here: below 1 it was closer to the
        holdout than the naive forecast, above 1 it was further away, and 1 means it did equally well. It is one test
        on one holdout, forecast from a single date, so a ratio below 1 does not prove that the model forecasts better
        in general: for a random walk no forecast is better on average than its last value, yet a single holdout can
        still favour a model. The ratio is not the Mean Absolute Scaled Error (MASE), which divides by the average
        one-step error of the naive forecast within the training sample.

        For a price the naive forecast says that the price stays as it is, the forecast of a random walk without a
        drift. For returns it repeats the last return of the training sample, which is mostly noise and an easy
        forecast to beat: when returns are independent, its mean squared error is on average about twice that of
        forecasting their average. A ratio below 1 on returns therefore says little.

        The Coverage is a fraction to hold against the confidence of the interval: well below it the interval was too narrow, so the
        model was too sure of itself, and well above it the interval was wider than needed. A wide interval always
        holds, which the Interval Score corrects for: it is in the units of the series and lower is better. A miss
        weighs more the higher the confidence, so compare scores only at the same confidence. The steps of one
        holdout are not independent, as a price that leaves the interval tends to stay outside it for a while, so the
        Coverage of a single holdout can be far from the confidence by chance.

        Also known as: hold-out validation, train/test split validation.

        For more information, see the following papers:

        - Tashman, L.J. (2000). "Out-of-Sample Tests of Forecasting Accuracy: An Analysis and Review."
          International Journal of Forecasting, 16(4), 437-450.
        - Hyndman, R.J. and Koehler, A.B. (2006). "Another Look at Measures of Forecast Accuracy."
          International Journal of Forecasting, 22(4), 679-688.
        - Hyndman, R.J. and Athanasopoulos, G. (2021). "Forecasting: Principles and Practice." 3rd edition, OTexts.
          https://otexts.com/fpp3/toolbox.html
        - Gneiting, T. and Raftery, A.E. (2007). "Strictly Proper Scoring Rules, Prediction, and Estimation."
          Journal of the American Statistical Association, 102(477), 359-378.

        Referenced against:
        - statsmodels, VAR: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.html
        - statsmodels, rmse: https://www.statsmodels.org/stable/generated/statsmodels.tools.eval_measures.rmse.html
        - statsmodels, meanabs: https://www.statsmodels.org/stable/generated/statsmodels.tools.eval_measures.meanabs.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to validate. Defaults
            to "Adj Close".
            model (str, optional): The forecasting model. Options are: "arima" (ARIMA), "var"
            (Vector Autoregression), "exponential_smoothing" (exponential smoothing or the
            Theta method, see `method`). Defaults to "arima".
            train_fraction (float, optional): The fraction of observations used for
            training; the remainder is the holdout. Defaults to 0.8.
            p (int, optional): The ARIMA autoregressive order (`model="arima"` only).
            Defaults to 1.
            d (int, optional): The ARIMA differencing order (`model="arima"` only).
            Defaults to 1.
            q (int, optional): The ARIMA moving-average order (`model="arima"` only).
            Defaults to 1.
            add_constant (bool, optional): Whether the ARIMA model estimates a
            free intercept (`model="arima"` only). Defaults to True.
            lags (int, optional): The VAR order (`model="var"` only). Defaults to 1.
            other_tickers (list[str] | None, optional): The other assets to include in
            the VAR system alongside the ticker being validated (`model="var"` only).
            Defaults to None, meaning every other ticker in the Toolkit instance.
            method (str, optional): The smoothing method (`model="exponential_smoothing"` only), as in
            `get_exponential_smoothing_forecast`. Options are: "simple", "holt", "damped",
            "holt_winters", "theta". Defaults to "simple".
            seasonal_periods (int | None, optional): The periods in a season of the "holt_winters"
            and "theta" methods (`model="exponential_smoothing"` only). Defaults to None, which
            takes a year of observations from the spacing of the dates.
            confidence (float, optional): The confidence of the prediction interval
            (`model="exponential_smoothing"` only). Defaults to 0.95.
            include_benchmark (bool, optional): Whether to include "Benchmark" among
            the tickers validated (and, for `model="var"`, among the default
            `other_tickers`). Defaults to False.
            rounding (int | None, optional): The number of decimals to round the
            results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: `RMSE`, `MAE`, `Holdout Observations`, `Naive RMSE`, `Naive MAE`,
            `Relative RMSE` and `Relative MAE`, one column per ticker. The relative errors
            are NaN when the naive error is 0. With `model="exponential_smoothing"` the rows
            `Coverage` and `Interval Score` follow. With that model and `model="arima"` each ticker
            uses its own history and a ticker without enough data has an empty (NaN) column.

        Raises:
            ValueError: If `model` or `method` is not one of its options, `confidence` is not
            between 0 and 1, or (for `model="var"`) fewer than 2 tickers are available to form
            a VAR system.

        Notes:
        - Requires statsmodels for the ARIMA model, the default, and exponential smoothing; the VAR model does not
        (`pip install financetoolkit[econometrics]`).
        - The training sample is the first 80% by default of the column level (Adj Close by default). The ARIMA model
          (`time_series_model.get_arima_forecast`) is an ARIMA(1, 1, 1) by default, with p, d, q and `add_constant` as in
          `get_arima_forecast`. The VAR model (`time_series_model.get_var_forecast`) has the order lags and uses
          `other_tickers`, by default every other ticker in the Toolkit instance. The exponential smoothing model
          (`smoothing_model.get_exponential_smoothing_forecast`) uses `method`, `seasonal_periods` and `confidence`.
        - The ARIMA and VAR forecasts come without a prediction interval, so they have no Coverage or Interval Score.
        - The model function `forecast_evaluation_model.get_out_of_sample_validation` is the general harness. It takes a
          Python callable, which cannot pass through the MCP-facing tool layer, so the choice between the models
          is fixed here.
        - With the VAR model the training sample, and so its last value, is taken from the dates all its series have.
        - Related measures: `get_arima_forecast`, `get_var_forecast`, `get_exponential_smoothing_forecast`,
          `get_forecast_error`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "ETHUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_out_of_sample_validation()
        ```

        Which returns:

        |                      |     BTCUSD |    ETHUSD |
        |:---------------------|-----------:|----------:|
        | RMSE                 | 11424.9    | 1003.11   |
        | MAE                  |  9896.95   |  842.368  |
        | Holdout Observations |   366      |  366      |
        | Naive RMSE           | 14784.8    |  913.136  |
        | Naive MAE            | 12430.4    |  777.438  |
        | Relative RMSE        |     0.7727 |    1.0985 |
        | Relative MAE         |     0.7962 |    1.0835 |
        """
        period = period if period else "daily"
        # Every series at its own observations: the ARIMA validation drops the missing
        # values per series and the VAR branch aligns its own system with dropna below.
        prices = self._get_series_column(period, column)

        tickers = self._get_tickers(include_benchmark=include_benchmark)

        check_option("model", model, ("arima", "var", "exponential_smoothing"))
        if model == "exponential_smoothing":
            check_option("method", method, smoothing_model.SMOOTHING_METHODS)
            validate_alpha(1 - confidence)

        columns = {}
        for ticker in tickers:
            if model == "arima":
                # As in get_arima_forecast, a ticker without enough data of its own
                # gets an empty column instead of failing the other tickers.
                try:
                    columns[ticker] = (
                        forecast_evaluation_model.get_out_of_sample_validation(
                            prices[ticker],
                            time_series_model.get_arima_forecast,
                            train_fraction=train_fraction,
                            p=p,
                            d=d,
                            q=q,
                            add_constant=add_constant,
                        )
                    )
                except InvalidArgumentError:
                    raise
                except ValueError as error:
                    logger.warning("No ARIMA validation for %s: %s", ticker, error)
                continue

            if model == "exponential_smoothing":
                series = prices[ticker].dropna()
                try:
                    columns[ticker] = (
                        forecast_evaluation_model.get_out_of_sample_validation(
                            series,
                            smoothing_model.get_exponential_smoothing_forecast,
                            train_fraction=train_fraction,
                            method=method,
                            seasonal_periods=(
                                get_seasonal_periods(series.index, seasonal_periods)
                                if method in ["holt_winters", "theta"]
                                else None
                            ),
                            confidence=confidence,
                        )
                    )
                except InvalidArgumentError:
                    raise
                except ValueError as error:
                    logger.warning(
                        "No exponential smoothing validation for %s: %s", ticker, error
                    )
                continue

            ticker_other_tickers = (
                other_tickers
                if other_tickers is not None
                else [
                    other_ticker for other_ticker in tickers if other_ticker != ticker
                ]
            )

            if not ticker_other_tickers:
                raise InvalidArgumentError(
                    "other_tickers must be provided (and non-empty) when model='var' "
                    "-- a VAR needs at least one other series to model jointly with "
                    "each ticker."
                )

            system = prices[[ticker, *ticker_other_tickers]].dropna()
            columns[ticker] = forecast_evaluation_model.get_out_of_sample_validation(
                system[ticker],
                lambda train, forecast_steps: time_series_model.get_var_forecast(
                    system.iloc[: len(train)], lags=lags, forecast_steps=forecast_steps
                )["forecast"][ticker],
                train_fraction=train_fraction,
            )

        if not columns:
            raise ValueError("None of the tickers has enough data to fit the model.")

        result = pd.DataFrame(columns).reindex(columns=tickers)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_berkowitz_test(
        self,
        period: str | None = None,
        model: str = "garch",
        alpha: float | None = None,
        window: int | None = None,
        lambda_: float = 0.94,
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Berkowitz's likelihood ratio test of the one-period-ahead density forecasts of a return model:
        whether the forecast distributions match the returns in mean, variance and independence.

        Berkowitz's test asks whether the one-period-ahead density forecasts of a return model are right: the null
        hypothesis is that the forecast distributions match the returns in mean, variance and independence, the
        alternative that they do not. A Value at Risk backtest only looks at one quantile, while a density forecast
        says how likely every return is.

        The test transforms each realized return with the distribution function of its forecast (the probability
        integral transform, PIT), which is uniform and independent over time when the forecasts are right. It takes
        the normal quantile of the PITs and tests with a likelihood ratio whether those are independent standard
        normal. With a tail probability, only the tail below that quantile is tested, the part a Value at Risk at that
        level depends on.

        The formula for the Berkowitz test, with the default GARCH model and daily returns, for which the window is
        504, is as follows:

        - PIT_t = F((Return_t - Mu) / Volatility_t)
        - z_t = Phi_inv(PIT_t)
        - z_t - mu = rho * (z(t-1) - mu) + epsilon_t
        - Berkowitz Statistic = -2 * (ln(L(0, 1, 0)) - ln(L(hat(mu), hat(sigma), hat(rho))))
        - Berkowitz Statistic_alpha = -2 * (ln(L(0, 1)) - ln(L(hat(mu), hat(sigma))))

        Where F is the distribution function of the standardized innovations with their fitted Shape and Skew, Mu the mean
        and $$Volatility_t$$ the volatility forecast, $$Phi_inv$$ the standard normal quantile function, $$epsilon_t$$
        normal with mean 0 and variance $$sigma^2$$, L the exact Gaussian AR(1) likelihood and $$alpha$$ the tail
        probability. The PITs come from a GARCH(1, 1) with normal innovations fitted on the 504 returns before t, refitted
        every 21 returns. The Berkowitz Statistic is compared with a chi-squared distribution with 3 degrees of freedom.
        With alpha, every $$z_t$$ above $$q = Phi_inv(alpha)$$ is censored at q, the AR(1) term is left out and the
        statistic is compared with a chi-squared distribution with 2 degrees of freedom.

        A low p-value rejects the forecasts: a mean away from 0 means they are biased, a standard deviation above 1
        that they understate the risk and an autocorrelation that they miss its dynamics.

        For more information about the method, see the following papers:

        - Berkowitz, J. (2001). "Testing Density Forecasts, With Applications to Risk Management." Journal of
        Business & Economic Statistics, 19(4), 465-474.
        - Diebold, F.X., Gunther, T.A. and Tay, A.S. (1998). "Evaluating Density Forecasts with Applications to
        Financial Risk Management." International Economic Review, 39(4), 863-883.

        Also known as: density forecast test, PIT test, Berkowitz LR test.

        Referenced against:
        - statsmodels, ARIMA: https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html

        Shares similar logic:
        - rugarch (R), BerkowitzTest: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L327

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly or yearly).
            Defaults to "daily".
            model (str, optional): The density forecast. Options are: "garch" (GARCH-family model),
            "gaussian" (rolling normal), "ewma" (RiskMetrics EWMA). Defaults to "garch".
            alpha (float | None, optional): The tail probability of the tail test. Defaults to None, which tests
            the whole density.
            window (int | None, optional): The number of returns of every window or GARCH fit, at least 100
            for the GARCH model (a GARCH fit needs at least 100 returns) and 2 otherwise. Defaults to None,
            which uses two years of observations with a minimum of 100 for "garch" (504 daily returns) and
            a year with a minimum of 20 for "gaussian".
            lambda_ (float, optional): The decay factor of model="ewma". Defaults to 0.94.
            refit_every (int, optional): The number of returns between two GARCH fits. Defaults to 21.
            garch_method (str, optional): The GARCH variance model. Options are: "garch" (GARCH(1, 1)), "gjr"
            (GJR-GARCH(1, 1, 1)), "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)),
            "tgarch" (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
            (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            garch_distribution (str, optional): The GARCH innovation distribution. Options are: "normal"
            (normal), "t" (Student-t), "skewt" (skewed Student-t of Hansen), "skewt_fernandez_steel" (skewed
            Student-t of Fernández and Steel), "ged" (generalized error distribution), "johnson_su" (Johnson
            SU). Defaults to "normal".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets tested. Defaults
            to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Berkowitz statistic, its p-value, the fitted Mean, Standard Deviation and
            Autocorrelation (NaN for the tail test) of z, the number of observations and, with `alpha`, of
            tail observations, per asset.

        Notes:
        - Every forecast only uses the returns before it, and each asset uses its own return history.
        - Unlike rugarch's BerkowitzTest, which fits the AR(1) by least squares, conditional on the first
        observation, the statistic here maximizes the exact likelihood of the paper, which differs by about 1%
        of the statistic on 800 observations.
        - A GARCH fit takes one to five seconds per asset and every refit a fraction of a second.
        - The Gaussian model uses a normal distribution with the mean and standard deviation (with $$n - 1$$ in the
          denominator) of the window of returns before t, and the EWMA model a normal distribution with mean zero and the
          RiskMetrics variance with the decay lambda_.
        - The model function `forecast_evaluation_model.get_berkowitz_test` gives the exact Gaussian AR(1) likelihood L.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2019-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_berkowitz_test()
        ```

        Which returns:

        |                     |       QQQ |       TLT |       GLD |
        |:--------------------|----------:|----------:|----------:|
        | Berkowitz Statistic |    4.4634 |    4.3325 |    3.7421 |
        | P-Value             |    0.2156 |    0.2277 |    0.2907 |
        | Mean                |   -0.0436 |   -0.0164 |    0.0396 |
        | Standard Deviation  |    1.0289 |    0.9626 |    1.0267 |
        | Autocorrelation     |   -0.0018 |   -0.0193 |    0.0017 |
        | Observations        | 1255      | 1255      | 1255      |
        """
        if alpha is not None:
            validate_alpha(alpha)
        period = period if period else "daily"

        check_period(period, PERIODS)
        check_option("model", model, ("garch", "gaussian", "ewma"))

        validate_window(
            "window", window, MINIMUM_GARCH_WINDOW if model == "garch" else 2
        )
        window = (
            window
            if window is not None
            else (
                _garch_window_size(period)
                if model == "garch"
                else max(PERIODS_PER_YEAR[period], 20)
            )
        )
        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )
        # A ticker whose forecasts cannot be evaluated (a constant series has no volatility to
        # fit) is left out instead of failing the other tickers.
        tests = {}
        for ticker in returns.columns:
            try:
                pit = forecast_evaluation_model.get_probability_integral_transform(
                    returns[ticker],
                    model,
                    window,
                    lambda_,
                    refit_every,
                    garch_method,
                    garch_distribution,
                )
                tests[ticker] = forecast_evaluation_model.get_berkowitz_test(pit, alpha)
            except InvalidArgumentError:
                # A mistake in the call is not a reason to skip a ticker.
                raise
            except ValueError as error:
                logger.warning("No Berkowitz test for %s: %s", ticker, error)

        if not tests:
            raise ValueError(
                "None of the tickers has returns to evaluate forecasts on."
            )

        result = pd.DataFrame(tests)

        if alpha is None:
            result = result.drop(index="Tail Observations")

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_hong_li_test(
        self,
        period: str | None = None,
        model: str = "garch",
        lags: int = 4,
        window: int | None = None,
        lambda_: float = 0.94,
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the nonparametric density forecast test of Hong and Li: whether the one-period-ahead forecast
        densities of a return model have the right shape and capture the dependence of the returns.

        The nonparametric density forecast test of Hong and Li asks whether the one-period-ahead forecast densities of
        a return model have the right shape and capture the dependence of the returns: the null hypothesis is that the
        probability integral transforms (PITs) of the returns are independent and uniform on (0, 1), the alternative
        that they are not. Where the Berkowitz test checks the mean, variance and first autocorrelation of the normal
        quantiles of the PITs, this test looks at their whole joint density.

        Under correct density forecasts every pair of a PIT and the PIT j periods before it is spread evenly over the
        unit square. The test estimates the joint density of those pairs with a kernel and measures how far it is from
        flat, for every lag: a forecast density of the wrong shape (too thin tails, a missed skew) and dependence the
        model misses (volatility clustering it does not follow) both move it away.

        The formula for the Hong-Li test, with the default GARCH model and daily returns, for which the window is 504,
        is as follows:

        - PIT_t = F((Return_t - Mu) / Volatility_t)
        - g_j(x_1, x_2) = sum(K_h(x_1, PIT_t) * K_h(x_2, PIT(t-j))) / (n - j)
        - h = S * n^(-1 / 6)
        - M(j) = Integral((g_j(x_1, x_2) - 1)^2)
        - Q(j) = h * ((n - j) * M(j) - A_h) / sqrt(V_0)
        - W = sum(j=1..`lags`, Q(j)) / sqrt(`lags`)

        Where the PITs come from a GARCH(1, 1) with normal innovations fitted on the 504 returns before t and refitted
        every 21 returns, as in the Berkowitz test. $$g_j$$ is the kernel estimate of the joint density at lag j over n
        PITs, $$K_h$$ the boundary-modified quartic kernel with the bandwidth h and S the standard deviation of the PITs.
        $$M(j)$$ is the double integral over $$x_1$$ and $$x_2$$ on the unit square, and $$A_h$$ and $$V_0$$ are the
        centring and scaling constants of Hong and Li (2005). $$Q(j)$$ is computed for every lag j and W is the
        portmanteau statistic.

        Only large values reject. The statistics are standard normal under the null only as the sample grows, and
        slowly, so the p-values come from their distribution simulated under the null (independent uniform PITs) for
        the same number of PITs and lags.

        For more information about the method, see the following papers:

        - Hong, Y. and Li, H. (2005). "Nonparametric Specification Testing for Continuous-Time Models with
        Applications to Term Structure of Interest Rates." The Review of Financial Studies, 18(1), 37-84.
        - Diebold, F.X., Gunther, T.A. and Tay, A.S. (1998). "Evaluating Density Forecasts with Applications to
        Financial Risk Management." International Economic Review, 39(4), 863-883.

        Also known as: Hong-Li portmanteau test.

        Shares similar logic:
        - rugarch (R), HLTest: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L607

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly or yearly).
            Defaults to "daily".
            model (str, optional): The density forecast. Options are: "garch" (GARCH-family model),
            "gaussian" (rolling normal), "ewma" (RiskMetrics EWMA). Defaults to "garch".
            lags (int, optional): The number of lags of the portmanteau statistic. Defaults to 4.
            window (int | None, optional): The number of returns of every window or GARCH fit, at least 100
            for the GARCH model (a GARCH fit needs at least 100 returns) and 2 otherwise. Defaults to None,
            which uses two years of observations with a minimum of 100 for "garch" (504 daily returns) and
            a year with a minimum of 20 for "gaussian".
            lambda_ (float, optional): The decay factor of model="ewma". Defaults to 0.94.
            refit_every (int, optional): The number of returns between two GARCH fits. Defaults to 21.
            garch_method (str, optional): The GARCH variance model. Options are: "garch" (GARCH(1, 1)), "gjr"
            (GJR-GARCH(1, 1, 1)), "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)),
            "tgarch" (TGARCH), "ngarch" (NGARCH), "avgarch" (AVGARCH), "nagarch" (NAGARCH), "component"
            (component GARCH), "figarch" (FIGARCH(1, d, 1)). Defaults to "garch".
            garch_distribution (str, optional): The GARCH innovation distribution. Options are: "normal"
            (normal), "t" (Student-t), "skewt" (skewed Student-t of Hansen), "skewt_fernandez_steel" (skewed
            Student-t of Fernández and Steel), "ged" (generalized error distribution), "johnson_su" (Johnson
            SU). Defaults to "normal".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets tested. Defaults
            to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The statistic Q(j) and its p-value for every lag, the portmanteau W and its p-value,
            the bandwidth and the number of observations, per asset.

        Notes:
        - Every forecast only uses the returns before it, and each asset uses its own return history.
        - The statistic follows rugarch's HLTest as its documentation defines it. Unlike HLTest, which compares
        the statistics with the standard normal distribution, the p-values come from the simulated null
        distribution.
        - The asymptotic normal distribution is reached slowly: on simulated independent uniform PITs every $$Q(j)$$
        has a mean of about 0 and a standard deviation of about 1.2 at 500 to 2,000 observations, and as the
        $$Q(j)$$ share the estimate of the marginal density of the PITs (a correlation of about 0.45), W has one of
        about 1.8 with 4 lags. Compared with the standard normal distribution W would reject a correct model at
        5% about 16% to 20% of the time; with the simulated null distribution about 4.4% (1,000 PITs). The
        simulation treats the PITs as those of a known model: estimating the model parameters does not change
        the asymptotic distribution (Hong and Li, 2005), and the GARCH parameters here come from the returns
        before each forecast.
        - A GARCH fit takes one to five seconds per asset and every refit a fraction of a second.
        - The lags run from 1 to 4 by default. The Gaussian and EWMA models give the density forecasts of
          `get_berkowitz_test`.
        - The model functions `forecast_evaluation_model.get_hong_li_test` and
          `forecast_evaluation_model.get_hong_li_p_value` give the constants $$A_h$$ and $$V_0$$ and the simulated
          p-values.
        - Related measures: `get_berkowitz_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2019-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_hong_li_test()
        ```

        Which returns:

        |                |       QQQ |       TLT |       GLD |
        |:---------------|----------:|----------:|----------:|
        | Q(1) Statistic |    7.1087 |    4.3487 |    4.4467 |
        | Q(1) P-Value   |    0      |    0.0015 |    0.0012 |
        | Q(2) Statistic |    4.7446 |    2.5909 |    3.3997 |
        | Q(2) P-Value   |    0.0007 |    0.0268 |    0.0076 |
        | Q(3) Statistic |    3.6464 |    2.7648 |    2.4594 |
        | Q(3) P-Value   |    0.005  |    0.0207 |    0.0325 |
        | Q(4) Statistic |    4.7813 |    2.3009 |    5.6916 |
        | Q(4) P-Value   |    0.0006 |    0.0407 |    0.0001 |
        | W Statistic    |   10.1405 |    6.0026 |    7.9987 |
        | W P-Value      |    0.0001 |    0.0049 |    0.0007 |
        | Bandwidth      |    0.0855 |    0.0854 |    0.0847 |
        | Observations   | 1255      | 1255      | 1255      |
        """
        period = period if period else "daily"

        check_period(period, PERIODS)
        check_option("model", model, ("garch", "gaussian", "ewma"))

        validate_window(
            "window", window, MINIMUM_GARCH_WINDOW if model == "garch" else 2
        )
        window = (
            window
            if window is not None
            else (
                _garch_window_size(period)
                if model == "garch"
                else max(PERIODS_PER_YEAR[period], 20)
            )
        )
        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )
        pit = forecast_evaluation_model.get_probability_integral_transform(
            returns,
            model,
            window,
            lambda_,
            refit_every,
            garch_method,
            garch_distribution,
        )
        result = forecast_evaluation_model.get_hong_li_test(pit, lags)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_directional_accuracy_test(
        self,
        period: str | None = None,
        method: Literal["pesaran_timmermann", "anatolyev_gerko"] = "pesaran_timmermann",
        forecast: str = "momentum",
        window: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a directional accuracy test: whether a return forecast predicts the direction of the next
        return better than chance, with the Pesaran-Timmermann or the Anatolyev-Gerko test.

        A directional accuracy test asks whether a return forecast predicts the direction of the next return better than
        chance: the null hypothesis is that the forecast and the return are independent, the one-sided alternative that
        the forecast gets the direction right more often (or, weighted by size, earns more) than chance. A forecast that
        is right about the sign more than half of the time is not necessarily useful: in a rising market a forecast that
        is always positive is right on most days. A directional accuracy test compares the forecast with what an
        uninformed forecast with the same share of positive calls would achieve. The forecast is by default time-series
        momentum (Moskowitz, Ooi and Pedersen, 2012), the average of the w returns before period t, a year of returns by
        default:

        - Forecast_t = sum(i=1..w, Return(t-i)) / w

        Every forecast only uses the returns before it. A p-value below the chosen significance level (such as 0.05)
        means the forecast predicts the direction better than chance; a higher p-value means no such skill is found.

        The Pesaran-Timmermann Test (Pesaran and Timmermann, 1992) compares the share of correctly predicted signs with
        the share expected if the forecasts and the returns were independent. It improves on a plain hit rate, which
        rewards a forecast for agreeing with the trend of the market, and needs no assumption on the distribution of the
        returns.

        The formula for the Pesaran-Timmermann Test starts from whether each forecast $$Forecast_t$$ has the sign of the
        return $$Return_t$$ that follows:

        - I_t = 1 if Forecast_t * Return_t > 0
        - I_t = 0 if Forecast_t * Return_t <= 0

        The share of correct signs P over the n periods is compared with $$P_star$$, the share expected if forecasts and
        returns were independent, with $$P_y$$ and $$P_x$$ the shares of positive returns and of positive forecasts:

        - P = sum(t=1..n, I_t) / n
        - P_star = P_y * P_x + (1 - P_y) * (1 - P_x)

        The variances of the two shares under independence are:

        - V(P) = P_star * (1 - P_star) / n
        - V(P_star) = (2 * P_y - 1)^2 * P_x * (1 - P_x) / n + (2 * P_x - 1)^2 * P_y * (1 - P_y) / n + 4 * P_y * P_x *
          (1 - P_y) * (1 - P_x) / n^2

        The statistic divides the excess share of correct signs by the standard deviation of the difference:

        - Pesaran Timmermann Statistic = (P - P_star) / sqrt(V(P) - V(P_star))

        It is standard normal under the null hypothesis, and the p-value is one-sided, with $$Phi$$ the standard normal
        distribution function:

        - P Value = 1 - Phi(Pesaran Timmermann Statistic)

        A positive statistic with a p-value below the significance level means the forecast calls the direction better
        than chance. Every correct sign counts the same, so a forecast can pass the test by getting many small moves
        right while missing the large ones that decide its profit.

        The Anatolyev-Gerko Test (Anatolyev and Gerko, 2005) weighs every sign by the size of the return: it is the
        excess return of going long when the forecast is positive and short when it is negative over that of the same
        share of long positions held at random. It asks whether the forecast would have made money, which the
        Pesaran-Timmermann Test does not.

        The formula for the Anatolyev-Gerko Test starts from the average return A of a position that is long when the
        forecast $$Forecast_t$$ is positive and short when it is negative, over the n periods with returns $$Return_t$$:

        - A = sum(t=1..n, sign(Forecast_t) * Return_t) / n

        B is the return expected from the same share of long positions held at random, the average position times the
        average return:

        - B = mean(sign(Forecast)) * mean(Return)

        The variance of the difference under the null hypothesis follows from the share of long positions p and the
        variance of the returns:

        - p = (1 + mean(sign(Forecast))) / 2
        - V = 4 * p * (1 - p) * sum(t=1..n, (Return_t - mean(Return))^2) / n^2

        The statistic is the excess return over its standard deviation:

        - Anatolyev Gerko Statistic = (A - B) / sqrt(V)

        It is standard normal under the null hypothesis, and the p-value is one-sided, with $$Phi$$ the standard normal
        distribution function:

        - P Value = 1 - Phi(Anatolyev Gerko Statistic)

        A positive statistic with a p-value below the significance level means the forecast's long and short positions
        earned more than random positions would have. The excess return is before trading costs, and a few large returns
        can decide it.

        For more information about the methods, see the following papers:

        - Pesaran-Timmermann Test: Pesaran, M.H. and Timmermann, A. (1992). "A Simple Nonparametric Test of Predictive
        Performance." Journal of Business & Economic Statistics, 10(4), 461-465.
        - Anatolyev-Gerko Test: Anatolyev, S. and Gerko, A. (2005). "A Trading Approach to Testing for Predictability."
        Journal of Business & Economic Statistics, 23(4), 455-461.
        - Pesaran-Timmermann Test, Anatolyev-Gerko Test: Moskowitz, T.J., Ooi, Y.H. and Pedersen, L.H. (2012). "Time
        Series Momentum." Journal of Financial Economics, 104(2), 228-250.

        Also known as:
        - Pesaran-Timmermann Test: PT test, directional accuracy test
        - Anatolyev-Gerko Test: AG test, excess profitability test

        Referenced against:
        - rugarch (R), DACTest (Pesaran-Timmermann Test, Anatolyev-Gerko Test): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L384

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly or yearly).
            Defaults to "daily".
            method (str, optional): The test. Options are: "pesaran_timmermann" (Pesaran-Timmermann Test,
            the share of correct signs), "anatolyev_gerko" (Anatolyev-Gerko Test, the excess return of trading
            the signs). Defaults to "pesaran_timmermann".
            forecast (str, optional): The return forecast. Options are: "momentum" (the mean of the previous
            `window` returns), "autoregressive" (the rolling AR(1)). Defaults to "momentum".
            window (int | None, optional): The number of returns of every forecast window, at least 2.
            Defaults to None, which uses a year of observations with a minimum of 20 (252 daily, 52 weekly and 20 monthly,
            quarterly or yearly returns).
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets tested. Defaults
            to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The statistic, its one-sided p-value, the Directional Accuracy (the share of correctly
            predicted signs) and the number of observations, per asset.

        Notes:
        - Every forecast only uses the returns before it, and each asset uses its own return history.
        - A return or forecast of exactly zero counts as a wrong sign in P and as no position in A.
        - The window w is `window` (a year of returns by default, 252 for daily returns). The
          autoregressive forecast predicts each return with $$a + b * Return(t-1)$$, the least-squares AR(1)
          over the `window` pairs of returns before it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT", "GLD", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2010-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_directional_accuracy_test(period="monthly", window=12)
        ```

        Which returns:

        |                              |      QQQ |      TLT |      GLD |      USO |
        |:-----------------------------|---------:|---------:|---------:|---------:|
        | Pesaran-Timmermann Statistic |   0.7683 |  -1.195  |   1.307  |  -0.8086 |
        | P-Value                      |   0.2211 |   0.8839 |   0.0956 |   0.7906 |
        | Directional Accuracy         |   0.6313 |   0.4581 |   0.5475 |   0.4693 |
        | Observations                 | 179      | 179      | 179      | 179      |
        """
        period = period if period else "daily"

        check_period(period, PERIODS)

        validate_window("window", window, 2)
        window = window if window is not None else max(PERIODS_PER_YEAR[period], 20)
        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )
        forecasts = forecast_evaluation_model.get_return_forecast(
            returns, forecast, window
        )
        result = forecast_evaluation_model.get_directional_accuracy_test(
            returns, forecasts, method
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_model_confidence_set(
        self,
        period: str | None = None,
        models: list[str] | None = None,
        loss: str = "qlike",
        statistic: str = "max",
        alpha: float = 0.1,
        n_bootstrap: int = 1000,
        block_size: int | None = None,
        window: int = 22,
        lambda_: float = 0.94,
        garch_window: int | None = None,
        refit_every: int = 21,
        seed: int = 0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Model Confidence Set (MCS) of Hansen, Lunde and Nason: the volatility forecasting models
        that cannot be told apart from the best one.

        The Model Confidence Set (MCS) of Hansen, Lunde and Nason holds the forecasting models that cannot be told
        apart from the best one. The Diebold-Mariano test compares two forecasts; the MCS compares any number of them.
        Starting from all models, it tests whether they are equally good, the null hypothesis, and if not eliminates
        the worst and tests again, until the remaining models cannot be told apart. The models left over form a set
        that contains the best model with a probability of at least $$1 - alpha$$.

        Here every model forecasts the next period's variance of each asset from the returns before it, and its loss
        against the squared return is recorded. The squared-error loss and QLIKE rank volatility forecasts correctly
        with the squared return as a noisy proxy of the true variance (Patton, 2011); QLIKE (written without the terms
        that do not depend on the forecast) is less sensitive to the largest returns.

        The formula for the Model Confidence Set, with the default max statistic, QLIKE loss and daily returns, is as
        follows:

        - Loss_{i,t} = Return_t^2 / Forecast_{i,t} + ln(Forecast_{i,t})
        - d_i = mean(Loss_i) - sum(j=1..m, mean(Loss_j)) / m
        - t_i = d_i / sqrt(var(d_i))
        - T = max(t_i)
        - I_b = 1 if T_b >= T
        - I_b = 0 if T_b < T
        - P Value = sum(b=1..B, I_b) / B

        Where $$Loss_{i,t}$$ is the loss of model i in period t, m the number of models still in the set, $$var(d_i)$$ the
        bootstrap variance of $$d_i$$ and $$T_b$$ the statistic of the b-th of B stationary bootstrap resamples, centred
        at the full sample. The squared loss is $$(Return_t^2 - Forecast_{i,t})^2$$ instead, and the range statistic takes
        the largest $$abs(t_{i,j})$$ of all pairs. While the p-value is below alpha, the model with the largest $$t_i$$ is
        eliminated and the test repeated.

        The forecasts of the models are:

        - EWMA: the RiskMetrics variance λ·σₜ₋₁² + (1 - λ)·rₜ₋₁² with λ the decay
        - Rolling: the sample variance (with $$n - 1$$ in the denominator) of a window of returns before t
        - GARCH, GJR-GARCH and the other GARCH-family models of the risk module: the one-step variance of the model
          with a constant mean and normal innovations (quasi-maximum likelihood), refitted at a fixed interval on a
          window of returns before t

        The MCS P-Value of a model is the largest p-value of the steps up to its elimination (1 for the last model): it
        says at which size the model would leave the set. A high value means the model stays in the set at most sizes,
        so the data cannot tell it apart from the best forecast, while a low one means it is eliminated early. The set
        is the models the data cannot reject rather than a ranking, so several models can remain, and every model is
        compared on the dates all of them have a forecast.

        For more information about the method, see the following papers:

        - Hansen, P.R., Lunde, A. and Nason, J.M. (2011). "The Model Confidence Set." Econometrica, 79(2),
        453-497.
        - Patton, A.J. (2011). "Volatility Forecast Comparison Using Imperfect Volatility Proxies." Journal of
        Econometrics, 160(1), 246-256.

        Also known as: MCS, Hansen-Lunde-Nason procedure.

        Referenced against:
        - arch, MCS: https://bashtage.github.io/arch/multiple-comparison/generated/arch.bootstrap.MCS.html
        - rugarch (R), mcsTest: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L919

        Args:
            period (str, optional): The data frequency for returns (daily, weekly, monthly, quarterly or yearly).
            Defaults to "daily".
            models (list[str] | None, optional): The forecasting models to compare, at least two. Options are:
            "ewma" (RiskMetrics EWMA), "rolling" (rolling sample variance), "garch", "gjr", "egarch", "igarch",
            "aparch", "tgarch", "ngarch", "avgarch", "nagarch", "component", "figarch" (the GARCH-family models
            of `Risk.get_garch`). Defaults to None, which compares "ewma", "rolling", "garch" and "gjr".
            loss (str, optional): The loss of a forecast. Options are: "qlike" (QLIKE), "squared" (squared
            error). Defaults to "qlike". The squared
            losses of daily variances are of the order of 1e-7, so they need a larger `rounding` to show.
            statistic (str, optional): The test statistic. Options are: "max" (the largest t_i), "range" (the
            largest |t_ij|). Defaults to "max".
            alpha (float, optional): The size of the test. Defaults to 0.1, the 90% model confidence set.
            n_bootstrap (int, optional): The number of bootstrap resamples. Defaults to 1000.
            block_size (int | None, optional): The average block length of the stationary bootstrap. Defaults to
            None, which uses the cube root of the number of periods, rounded.
            window (int, optional): The window of the "rolling" model, at least 2. Defaults to 22 (about a
            month).
            lambda_ (float, optional): The decay factor of the "ewma" model. Defaults to 0.94.
            garch_window (int | None, optional): The number of returns of every GARCH fit, at least 100, as a
            GARCH fit on fewer returns is not reliable. Defaults to None, which uses two years of observations
            with a minimum of 100 (504 daily returns).
            refit_every (int, optional): The number of returns between two GARCH fits. Defaults to 21.
            seed (int, optional): The seed of the bootstrap. Defaults to 0.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets. Defaults to
            False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and model the Average Loss, the MCS P-Value, whether the model is In
            Confidence Set and its Rank (1 for the last model standing).

        Notes:
        - Every forecast only uses the returns before it, and each asset uses its own return history.
        - A GARCH fit takes one to five seconds per asset and every refit a fraction of a second.
        - In samples of a few hundred periods the range statistic eliminates a model too often (about 14% of
        the time at an alpha of 0.1 with four equally good models over 250 periods, against 8% for the max
        statistic), a property of the range statistic with the stationary bootstrap that arch's MCS shares;
        prefer the max statistic for short samples.
        - alpha is 0.1 and B 1,000 by default.
        - The model function `forecast_evaluation_model.get_model_confidence_set` explains the max and range statistics
          in more depth.
        - Related measures: `get_diebold_mariano_test`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2019-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_model_confidence_set()
        ```

        Which returns:

        |     |         |   Average Loss |   MCS P-Value | In Confidence Set   |   Rank |
        |:----|:--------|---------------:|--------------:|:--------------------|-------:|
        | QQQ | gjr     |        -7.7142 |         1     | True                |      1 |
        | QQQ | garch   |        -7.68   |         0.115 | True                |      2 |
        | QQQ | ewma    |        -7.67   |         0.115 | True                |      3 |
        | QQQ | rolling |        -7.6442 |         0.088 | False               |      4 |
        | TLT | ewma    |        -8.2518 |         1     | True                |      1 |
        | TLT | gjr     |        -8.2426 |         0.598 | True                |      2 |
        | TLT | garch   |        -8.2414 |         0.598 | True                |      3 |
        | TLT | rolling |        -8.2155 |         0.095 | False               |      4 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        models = models if models else ["ewma", "rolling", "garch", "gjr"]
        models = [models] if isinstance(models, str) else list(models)

        check_period(period, PERIODS)
        check_option("loss", loss, ("squared", "qlike"))
        if len(set(models)) < 2:  # noqa: PLR2004
            raise InvalidArgumentError(
                "The model confidence set compares at least two different models."
            )
        unknown = [
            model
            for model in models
            if model not in ("ewma", "rolling")
            and model not in VOLATILITY_GARCH_METHODS
        ]
        if unknown:
            raise InvalidArgumentError(
                f"Unknown models {', '.join(unknown)}: use ewma, rolling or the methods of "
                f"Risk.get_garch ({', '.join(VOLATILITY_GARCH_METHODS)})."
            )

        validate_window("window", window, 2)
        validate_window("garch_window", garch_window, MINIMUM_GARCH_WINDOW)
        garch_window = (
            garch_window if garch_window is not None else _garch_window_size(period)
        )
        returns = self._filter_benchmark(
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all"),
            include_benchmark=include_benchmark,
        )

        results = {}
        for ticker in returns.columns:
            ticker_returns = returns[ticker].dropna()
            # A constant price has no variance to forecast, and every loss would be 0 / 0.
            if (
                len(ticker_returns) > 1
                and (ticker_returns == ticker_returns.iloc[0]).all()
            ):
                logger.warning(
                    "%s has constant returns, so its volatility forecasts have no losses to compare "
                    "and it has no model confidence set.",
                    ticker,
                )
                continue
            realized = ticker_returns**2
            forecasts = {
                model: forecast_evaluation_model.get_volatility_forecast(
                    ticker_returns,
                    model,
                    window,
                    lambda_,
                    garch_window,
                    refit_every,
                )
                for model in dict.fromkeys(models)
            }
            # A forecast of zero variance (before a model has returns to start from) has no
            # QLIKE loss (0 / 0 plus the logarithm of 0); those dates are dropped with the
            # warm-up of the other models.
            with np.errstate(divide="ignore", invalid="ignore"):
                losses = pd.DataFrame(
                    {
                        model: (
                            (realized - forecast) ** 2
                            if loss == "squared"
                            else realized / forecast + np.log(forecast)
                        )
                        for model, forecast in forecasts.items()
                    }
                ).dropna()

            if len(losses) < 2:  # noqa: PLR2004
                logger.warning(
                    "%s has too few returns for the forecasts of every model, so it has no model confidence set.",
                    ticker,
                )
                continue

            results[ticker] = forecast_evaluation_model.get_model_confidence_set(
                losses, alpha, statistic, n_bootstrap, block_size, seed
            )

        if not results:
            raise ValueError(
                "None of the assets has enough returns for the forecasts of every model."
            )

        result = pd.concat(results, names=["Ticker", "Model"])

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_data_snooping_test(
        self,
        period: str | None = None,
        method: Literal["spa", "reality_check", "stepm"] = "spa",
        alpha: float = 0.05,
        n_bootstrap: int = 1000,
        block_size: int | None = None,
        studentize: bool = True,
        seed: int = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a data-snooping test of the tickers against the benchmark: whether the best of them beats the
        benchmark once the search for the best is taken into account, with White's Reality Check, Hansen's test for
        Superior Predictive Ability (SPA) or the stepwise test (StepM) of Romano and Wolf.

        A data-snooping test asks whether the best of many strategies, funds or trading rules beats a benchmark once the
        search for the best is taken into account. Picking the best of many and testing it on its own overstates its
        significance: among enough strategies without any edge, one beats the benchmark by chance. These tests treat the
        tickers as the strategies searched and judge the best one against the bootstrapped distribution of the best of
        all of them. The null hypothesis is that no ticker beats the benchmark on average, the alternative that at least
        one does. The bootstrap draws B resamples of the periods with the stationary bootstrap of Politis and Romano
        (1994), blocks of consecutive periods of a random length, which keeps the dependence of the returns over time. A
        p-value below the chosen significance level (such as 0.05) means the best ticker still beats the benchmark after
        the search; the result only covers the tickers tested, not the strategies tried and discarded before.

        The Superior Predictive Ability Test (SPA) of Hansen (2005) refines the Reality Check in two ways: it divides
        every average excess return by its standard deviation, so a volatile ticker does not dominate the maximum, and
        it leaves out the tickers that are clearly worse than the benchmark, which would otherwise widen the
        distribution of the best one and make the test conservative.

        The formula for the Superior Predictive Ability Test starts from the excess return $$d_{k,t}$$ of every ticker k
        over the benchmark in period t and its average over the n periods:

        - d_{k,t} = Return_{k,t} - Benchmark Return_t
        - bar(d_k) = sum(t=1..n, d_{k,t}) / n

        The variance of $$sqrt(n) * bar(d_k)$$ under the stationary bootstrap, $$hat(omega_k)^2$$, weighs the
        autocovariances $$gamma_i$$ of the excess returns at lag i with the weights $$kappa(n, i)$$ the bootstrap gives
        them, with q one over the average block length:

        - hat(omega_k)^2 = gamma_0 + 2 * sum(i=1..n-1, kappa(n, i) * gamma_i)
        - kappa(n, i) = (1 - i / n) * (1 - q)^i + (i / n) * (1 - q)^(n - i)

        The statistic T is the largest studentized average excess return over the tickers k, and 0 when none is
        positive:

        - T = max(max(sqrt(n) * bar(d_k) / hat(omega_k)), 0)

        Each bootstrap resample b gives the average excess return $$bar(d_{k,b})$$ of every ticker, recentered by
        $$hat(mu_k)$$ to impose the null hypothesis:

        - T_b = max(max(sqrt(n) * (bar(d_{k,b}) - hat(mu_k)) / hat(omega_k)), 0)

        The consistent p-value recenters a ticker at its average unless that lies clearly below zero, where it is
        recentered at 0, which keeps a clearly worse ticker out of the maximum:

        - hat(mu_k) = bar(d_k) if bar(d_k) >= -sqrt(hat(omega_k)^2 / n * 2 * ln(ln(n)))
        - hat(mu_k) = 0 if bar(d_k) < -sqrt(hat(omega_k)^2 / n * 2 * ln(ln(n)))

        The lower and upper p-values bound it, with the recentering at $$max(bar(d_k), 0)$$ for the lower and at
        $$bar(d_k)$$ for the upper:

        - hat(mu_k) = max(bar(d_k), 0)
        - hat(mu_k) = bar(d_k)

        Each p-value is the share of the B resamples whose statistic exceeds T:

        - I_b = 1 if T_b > T
        - I_b = 0 if T_b <= T
        - P Value = sum(b=1..B, I_b) / B

        The consistent p-value is the one to read: below the significance level, the best ticker beats the benchmark
        after the search. The test says whether one does, not which ones; the Stepwise Multiple Testing Procedure names
        them.

        The Reality Check of White (2000) tests the best of many strategies in a way that accounts for the search: it
        compares the largest average excess return with its bootstrapped distribution when every strategy is
        exactly as good as the benchmark.

        The formula for the Reality Check starts from the excess return $$d_{k,t}$$ of every ticker k over the benchmark
        in period t and its average over the n periods:

        - d_{k,t} = Return_{k,t} - Benchmark Return_t
        - bar(d_k) = sum(t=1..n, d_{k,t}) / n

        The statistic V is the largest scaled average excess return over the tickers k:

        - V = max(sqrt(n) * bar(d_k))

        Each bootstrap resample b gives the average excess return $$bar(d_{k,b})$$ of every ticker, recentered at its own
        average, as if every ticker were exactly as good as the benchmark:

        - V_b = max(sqrt(n) * (bar(d_{k,b}) - bar(d_k)))

        The p-value is the share of the B resamples whose statistic exceeds V:

        - I_b = 1 if V_b > V
        - I_b = 0 if V_b <= V
        - P Value = sum(b=1..B, I_b) / B

        A p-value below the significance level means the best ticker beats the benchmark after the search. Recentering
        every ticker at its average treats a ticker far worse than the benchmark as if it were as good, which widens the
        distribution of the best one: the test is conservative, and a few poor tickers make it miss a good one. The
        averages are not studentized, so the most volatile tickers dominate the maximum.

        The Stepwise Multiple Testing Procedure (StepM) of Romano and Wolf (2005) names every ticker that beats the
        benchmark, not only whether the best one does, while holding the probability of naming any ticker that does not
        (the familywise error rate) at alpha. Each step tests the tickers not yet found and removes the ones found,
        which makes it more powerful than testing every ticker against the same critical value.

        The formula for the Stepwise Multiple Testing Procedure starts from the excess return $$d_{k,t}$$ of every ticker
        k over the benchmark in period t and its average over the n periods:

        - d_{k,t} = Return_{k,t} - Benchmark Return_t
        - bar(d_k) = sum(t=1..n, d_{k,t}) / n

        The statistic $$T_k$$ of each ticker is its studentized average excess return, with $$hat(omega_k)$$ the standard
        deviation of $$sqrt(n) * bar(d_k)$$ under the stationary bootstrap:

        - T_k = sqrt(n) * bar(d_k) / hat(omega_k)

        In every step the critical value c is the $$1 - alpha$$ quantile $$Q_{1-alpha}$$, over the B bootstrap resamples
        with averages $$bar(d_{k,b})$$, of the largest recentered statistic among the tickers not yet found:

        - c = Q_{1-alpha}(max(sqrt(n) * (bar(d_{k,b}) - bar(d_k)) / hat(omega_k)))

        Every ticker not yet found with $$T_k$$ above c outperforms the benchmark; the step repeats on the remaining
        tickers until it finds no further one. The tickers found are those that beat the benchmark at the familywise error
        rate alpha, and the step at which each was found shows how clear its lead is. A ticker not found may still beat
        the benchmark by too little to tell apart from chance.

        For more information, see the following papers:

        - Reality Check: White, H. (2000). "A Reality Check for Data Snooping." Econometrica, 68(5), 1097-1126.
        - Superior Predictive Ability Test: Hansen, P.R. (2005). "A Test for Superior Predictive Ability." Journal of
        Business & Economic Statistics, 23(4), 365-380.
        - Stepwise Multiple Testing Procedure: Romano, J.P. and Wolf, M. (2005). "Stepwise Multiple Testing as
        Formalized Data Snooping." Econometrica, 73(4), 1237-1282.
        - Superior Predictive Ability Test, Reality Check, Stepwise Multiple Testing Procedure: Politis, D.N. and
        Romano, J.P. (1994). "The Stationary Bootstrap." Journal of the American Statistical Association, 89(428),
        1303-1313.

        Also known as:
        - Superior Predictive Ability Test: SPA test, Hansen's SPA test
        - Reality Check: White's Reality Check, RC test
        - Stepwise Multiple Testing Procedure: StepM, Romano-Wolf stepdown procedure

        Referenced against:
        - arch, SPA (Superior Predictive Ability Test): https://bashtage.github.io/arch/multiple-comparison/generated/arch.bootstrap.SPA.html
        - arch, StepM (Stepwise Multiple Testing Procedure): https://bashtage.github.io/arch/multiple-comparison/generated/arch.bootstrap.StepM.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
            "quarterly", "yearly". Defaults to "daily".
            method (str, optional): The test. Options are: "spa" (Superior Predictive Ability Test, Hansen),
            "reality_check" (Reality Check, White), "stepm" (Stepwise Multiple Testing Procedure, Romano and
            Wolf's StepM). Defaults to "spa".
            alpha (float, optional): The familywise error rate of the StepM test: the probability of naming a
            ticker that does not beat the benchmark. Defaults to 0.05.
            n_bootstrap (int, optional): The number of bootstrap resamples B. Defaults to 1000.
            block_size (int | None, optional): The average block length of the stationary bootstrap, in periods.
            Defaults to None, which uses the cube root of the number of periods, rounded.
            studentize (bool, optional): Whether the SPA and StepM tests divide every average by ω̂ₖ, as Hansen
            and Romano and Wolf recommend. The Reality Check is never studentized. Defaults to True.
            seed (int, optional): The seed of the bootstrap. Defaults to 0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
            which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: For the SPA test and the Reality Check one column with the Best Strategy (the ticker with the
            largest statistic), its Average Excess Return and Statistic, the P-Value (the Lower, Consistent and
            Upper P-Value of the SPA test), the number of Strategies and Observations. For the StepM test a row per
            ticker, the largest statistic first, with its Average Excess Return, Statistic, whether it Outperforms
            the benchmark and the Step at which it was found.

        Notes:
        - The tickers are compared on the periods all of them and the benchmark have a return, so a ticker with
        a short history shortens the sample of every ticker; a ticker without any return in the range is left out.
        - The Average Excess Return is per period (per day with daily returns), not annualized.
        - B is `n_bootstrap` and the average block length of the stationary bootstrap is `block_size`, so
          q = 1 / `block_size`; $$hat(omega_k)$$ is the stationary bootstrap variance of the average excess return.
          With `studentize=False` the SPA and StepM tests do not divide by $$hat(omega_k)$$.
        - The upper p-value of the unstudentized SPA test is the Reality Check. arch's SPA and StepM do not divide
        by ω̂ₖ, so they match `studentize=False`; arch's StepM also recenters the consistent way where Romano and
        Wolf recenter every ticker at its average, which gives the same tickers when no ticker is clearly worse
        than the benchmark.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_data_snooping_test()
        ```

        Which returns:

        |                       | SPA    |
        |:----------------------|:-------|
        | Best Strategy         | XLK    |
        | Average Excess Return | 0.0003 |
        | Statistic             | 3.0024 |
        | Lower P-Value         | 0.003  |
        | Consistent P-Value    | 0.005  |
        | Upper P-Value         | 0.005  |
        | Strategies            | 9      |
        | Observations          | 2513   |
        """
        validate_alpha(alpha)
        validate_window("n_bootstrap", n_bootstrap, 1)
        period = period if period else "daily"

        check_period(period, PERIODS)
        check_option("method", method, ("spa", "reality_check", "stepm"))

        returns = (
            self._historical_data[period]["Return"]
            .loc[self._start_date : self._end_date]
            .dropna(how="all", axis=1)
        )
        if BENCHMARK_TICKER not in returns.columns:
            raise ValueError(
                "The data-snooping test compares the tickers against the benchmark, which has no returns in this "
                "range. Set benchmark_ticker or pass a benchmark with the data."
            )

        differences = (
            self._filter_benchmark(returns, include_benchmark=False)
            .sub(returns[BENCHMARK_TICKER], axis=0)
            .dropna()
        )

        result = forecast_evaluation_model.get_data_snooping_test(
            differences, method, alpha, n_bootstrap, block_size, studentize, seed
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )
