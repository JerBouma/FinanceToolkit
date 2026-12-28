"""Volatility Risk Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.helpers import calculate_each, handle_portfolio
from financetoolkit.risk import risk_model
from financetoolkit.risk.helpers import check_rolling
from financetoolkit.risk.volatility import garch_model, realized_volatility_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_alpha,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    finalize_dataset,
    whole_range_period,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501


def _forecast_index(
    index: pd.PeriodIndex, period: str, time_steps: int
) -> pd.PeriodIndex:
    """The periods after the last return, continuing its period (business days for daily)."""
    if not len(index):
        return index

    period_symbol = {
        "daily": "B",
        "weekly": "W",
        "monthly": "ME",
        "quarterly": "QE",
    }.get(period, "YE")
    # Business days are kept as daily periods, as business-day periods are deprecated.
    period_index = pd.PeriodIndex(
        pd.date_range(
            start=index[-1].to_timestamp(),
            periods=time_steps + 1,
            freq=period_symbol,
        ),
        freq="D" if period_symbol == "B" else None,
    )

    return period_index[1:]


@filter_shown_columns
@track_sources
@whole_range_period
class VolatilityRisk:
    """
    Volatility: GARCH-family fits (GARCH, GJR-GARCH, EGARCH, IGARCH, APARCH, the family GARCH sub-models, component GARCH,
    FIGARCH and realized GARCH, with Student-t, skewed-t, GED and Johnson SU innovations and constant, ARMA, in-mean and ARFIMA
    mean models), their forecasts, diagnostics, news impact curve, simulation and bootstrap forecast density, realized and EWMA volatility, the HAR-RV forecast, the realized variance, semivariance and bipower variation of intraday returns with the jump test, excess volatility, the downside and upside deviation and the volatility skewness.
    """

    def _get_realized_measure(
        self, method: str, period: str, within_period: bool = False
    ) -> pd.DataFrame | None:
        """
        The realized measure of the realized GARCH (method="realized"): the daily Parkinson
        (1980) variance $$ln(High_t / Low_t)^2 / (4 * ln(2))$$ of every ticker, None for the other
        models. A day without a positive range (a missing or flat bar) has no measure.
        """
        if method != "realized":
            return None
        if period != "daily" or within_period:
            raise InvalidArgumentError(
                "method='realized' takes the daily Parkinson variance of the High and Low "
                "prices as its realized measure, so it needs period='daily' and "
                "within_period=False."
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(self._get_prices("High") / self._get_prices("Low")) ** 2 / (
                4 * np.log(2)
            )

    @handle_portfolio
    @handle_errors
    def get_garch(
        self,
        period: str | None = None,
        time_steps: int | None = None,
        optimization_t: int | None = None,
        within_period: bool = False,
        method: Literal[
            "garch",
            "gjr",
            "egarch",
            "igarch",
            "aparch",
            "tgarch",
            "ngarch",
            "avgarch",
            "nagarch",
            "component",
            "figarch",
            "realized",
        ] = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        output: str = "variance",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the conditional variance ($$sigma_t^2$$) of the returns with a GARCH model: how volatile each
        period is expected to be given the shocks before it, as volatility clusters.

        The conditional variance of a GARCH model is the variance of a return given everything known before it. Returns
        themselves are hard to predict, but their size is not: large moves follow large moves and small moves follow
        small moves, so turbulent and calm periods alternate (volatility clustering). Engle (1982) captured this with
        the Autoregressive Conditional Heteroskedasticity (ARCH) model, in which the variance of a period depends on the
        squared shocks of the periods before it, and Bollerslev (1986) generalized it to GARCH by letting the variance
        also depend on its own past, which describes long clusters with few parameters. The variants change how a shock
        feeds into the variance: bad news can weigh more than good news, the volatility can be modelled in logs or in
        another power, and a shock can fade slowly or never.

        Every model works with the shock $$e_t$$ of a period, the return $$r_t$$ less its expected value (the return
        itself when the mean is zero), and the standardized shock $$z_t = e_t / sigma_t$$, which the model assumes to be
        drawn from a fixed distribution with mean 0 and variance 1, such as the normal or the fat-tailed Student-t. The
        parameters are those that make the observed returns most likely (maximum likelihood), and the model then filters a
        variance for every period; its square root is the conditional volatility. `get_garch_parameters` gives each
        parameter under its name, such as Omega for $$omega$$, Alpha for $$alpha$$ and Beta for $$beta$$.

        A high conditional variance marks a turbulent period. How fast it returns to its long-run level after a
        shock, the persistence, sets how long a turbulent period lasts; daily returns typically show a persistence
        close to one, the observation behind the integrated GARCH (Engle and Bollerslev, 1986). The variance is only
        as good as the model: when the standardized shocks are not independent draws from the assumed distribution,
        the model misses part of the dynamics.

        The Generalized Autoregressive Conditional Heteroskedasticity Model (GARCH) of Bollerslev (1986) makes the
        variance of a period a weighted sum of a constant, the last squared shock and the last variance, the
        GARCH(1, 1).

        The formula for the Generalized Autoregressive Conditional Heteroskedasticity Model is as follows:

        - sigma_t^2 = omega + alpha * e(t-1)^2 + beta * sigma(t-1)^2

        Where $$sigma_t^2$$ is the conditional variance of period t, $$e(t-1)$$ the shock of the period before (the return
        less its mean), $$omega$$ a positive constant, $$alpha$$ the reaction to the last shock and $$beta$$ the weight of
        the last variance. With $$alpha + beta$$ below 1 the variance reverts to its long-run level
        $$omega / (1 - alpha - beta)$$, and $$alpha + beta$$ is its persistence. A high $$alpha$$ makes the variance spike
        after a large move, a high $$beta$$ makes it fade slowly. The model is symmetric: a fall and a rise of the same
        size raise the variance equally, while in equity returns a fall tends to raise it more.

        The Glosten-Jagannathan-Runkle GARCH (GJR-GARCH) of Glosten, Jagannathan and Runkle (1993) adds a leverage
        term to the GARCH: a negative shock (bad news) raises the variance by more than a positive shock of the same
        size, the asymmetry that equity returns show and the GARCH cannot capture.

        The formula for the Glosten-Jagannathan-Runkle GARCH marks the negative shocks $$e_t$$ with the indicator $$I_t$$:

        - I_t = 1 if e_t < 0
        - I_t = 0 if e_t >= 0

        The variance then adds the leverage term $$gamma$$ times the squared shock for a negative shock only, with
        $$sigma_t^2$$ the conditional variance of period t, $$e(t-1)$$ the shock of the period before, $$omega$$ a
        positive constant, $$alpha$$ the reaction to any shock and $$beta$$ the weight of the last variance:

        - sigma_t^2 = omega + (alpha + gamma * I(t-1)) * e(t-1)^2 + beta * sigma(t-1)^2

        A positive $$gamma$$ is the leverage effect: a fall raises the variance by $$alpha + gamma$$ times its square, a
        rise by $$alpha$$. For a symmetric distribution of the shocks the persistence is $$alpha + gamma / 2 + beta$$.

        The Exponential GARCH (EGARCH) of Nelson (1991) models the logarithm of the variance, which keeps the variance
        positive without constraints on the parameters, and lets the sign of a shock as well as its size move the
        variance.

        The formula for the Exponential GARCH first measures the shock $$e_t$$ in units of the conditional volatility
        $$sigma_t$$, the standardized shock $$z_t$$:

        - z_t = e_t / sigma_t

        The log variance then reacts to the size of the last standardized shock above its expected size for a standard
        normal shock, $$sqrt(2 / pi)$$, and to its sign, with $$omega$$ a constant, $$alpha$$ the weight of the size,
        $$gamma$$ the weight of the sign and $$beta$$ the weight of the last log variance:

        - ln(sigma_t^2) = omega + alpha * (abs(z(t-1)) - sqrt(2 / pi)) + gamma * z(t-1) + beta * ln(sigma(t-1)^2)

        A negative $$gamma$$ is the leverage effect: a fall raises the variance more than a rise of the same size.
        $$beta$$ is the persistence of the log variance. Because a shock enters in standardized units, a large shock moves
        the variance less than in the GARCH, where it enters squared.

        The Integrated GARCH (IGARCH) of Engle and Bollerslev (1986) restricts the weights of the last squared shock
        and the last variance to sum to 1, so a shock never fades and the variance has no long-run level.

        The formula for the Integrated GARCH is as follows:

        - sigma_t^2 = omega + alpha * e(t-1)^2 + (1 - alpha) * sigma(t-1)^2

        Where $$sigma_t^2$$ is the conditional variance of period t, $$e(t-1)$$ the shock of the period before, $$omega$$
        a constant and $$alpha$$ the reaction to the last shock. With $$omega$$ at 0 it is the exponentially weighted
        moving average of RiskMetrics, which sets $$1 - alpha$$ to 0.94 for daily returns. Its forecast does not revert to
        a long-run level: the variance of today is the best guess for every future period (plus $$omega$$ for every step),
        which suits returns whose persistence is close to one but overstates long-horizon risk after a turbulent period.

        The Asymmetric Power ARCH (APARCH) of Ding, Granger and Engle (1993) models a power $$delta$$ of the volatility,
        estimated from the data instead of fixed at 2, with a leverage rotation $$gamma$$. They found that the absolute
        returns of stocks remember their past longer than the squared returns, which a free power can capture.

        The formula for the Asymmetric Power ARCH is as follows:

        - sigma_t^delta = omega + alpha * (abs(e(t-1)) - gamma * e(t-1))^delta + beta * sigma(t-1)^delta

        Where $$sigma_t$$ is the conditional volatility of period t, $$e(t-1)$$ the shock of the period before, $$omega$$
        a positive constant, $$alpha$$ the reaction to the last shock, $$gamma$$ between -1 and 1 the leverage, $$beta$$
        the weight of the last volatility and $$delta$$ the positive power. A positive $$gamma$$ lets a fall raise the
        volatility more than a rise of the same size. It nests several models: with $$delta = 2$$ and $$gamma = 0$$ it is
        the GARCH, with $$delta = 1$$ the threshold GARCH and with $$gamma = 0$$ the nonlinear GARCH.

        The fitted delta sets how the size of a shock maps into volatility: above 2 it weighs the largest shocks more
        than the GARCH does, and below 2 less. Read delta together with gamma, which sets the sign of the asymmetry, and
        compare the models on the same window rather than their parameters alone.

        The Threshold GARCH (TGARCH) of Zakoian (1994) models the conditional volatility rather than the variance,
        piecewise linear in the last shock with a different slope for falls and rises.

        The formula for the Threshold GARCH is as follows:

        - sigma_t = omega + alpha * (abs(e(t-1)) - gamma * e(t-1)) + beta * sigma(t-1)

        Where $$sigma_t$$ is the conditional volatility of period t, $$e(t-1)$$ the shock of the period before,
        $$omega$$ a positive constant, $$alpha$$ the reaction to the last shock, $$gamma$$ between -1 and 1 the leverage
        and $$beta$$ the weight of the last volatility. A fall raises the volatility by $$alpha * (1 + gamma)$$ times
        its size and a rise by $$alpha * (1 - gamma)$$, so a positive $$gamma$$ is the leverage effect.

        A large shock moves the TGARCH forecast linearly rather than through its square, so one extreme return moves it
        less than in the GARCH. Compare the slopes for falls and rises rather than gamma alone, since both also depend
        on alpha.

        The Nonlinear GARCH (NGARCH) of Higgins and Bera (1992) is the symmetric power model: the volatility to a
        power $$delta$$, estimated from the data, reacts to the size of the last shock to the same power.

        The formula for the Nonlinear GARCH is as follows:

        - sigma_t^delta = omega + alpha * abs(e(t-1))^delta + beta * sigma(t-1)^delta

        Where $$sigma_t$$ is the conditional volatility of period t, $$e(t-1)$$ the shock of the period before,
        $$omega$$ a positive constant, $$alpha$$ the reaction to the last shock, $$beta$$ the weight of the last
        volatility and $$delta$$ the positive power.

        A fitted power below 2 weighs large shocks less than the GARCH does, and a power above 2 weighs them more, so
        the power is the first thing to read: it sets how the size of a shock maps into the variance. Because the model
        treats falls and rises alike, it cannot show a leverage effect; for that, compare it with the GJR-GARCH or the
        APARCH fitted to the same returns.

        The Absolute Value GARCH (AVGARCH) is the absolute value model within the family of GARCH models of Hentschel
        (1995): the volatility reacts to the size of the last standardized shock, which can be shifted as well as rotated,
        so the smallest reaction need not come from a shock of zero.

        The formula for the Absolute Value GARCH first measures the shock $$e_t$$ in units of the conditional volatility
        $$sigma_t$$, the standardized shock $$z_t$$:

        - z_t = e_t / sigma_t

        The volatility then reacts to the distance of the last standardized shock from the Shift, with $$omega$$ a
        positive constant, $$alpha$$ the reaction to the shock, $$gamma$$ between -1 and 1 the rotation and $$beta$$ the
        weight of the last volatility:

        - sigma_t = omega + alpha * sigma(t-1) * (abs(z(t-1) - Shift) - gamma * (z(t-1) - Shift)) + beta * sigma(t-1)

        A positive Shift or a positive $$gamma$$ lets a fall raise the volatility more than a rise of the same size: the
        Shift moves the point of the smallest reaction to the right, the rotation makes the slope steeper on the left.

        The Nonlinear Asymmetric GARCH (NAGARCH) of Engle and Ng (1993) shifts the last shock before squaring it, so
        that the smallest reaction of the variance comes from a shock of Shift standard deviations rather than zero.

        The formula for the Nonlinear Asymmetric GARCH first measures the shock $$e_t$$ in units of the conditional
        volatility $$sigma_t$$, the standardized shock $$z_t$$:

        - z_t = e_t / sigma_t

        The variance then reacts to the squared distance of the last standardized shock from the Shift, with $$omega$$ a
        positive constant, $$alpha$$ the reaction to the shock and $$beta$$ the weight of the last variance:

        - sigma_t^2 = omega + alpha * sigma(t-1)^2 * (z(t-1) - Shift)^2 + beta * sigma(t-1)^2

        A positive Shift is the leverage effect: a fall raises the variance more than a rise of the same size. With a
        Shift of 0 it is the GARCH. Engle and Ng (1993) introduced it with the news impact curve, the response of the
        variance to the last shock, to compare how the models treat good and bad news.

        The Component GARCH (CGARCH) of Engle and Lee (1999) splits the variance into a long-run component that fades
        slowly and a short-run component that fades quickly, so that a shock can raise the volatility for a few days
        and the volatility level for months.

        The formula for the Component GARCH starts from the long-run component $$q_t$$, which drifts with the surprise in
        the last squared shock $$e(t-1)^2$$ over the last variance $$sigma(t-1)^2$$, with $$omega$$ a positive constant,
        $$rho$$ the persistence of the long-run component and $$phi$$ its reaction:

        - q_t = omega + rho * q(t-1) + phi * (e(t-1)^2 - sigma(t-1)^2)

        The variance $$sigma_t^2$$ is then the long-run component plus a short-run component that behaves like a GARCH
        around it, with $$alpha$$ the reaction to the last shock and $$beta$$ the weight of the last variance:

        - sigma_t^2 = q_t + alpha * (e(t-1)^2 - q(t-1)) + beta * (sigma(t-1)^2 - q(t-1))

        The short-run component fades with $$alpha + beta$$, the long-run component with $$rho$$; Engle and Lee require
        $$alpha + beta$$ below $$rho$$ and $$rho$$ below 1, so the long-run component is the more persistent. A turbulent
        spell then shows as a spike of the variance above $$q_t$$, and a lasting shift of the risk level as a rise of
        $$q_t$$.

        The Fractionally Integrated GARCH (FIGARCH) of Baillie, Bollerslev and Mikkelsen (1996) lets a shock fade
        hyperbolically rather than by a fixed factor per period, the long memory that squared and absolute returns
        can show (Ding, Granger and Engle, 1993).

        The formula for the Fractionally Integrated GARCH starts from the fractional difference $$(1 - L)^D$$ of Granger
        and Joyeux (1980) and Hosking (1981), with L the lag operator and D between 0 and 1, whose weights $$pi_k$$ start at
        $$pi_0 = 1$$ and decay hyperbolically:

        - pi_k = pi_{k-1} * (k - 1 - D) / k

        Combined with the ARCH parameter $$phi$$ and the GARCH parameter $$beta$$, these weights give the weight
        $$lambda_k$$ of the squared shock k periods back, through the coefficients $$c_k$$ and $$g_k$$ (with $$g_0 = 1$$) of
        $$(1 - phi * L) * (1 - L)^D / (1 - beta * L)$$:

        - c_k = pi_k - phi * pi_{k-1}
        - g_k = c_k + beta * g_{k-1}
        - lambda_k = -g_k

        The variance is then a constant plus the weighted sum of the last 1,000 squared shocks $$e(t-k)^2$$, with
        $$omega$$ a positive constant:

        - sigma_t^2 = omega / (1 - beta) + sum(k=1..1000, lambda_k * e(t-k)^2)

        The fractional difference D sets how long the volatility remembers a shock: at 0 the model is the GARCH, where
        a shock fades by a fixed factor per period, and at 1 the integrated GARCH, where it never fades. In between, a
        shock fades quickly at first and then very slowly.

        The Realized GARCH of Hansen, Huang and Shek (2012) adds a second source of information on the volatility, a
        realized measure $$x_t$$ of every period, and models how it relates to the conditional variance; a realized
        measure reacts to a change in volatility faster than squared returns do.

        The formula for the Realized GARCH takes the daily Parkinson (1980) variance of the High and Low prices as
        the realized measure $$x_t$$:

        - x_t = ln(High_t / Low_t)^2 / (4 * ln(2))

        The log variance then follows the last log variance and the last log realized measure, with $$omega$$ a constant,
        $$beta$$ the weight of the last log variance and $$gamma$$ that of the realized measure:

        - ln(sigma_t^2) = omega + beta * ln(sigma(t-1)^2) + gamma * ln(x(t-1))

        A measurement equation ties the realized measure to the conditional variance, with $$xi$$ and $$phi$$ its level
        and slope, $$tau_1$$ and $$tau_2$$ a leverage function of the standardized shock $$z_t = e_t / sigma_t$$ and
        $$u_t$$ a normal measurement error with mean 0 and variance $$sigma_u^2$$:

        - ln(x_t) = xi + phi * ln(sigma_t^2) + tau_1 * z_t + tau_2 * (z_t^2 - 1) + u_t

        A high $$gamma$$ means the realized measure drives the variance; the persistence is $$beta + gamma * phi$$. A
        negative $$tau_1$$ means that a fall raises the realized measure more than a rise of the same size.

        For more information about the methods, see the following papers:

        - Generalized Autoregressive Conditional Heteroskedasticity Model: Engle, R.F. (1982). "Autoregressive
        Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation." Econometrica,
        50(4), 987-1007.
        - Generalized Autoregressive Conditional Heteroskedasticity Model: Bollerslev, T. (1986). "Generalized
        Autoregressive Conditional Heteroskedasticity." Journal of Econometrics, 31(3), 307-327.
        - Glosten-Jagannathan-Runkle GARCH: Glosten, L.R., Jagannathan, R. and Runkle, D.E. (1993). "On the Relation
        between the Expected Value and the Volatility of the Nominal Excess Return on Stocks." The Journal of
        Finance, 48(5), 1779-1801.
        - Exponential GARCH: Nelson, D.B. (1991). "Conditional Heteroskedasticity in Asset Returns: A New Approach."
        Econometrica, 59(2), 347-370.
        - Integrated GARCH: Engle, R.F. and Bollerslev, T. (1986). "Modelling the Persistence of Conditional
        Variances." Econometric Reviews, 5(1), 1-50.
        - Integrated GARCH: J.P. Morgan and Reuters (1996). "RiskMetrics Technical Document." 4th edition.
        - Asymmetric Power ARCH: Ding, Z., Granger, C.W.J. and Engle, R.F. (1993). "A Long Memory Property of Stock
        Market Returns and a New Model." Journal of Empirical Finance, 1(1), 83-106.
        - Threshold GARCH: Zakoian, J.M. (1994). "Threshold Heteroskedastic Models." Journal of Economic Dynamics and
        Control, 18(5), 931-955.
        - Nonlinear GARCH: Higgins, M.L. and Bera, A.K. (1992). "A Class of Nonlinear ARCH Models." International
        Economic Review, 33(1), 137-158.
        - Absolute Value GARCH, Nonlinear Asymmetric GARCH, Threshold GARCH, Nonlinear GARCH: Hentschel, L. (1995).
        "All in the Family: Nesting Symmetric and Asymmetric GARCH Models." Journal of Financial Economics, 39(1),
        71-104.
        - Nonlinear Asymmetric GARCH: Engle, R.F. and Ng, V.K. (1993). "Measuring and Testing the Impact of News on
        Volatility." The Journal of Finance, 48(5), 1749-1778.
        - Component GARCH: Engle, R.F. and Lee, G.G.J. (1999). "A Long-Run and Short-Run Component Model of Stock
        Return Volatility." In Cointegration, Causality and Forecasting, Oxford University Press, 475-497.
        - Fractionally Integrated GARCH: Baillie, R.T., Bollerslev, T. and Mikkelsen, H.O. (1996). "Fractionally
        Integrated Generalized Autoregressive Conditional Heteroskedasticity." Journal of Econometrics, 74(1), 3-30.
        - Fractionally Integrated GARCH: Conrad, C. and Haag, B.R. (2006). "Inequality Constraints in the
        Fractionally Integrated GARCH Model." Journal of Financial Econometrics, 4(3), 413-449.
        - Fractionally Integrated GARCH, ARFIMA mean: Granger, C.W.J. and Joyeux, R. (1980). "An Introduction to
        Long-Memory Time Series Models and Fractional Differencing." Journal of Time Series Analysis, 1(1), 15-29.
        - Fractionally Integrated GARCH, ARFIMA mean: Hosking, J.R.M. (1981). "Fractional Differencing." Biometrika,
        68(1), 165-176.
        - Realized GARCH: Hansen, P.R., Huang, Z. and Shek, H.H. (2012). "Realized GARCH: A Joint Model for Returns
        and Realized Measures of Volatility." Journal of Applied Econometrics, 27(6), 877-906.
        - Realized GARCH: Parkinson, M. (1980). "The Extreme Value Method for Estimating the Variance of the Rate of
        Return." Journal of Business, 53(1), 61-65.
        - GARCH-in-mean: Engle, R.F., Lilien, D.M. and Robins, R.P. (1987). "Estimating Time Varying Risk Premia in
        the Term Structure: The ARCH-M Model." Econometrica, 55(2), 391-407.

        Also known as:
        - Generalized Autoregressive Conditional Heteroskedasticity Model: GARCH, GARCH(1, 1), sGARCH, GARCH-in-mean,
        ARCH-M, ARMA-GARCH
        - Glosten-Jagannathan-Runkle GARCH: GJR-GARCH, GJR
        - Exponential GARCH: EGARCH, log-GARCH
        - Integrated GARCH: IGARCH, iGARCH
        - Asymmetric Power ARCH: APARCH, apARCH, power GARCH
        - Threshold GARCH: TGARCH, threshold ARCH, TARCH
        - Nonlinear GARCH: NGARCH, nonlinear ARCH, NARCH
        - Absolute Value GARCH: AVGARCH, family GARCH, fGARCH
        - Nonlinear Asymmetric GARCH: NAGARCH, nonlinear asymmetric GARCH
        - Component GARCH: CGARCH, csGARCH, two-component GARCH
        - Fractionally Integrated GARCH: FIGARCH, long memory volatility
        - Realized GARCH: RealGARCH, realGARCH

        Referenced against:
        - arch, GARCH (Generalized Autoregressive Conditional Heteroskedasticity Model): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, GARCH (Glosten-Jagannathan-Runkle GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, EGARCH (Exponential GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.EGARCH.html
        - arch, APARCH (Asymmetric Power ARCH, Threshold GARCH, Nonlinear GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.APARCH.html
        - arch, FIGARCH (Fractionally Integrated GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.FIGARCH.html
        - arch, ARCHInMean (GARCH-in-mean): https://bashtage.github.io/arch/univariate/generated/arch.univariate.ARCHInMean.html

        Shares similar logic:
        - rugarch (R), ugarchspec (Generalized Autoregressive Conditional Heteroskedasticity Model, Integrated GARCH, Asymmetric Power ARCH, Threshold GARCH, Nonlinear GARCH, Absolute Value GARCH, Nonlinear Asymmetric GARCH, Component GARCH, Realized GARCH, ARFIMA mean): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L21
        - rugarch (R), ugarchfit: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1059

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            time_steps (int, optional): Time steps to calculate GARCH for. Defaults to None, which uses the length of the
                returns.
            optimization_t (int, optional): Time steps to optimize GARCH for. It is only used if no weights are given.
                Defaults to None, which uses the length of the returns.
            within_period (bool, optional): Whether to calculate GARCH within the specified period or for the entire
            period. Thus whether to look at the GARCH within a specific year (if period = 'yearly') or look at the
            entirety of all years. Defaults to False.
            method (str, optional): The model. Options are: "garch" (Generalized Autoregressive Conditional
                Heteroskedasticity Model, GARCH of order 1, 1), "gjr" (Glosten-Jagannathan-Runkle GARCH, GJR-GARCH of
                order 1, 1, 1), "egarch" (Exponential GARCH, EGARCH of order 1, 1), "igarch" (Integrated GARCH, IGARCH
                of order 1, 1), "aparch" (Asymmetric Power ARCH, APARCH of order 1, 1), "tgarch" (Threshold GARCH,
                TGARCH), "ngarch" (Nonlinear GARCH, NGARCH), "avgarch" (Absolute Value GARCH, AVGARCH), "nagarch"
                (Nonlinear Asymmetric GARCH, NAGARCH), "component" (Component GARCH, CGARCH), "figarch" (Fractionally
                Integrated GARCH, FIGARCH of order 1, d, 1), "realized" (Realized GARCH, of order 1, 1 on the daily
                Parkinson variance). Defaults to "garch".
            distribution (str, optional): The distribution of the standardized innovations z_t. Options are: "normal"
                (normal), "t" (Student-t, with a Shape v > 2), "skewt" (Hansen's skewed Student-t, with a Shape and a
                Skew λ in (-1, 1)), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t, the same
                distribution with a Skew ξ = √((1 + λ) / (1 - λ)), as in R's rugarch), "ged" (generalized error
                distribution, with a Shape v, 2 for the normal), "johnson_su" (Johnson's SU, with a Shape and a Skew).
                Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (zero mean, the returns themselves are the
                shocks), "constant" (constant mean Mu), "arma" (ARMA(1, 1)), "in_mean" (GARCH-in-mean, Mu + Lambda *
                sigma_t), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            output (str, optional): What to return. Options are: "variance" (the conditional variance sigma_t^2),
                "standardized_residuals" (z_t = e_t / sigma_t, which should look like independent draws from the
                chosen distribution when the model fits), "long_run_variance" (the long-run component q_t of the
                component GARCH). Defaults to "variance".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the GARCH values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | pd.Series: GARCH values: the conditional variance of every period, a variance per
            period of the returns (daily for daily returns), not annualized.

        Notes:
        - Every asset is fitted on its own available returns, so an asset with a shorter history (or a gap)
        does not shorten the sample of the others; dates without a return for an asset are NaN.
        - The EGARCH fit is a deterministic multi-start search that takes far longer than the GARCH and
        GJR-GARCH fits, about 45 seconds per ticker of daily returns. The AVGARCH and NAGARCH recursions and the
        GARCH-in-mean filter also run step by step and take several times longer than the other models; the
        realized GARCH (eight parameters) and the ARFIMA mean (a fractional difference over the whole sample in
        every step of the search) take 10 to 15 seconds per ticker of ten years of daily returns, FIGARCH 2 to 5;
        the others take one to a few seconds.
        - The realized GARCH takes daily returns over the entire period (not within periods): its realized measure is the
          daily Parkinson variance, which leaves out the overnight move and so sits below the close-to-close variance;
          $$xi$$ and $$phi$$ absorb that level. A day without a positive High-Low range takes the expected measure given
          its return.
        - FIGARCH keeps every ARCH(∞) weight non-negative, the condition of Conrad and Haag (2006) for a
        non-negative variance, a wider region than the arch package's bounds ($$phi$$ from 0 to $$(1 - D) / 2$$ and
        $$beta <= D + phi$$); where the fit stays inside the arch bounds both agree.
        - Every model other than GARCH, GJR-GARCH and EGARCH with normal innovations and a zero mean is fitted on
        the returns divided by their standard deviation, which puts every parameter on a scale of about 1, and the
        parameters are converted back (see `get_garch_parameters`).
        - Take the square root for the conditional volatility; see `get_garch_forecast` for the variance forecast
        beyond the last observation and `get_garch_parameters` for the fitted parameters, their constraints and the
        fit diagnostics. The parameters are fitted on the whole sample, so the variance of an early period uses
        parameters estimated with later returns.

        - The innovations $$z_t$$ follow `distribution` and the shocks $$e_t$$ the `mean` model. The shock $$e_t$$ of each
        mean model is, in the order zero, constant, ARMA, GARCH-in-mean and ARFIMA (the last two lines), with $$AR_1$$ and
        $$MA_1$$ the AR(1) and MA(1) parameters, $$lambda$$ the in-mean weight and $$w_t$$ the fractionally differenced
        returns:

        - e_t = r_t
        - e_t = r_t - mu
        - e_t = r_t - mu - AR_1 * r(t-1) - MA_1 * e(t-1)
        - e_t = r_t - mu - lambda * sigma_t
        - e_t = w_t - AR_1 * w(t-1) - MA_1 * e(t-1)
        - w_t = (1 - L)^D * (r_t - mu)

        - The ARMA mean starts from the second return, with $$e_1 = 0$$ before it. The ARFIMA mean takes the fractional
        difference with the lag operator L over the returns from the first, with D its Fractional D.
        - Every recursion starts from the Backcast, an exponentially weighted average (decay 0.94) of the first 75
        squared shocks of the mean model at its starting values (the returns less their average for a constant or
        in-mean mean, the residuals of the least-squares AR(1) for the ARMA and ARFIMA means), as in the arch package.
        It stands in for the squared shock and the variance before the sample. The leverage term of GJR-GARCH enters
        at its expectation and the shock terms of EGARCH at zero, so the first variance of each model is:

        - sigma_1^2 = omega + (alpha + beta) * Backcast
        - sigma_1^2 = omega + (alpha + gamma / 2 + beta) * Backcast
        - ln(sigma_1^2) = omega + beta * ln(Backcast)
        - sigma_1^2 = omega + Backcast
        - sigma_1^delta = omega + (alpha + beta) * Backcast^(delta / 2)
        - q_1 = omega + rho * Backcast
        - sigma_1^2 = q_1

        - The lines are the GARCH, GJR-GARCH, EGARCH and IGARCH, the power and family models (APARCH, TGARCH,
        NGARCH, AVGARCH and NAGARCH, each with its own power $$delta$$) and the component GARCH. FIGARCH takes the
        Backcast for every squared shock before the first return, and the realized GARCH also starts its realized
        measure from a backcast of it.
        - The parameters maximize the log-likelihood of the innovation distribution, which for the default normal
        distribution means minimizing the sum of $$ln(sigma_t^2) + e_t^2 / sigma_t^2$$; the log variance of EGARCH is
        kept within [-20, 20]. EGARCH subtracts $$sqrt(2 / pi)$$, the expected absolute value of a standard normal shock,
        for every innovation distribution.
        - FIGARCH is the ARCH(∞) form of
          $$(1 - beta * L) * sigma_t^2 = omega + (1 - beta * L - (1 - phi * L) * (1 - L)^D) * e_t^2$$,
        truncated at 1,000 lags.
        - The realized GARCH takes the daily Parkinson variance of the High and Low prices as its realized measure,
        in place of the intraday realized variance of Hansen, Huang and Shek (2012).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_garch().tail(5)
        ```

        Which returns:

        | Date       |   BTCUSD |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-27 |   0.0004 |             |
        | 2025-12-28 |   0.0004 |             |
        | 2025-12-29 |   0.0004 |      0.0001 |
        | 2025-12-30 |   0.0004 |      0      |
        | 2025-12-31 |   0.0004 |      0      |
        """
        garch_model.validate_garch_family(method, distribution, mean)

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

        # Only rows without any return are dropped: every column is fitted on its own non-missing returns, so a ticker that listed later (or has a gap) does not cut the others down to its history.  # noqa: E501
        returns = self._get_returns(period, within_period).dropna(how="all")

        garch_sigma_2 = garch_model.get_garch_family(
            returns=returns,
            method=method,
            distribution=distribution,
            mean=mean,
            output=output,
            time_steps=time_steps,
            optimization_t=optimization_t,
            realized_measure=self._get_realized_measure(method, period, within_period),
        )

        garch_sigma_2 = garch_sigma_2.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=garch_sigma_2,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_garch_forecast(
        self,
        period: str | None = None,
        forecast_steps: int = 10,
        within_period: bool = False,
        method: Literal[
            "garch",
            "gjr",
            "egarch",
            "igarch",
            "aparch",
            "tgarch",
            "ngarch",
            "avgarch",
            "nagarch",
            "component",
            "figarch",
            "realized",
        ] = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the GARCH variance forecast ($$sigma_2$$): the conditional variance a GARCH model expects for each
        period after the last return, as a volatility shock fades towards its long-run level.

        The GARCH volatility forecast is given as a variance, the square of the volatility: the conditional variance
        that a fitted GARCH model expects for each period after the last return. GARCH (Generalized Autoregressive
        Conditional Heteroskedasticity) is a stochastic model for time series that captures volatility clusters, used
        for instance for stock returns and inflation, and generalises the ARCH models. After a shock the forecast fades
        from the latest variance towards the long-run level of the model, at a speed set by its persistence.

        The model is a GARCH(1, 1) or one of its variants: the asymmetric GJR-GARCH(1, 1, 1) and EGARCH(1, 1),
        IGARCH(1, 1), APARCH(1, 1), the TGARCH, NGARCH, AVGARCH and NAGARCH sub-models of family GARCH, the component
        GARCH, FIGARCH(1, d, 1) and the realized GARCH, with any of its innovation distributions and mean models.

        The formula for the GARCH forecast is as follows:

        - sigma_{n+h}^2 = sigma_L^2 + (sigma_{n+1}^2 - sigma_L^2) * (alpha + beta)^(h - 1)
        - sigma_L^2 = omega / (1 - alpha - beta)

        The formula for GJR-GARCH is as follows:

        - sigma_{n+h}^2 = sigma_L^2 + (sigma_{n+1}^2 - sigma_L^2) * (alpha + gamma / 2 + beta)^(h - 1)
        - sigma_L^2 = omega / (1 - alpha - gamma / 2 - beta)

        The formula for EGARCH, with L the long-run log variance and Phi the standard normal CDF, is as follows:

        - L_h = L + beta^(h - 1) * (ln(sigma_{n+1}^2) - L)
        - L = omega / (1 - beta)
        - sigma_{n+h}^2 = exp(L_h) * prod(k=0..h-2, exp(-a_k * sqrt(2 / pi)) * E(exp(a_k * abs(z) + g_k * z)))
        - E(exp(a * abs(z) + g * z)) = exp((a + g)^2 / 2) * Phi(a + g) + exp((a - g)^2 / 2) * Phi(a - g)
        - a_k = beta^k * alpha
        - g_k = beta^k * gamma

        The formula for IGARCH is as follows:

        - sigma_{n+h}^2 = sigma_{n+1}^2 + (h - 1) * omega

        The formula for APARCH, TGARCH, NGARCH, AVGARCH and NAGARCH is as follows, with $$s_t = sigma_t^d$$ the power of
        the volatility, d the power of the model ($$delta$$, 1 for TGARCH and AVGARCH, 2 for NAGARCH) and P the
        persistence of the model:

        - s_{n+h} = omega + P * s_{n+h-1}
        - sigma_{n+h}^2 = s_{n+h}^(2 / d)

        The formula for component GARCH is as follows:

        - sigma_{n+h}^2 = q_{n+h} + (alpha + beta)^(h - 1) * (sigma_{n+1}^2 - q_{n+1})
        - q_{n+h} = omega + rho * q_{n+h-1}

        The formula for FIGARCH, with the squared residuals up to the last return and the forecast variance
        $$sigma_{n+j}^2$$ in place of $$e_{n+j}^2$$ after it, is as follows:

        - sigma_{n+h}^2 = omega / (1 - beta) + sum(k=1..1000, lambda_k * E(e_{n+h-k}^2))

        The formula for the realized GARCH, with the expected realized measure in place of the measure, is as
        follows:

        - ln(sigma_{n+h}^2) = omega + gamma * xi + (beta + gamma * phi) * ln(sigma_{n+h-1}^2)
        - sigma_{n+h}^2 = exp(ln(sigma_{n+h}^2))

        Where n is the last observation, $$h = 1$$, ..., H the forecast step up to the number of forecast steps H,
        $$sigma_{n+1}^2$$ the one-step-ahead variance of the fitted recursion and $$sigma_L^2$$ the long-run variance. The
        leverage term of GJR-GARCH enters at its expectation, $$gamma / 2$$, as a negative shock is as likely as a
        positive one. The EGARCH forecast is the expected variance (Nelson, 1991, Theorem 2.1): every future shock
        multiplies it by the expected exponential of its weighted shock term, in closed form for normal innovations
        and over the distribution for the generalized error distribution. Under the Student-t, skewed Student-t and
        Johnson SU distributions that expectation is infinite (their tails are heavier than exponential), so there
        the EGARCH forecast is the exponential of the expected log variance, with the shock term at
        $$alpha * (E(abs(z)) - sqrt(2 / pi))$$. The other models take the shock terms at their expectation over the
        innovation distribution, which makes the recursion of the power of the volatility linear; transforming its
        forecast back understates the expected variance somewhat (Jensen's inequality) when the power is not 2. With a
        skewed distribution the leverage term of GJR-GARCH enters at $$gamma * E(min(z, 0)^2)$$ instead of
        $$gamma / 2$$. The mean model only changes the residuals the recursion runs on. The forecasts are variances
        per period of the returns, not annualized.

        For more information about the methods, see the following sources:

        - Finance Compact Plus Band 1, by Yvonne Seler Zimmerman and Heinz Zimmerman; ISBN: 978-3-907291-31-1
        - Glosten, L.R., Jagannathan, R., and Runkle, D.E. (1993). "On the Relation
        between the Expected Value and the Volatility of the Nominal Excess Return on
        Stocks." The Journal of Finance, 48(5), 1779-1801.
        - Nelson, D.B. (1991). "Conditional Heteroskedasticity in Asset Returns: A New
        Approach." Econometrica, 59(2), 347-370.

        - Ding, Z., Granger, C.W.J. and Engle, R.F. (1993). "A Long Memory Property of Stock Market Returns and
        a New Model." Journal of Empirical Finance, 1(1), 83-106.
        - Engle, R.F. and Lee, G.G.J. (1999). "A Long-Run and Short-Run Component Model of Stock Return
        Volatility." In Cointegration, Causality and Forecasting, Oxford University Press, 475-497.

        Also known as: GARCH volatility forecast.

        Referenced against:
        - arch, GARCH (GJR-GARCH forecast): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, GARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, GARCH (GJR-GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, EGARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.EGARCH.html
        - arch, APARCH (APARCH, TGARCH, NGARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.APARCH.html
        - arch, FIGARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.FIGARCH.html
        - arch, ARCHInMean (GARCH-in-mean): https://bashtage.github.io/arch/univariate/generated/arch.univariate.ARCHInMean.html

        Shares similar logic:
        - rugarch (R), ugarchforecast: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1071

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            forecast_steps (int, optional): Time steps to calculate GARCH and to forecast sigma_2 values for. Defaults to 10.
            within_period (bool, optional): Whether to calculate GARCH within each specified period or all
            at once. Thus whether to look at the GARCH within each specific year (if period = 'yearly') or
            look at the entirety of all years. Within periods, each period's forecast continues from its own
            last return, with a column per ticker and period and the steps ahead (1 to forecast_steps) as rows.
            Defaults to False.
            method (str, optional): The model. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch" (threshold GARCH),
                "ngarch" (nonlinear GARCH), "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH),
                "component" (component GARCH), "figarch" (FIGARCH(1, d, 1)), "realized" (realized GARCH(1, 1) on the
                daily Parkinson variance). Defaults to "garch".
            distribution (str, optional): The distribution of the standardized innovations z_t. Options are: "normal"
                (normal), "t" (Student-t, with a Shape v > 2), "skewt" (Hansen's skewed Student-t, with a Shape and a
                Skew λ in (-1, 1)), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t, the same
                distribution with a Skew ξ = √((1 + λ) / (1 - λ)), as in R's rugarch), "ged" (generalized error
                distribution, with a Shape v, 2 for the normal), "johnson_su" (Johnson's SU, with a Shape and a Skew).
                Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (zero mean, the returns themselves are the
                shocks), "constant" (constant mean Mu), "arma" (ARMA(1, 1)), "in_mean" (GARCH-in-mean, Mu + Lambda *
                sigma_t), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the GARCH values over time. Defaults to
            False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | pd.Series: sigma_2 forecast values: the expected variance of every period after the
            last return, a variance per period of the returns, not annualized.

        Notes:
        - Every asset is fitted on its own available returns, so an asset with a shorter history (or a gap)
        does not shorten the sample of the others.
        - The EGARCH fit is a deterministic multi-start search that takes far longer than the GARCH and
        GJR-GARCH fits, about 45 seconds per ticker of daily returns. The AVGARCH and NAGARCH recursions and the
        GARCH-in-mean filter also run step by step and take several times longer than the other models; the
        others take one to a few seconds per ticker of ten years of daily returns.
        - Every model other than GARCH, GJR-GARCH and EGARCH with normal innovations and a zero mean is fitted on
        the returns divided by their standard deviation, which puts every parameter on a scale of about 1, and the
        parameters are converted back (see `get_garch_parameters`).
        - The number of forecast steps H defaults to 10.
        - Related measures: `get_garch`, `get_garch_parameters`, `get_garch_simulation`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_garch_forecast()
        ```

        Which returns:

        |            |   ^GSPC |   Benchmark |
        |:-----------|--------:|------------:|
        | 2026-01-01 |  0.0001 |      0      |
        | 2026-01-02 |  0.0001 |      0.0001 |
        | 2026-01-05 |  0.0001 |      0.0001 |
        | 2026-01-06 |  0.0001 |      0.0001 |
        | 2026-01-07 |  0.0001 |      0.0001 |
        | 2026-01-08 |  0.0001 |      0.0001 |
        | 2026-01-09 |  0.0001 |      0.0001 |
        | 2026-01-12 |  0.0001 |      0.0001 |
        | 2026-01-13 |  0.0001 |      0.0001 |
        | 2026-01-14 |  0.0001 |      0.0001 |
        """
        garch_model.validate_garch_family(method, distribution, mean)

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

        # Only rows without any return are dropped: every column is fitted on its own non-missing returns, so a ticker that listed later (or has a gap) does not cut the others down to its history.  # noqa: E501
        returns = self._get_returns(period, within_period).dropna(how="all")

        sigma_2_forecast = garch_model.get_garch_family_forecast(
            returns,
            method=method,
            distribution=distribution,
            mean=mean,
            forecast_steps=forecast_steps,
            realized_measure=self._get_realized_measure(method, period, within_period),
        )
        # Within periods each period has a forecast of its own from its last return onward,
        # so the rows are the steps ahead rather than dates.
        sigma_2_forecast.index = (
            pd.RangeIndex(1, forecast_steps + 1, name="Step")
            if within_period
            else _forecast_index(returns.index, period, forecast_steps)
        )

        return finalize_dataset(
            dataset=sigma_2_forecast,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_garch_parameters(
        self,
        period: str | None = None,
        optimization_t: int | None = None,
        method: Literal[
            "garch",
            "gjr",
            "egarch",
            "igarch",
            "aparch",
            "tgarch",
            "ngarch",
            "avgarch",
            "nagarch",
            "component",
            "figarch",
            "realized",
        ] = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        diagnostics: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the parameters of a GARCH model fitted to the returns: how strongly volatility reacts to a
        shock, how long it lasts and the level it reverts to.

        GARCH (Generalized Autoregressive Conditional Heteroskedasticity) is a stochastic model for time series that
        captures volatility clustering. Its parameters say how strongly volatility reacts to a shock, how long the shock
        lasts and the level the volatility reverts to. A positive $$gamma$$ of GJR-GARCH, or a negative $$gamma$$ of
        EGARCH, indicates the presence of a leverage effect (negative shocks raise volatility by more than positive ones
        of the same size), which symmetric GARCH cannot represent.

        The model is a GARCH(1, 1), or one of its variants, fitted to the historical returns. Its parameters are
        $$omega$$, $$alpha$$ and $$beta$$, with the $$gamma$$ of the leverage effect for GJR-GARCH, EGARCH, APARCH, TGARCH
        and AVGARCH, the power $$delta$$ of APARCH and NGARCH, the Shift of AVGARCH and NAGARCH, the $$rho$$ and $$phi$$
        of the long-run component of component GARCH, the $$phi$$, D and $$beta$$ of FIGARCH, the $$beta$$, $$gamma$$ and
        measurement equation ($$xi$$, $$phi$$, $$tau_1$$, $$tau_2$$, $$sigma_u$$) of the realized GARCH, the parameters of
        the mean model ($$mu$$, AR(1), MA(1), $$lambda$$, Fractional D) and the Shape and Skew of the innovation
        distribution. The diagnostics add the persistence, half-life and unconditional variance of the model, the
        log-likelihood and information criteria, and the standard and robust standard error of every parameter.

        The formula for GARCH is as follows:

        - sigma_t^2 = omega + alpha * e(t-1)^2 + beta * sigma(t-1)^2

        The formula for GJR-GARCH is as follows:

        - sigma_t^2 = omega + (alpha + gamma * I(t-1)) * e(t-1)^2 + beta * sigma(t-1)^2

        The formula for EGARCH is as follows:

        - ln(sigma_t^2) = omega + alpha * (abs(z(t-1)) - sqrt(2 / pi)) + gamma * z(t-1) + beta * ln(sigma(t-1)^2)

        The other models follow their own variance recursions. The formula for the log-likelihood is as follows,
        with $$e_t$$ the residuals of the mean model and f the density of the standardized innovation distribution:

        - Log Likelihood = sum(t=1..n, ln(f(z_t)) - ln(sigma_t^2) / 2)
        - z_t = e_t / sigma_t
        - ln(f(z)) = -(ln(2 * pi) + z^2) / 2

        The last line is the density of the normal distribution, for which the log-likelihood comes down to
        $$-sum(ln(sigma_t^2) + e_t^2 / sigma_t^2) / 2$$ up to a constant.

        The persistence is $$alpha + beta$$ for GARCH, $$beta$$ for EGARCH (the persistence of the log variance), 1 for
        IGARCH, $$rho$$ for component GARCH, and for FIGARCH 1 when $$D > 0$$ and $$phi$$ when $$D = 0$$. The formula for
        the persistence of the other models is as follows, with z a standardized innovation of the chosen distribution:

        - Persistence = alpha + gamma * E(min(z, 0)^2) + beta
        - Persistence = alpha * E((abs(z) - gamma * z)^delta) + beta
        - Persistence = alpha * E((abs(z - Shift) - gamma * (z - Shift))^d) + beta
        - Persistence = beta + gamma * phi

        The lines are GJR-GARCH, APARCH with TGARCH and NGARCH, AVGARCH ($$d = 1$$) with NAGARCH ($$d = 2$$) and the
        realized GARCH (the persistence of the log variance).

        The formula for the unconditional variance is as follows, with d the power of the model (2, $$delta$$, or 1 for
        TGARCH and AVGARCH):

        - Unconditional Variance = (omega / (1 - Persistence))^(2 / d)
        - Unconditional Variance = omega / (1 - rho)
        - Unconditional Variance = exp(omega / (1 - beta)) * prod(k=0..K, E(exp(beta^k * (alpha * (abs(z) - sqrt(2 / pi)) + gamma * z))))
        - Unconditional Variance = exp((omega + gamma * xi) / (1 - beta - gamma * phi))

        The lines are the models with a power, component GARCH, EGARCH (the expected variance, Nelson, 1991, Theorem
        2.1, with K the number of factors after which the rest no longer changes the product, with the expectation in closed form for normal innovations; under the Student-t, skewed Student-t and
        Johnson SU distributions it is infinite and the factors are those of the expected log variance) and the
        realized GARCH. IGARCH and FIGARCH with $$D > 0$$ have none (NaN).

        The formula for the half-life, the information criteria and the standard errors is as follows, with LL the
        log-likelihood, k the number of estimated parameters, n the number of returns in the likelihood and Diag the
        diagonal of a matrix:

        - Half Life = ln(0.5) / ln(Persistence)
        - AIC = (-2 * LL + 2 * k) / n
        - BIC = (-2 * LL + k * ln(n)) / n
        - Shibata = -2 * LL / n + ln((n + 2 * k) / n)
        - Hannan Quinn = (-2 * LL + 2 * k * ln(ln(n))) / n
        - Standard Error = sqrt(Diag(H^(-1)))
        - Robust Standard Error = sqrt(Diag(H^(-1) * J * H^(-1)))

        Where $$e_t$$ is the shock of period t, the return $$r_t$$ less the mean of the mean model (the return itself
        with the default zero mean), $$I(t-1)$$ is 1 when $$e(t-1) < 0$$ and 0 otherwise and $$z_t = e_t / sigma_t$$. The parameters maximize the log-likelihood within the bounds that keep the variance
        positive and the model stationary, such as $$omega$$, $$alpha$$ and $$beta$$ above 0 and $$alpha + beta$$ below 1
        for GARCH. The realized GARCH maximizes the joint log-likelihood of the returns and the realized measure (Hansen,
        Huang and Shek, 2012), so its information criteria do not compare with those of the other models.

        The persistence is the factor by which a shock carries over to the next period on average, and the half-life
        the number of periods until half of it has faded. The information criteria are per observation, so the lowest
        value marks the preferred model among fits on the same returns. The standard errors come from the Hessian H of
        the log-likelihood and the robust ones (Bollerslev and Wooldridge, 1992) also from the outer product J of the
        scores of every observation; the robust ones remain valid when the innovation distribution is misspecified
        (quasi maximum likelihood).

        With $$alpha + beta$$ (the persistence) close to 1, a volatility shock of daily returns fades over weeks rather
        than days. The long-run variance the model reverts to is $$omega / (1 - alpha - beta)$$.

        For more information about the methods, see the following sources:

        - Finance Compact Plus Band 1, by Yvonne Seler Zimmerman and Heinz Zimmerman; ISBN: 978-3-907291-31-1
        - Glosten, L.R., Jagannathan, R., and Runkle, D.E. (1993). "On the Relation
        between the Expected Value and the Volatility of the Nominal Excess Return on
        Stocks." The Journal of Finance, 48(5), 1779-1801.
        - Nelson, D.B. (1991). "Conditional Heteroskedasticity in Asset Returns: A New
        Approach." Econometrica, 59(2), 347-370.

        - Ding, Z., Granger, C.W.J. and Engle, R.F. (1993). "A Long Memory Property of Stock Market Returns and
        a New Model." Journal of Empirical Finance, 1(1), 83-106.
        - Hentschel, L. (1995). "All in the Family: Nesting Symmetric and Asymmetric GARCH Models." Journal of
        Financial Economics, 39(1), 71-104.
        - Bollerslev, T. (1987). "A Conditionally Heteroskedastic Time Series Model for Speculative Prices and
        Rates of Return." The Review of Economics and Statistics, 69(3), 542-547.
        - Hansen, B.E. (1994). "Autoregressive Conditional Density Estimation." International Economic Review,
        35(3), 705-730.
        - Fernández, C. and Steel, M.F.J. (1998). "On Bayesian Modeling of Fat Tails and Skewness." Journal of
        the American Statistical Association, 93(441), 359-371.
        - Johnson, N.L. (1949). "Systems of Frequency Curves Generated by Methods of Translation." Biometrika,
        36(1/2), 149-176.
        - Bollerslev, T. and Wooldridge, J.M. (1992). "Quasi-Maximum Likelihood Estimation and Inference in
        Dynamic Models with Time-Varying Covariances." Econometric Reviews, 11(2), 143-172.
        - Conrad, C. and Haag, B.R. (2006). "Inequality Constraints in the Fractionally Integrated GARCH Model."
        Journal of Financial Econometrics, 4(3), 413-449.
        - Hansen, P.R., Huang, Z. and Shek, H.H. (2012). "Realized GARCH: A Joint Model for Returns and Realized
        Measures of Volatility." Journal of Applied Econometrics, 27(6), 877-906.


        Also known as: GARCH coefficients.

        Referenced against:
        - arch, GARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, GARCH (GJR-GARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html
        - arch, EGARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.EGARCH.html
        - arch, APARCH (APARCH, TGARCH, NGARCH): https://bashtage.github.io/arch/univariate/generated/arch.univariate.APARCH.html
        - arch, FIGARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.FIGARCH.html
        - arch, ARCHInMean (GARCH-in-mean): https://bashtage.github.io/arch/univariate/generated/arch.univariate.ARCHInMean.html
        - arch, GARCH (classic and robust standard errors, information criteria): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html

        Shares similar logic:
        - rugarch (R), ugarchspec (sGARCH, iGARCH, apARCH, fGARCH, csGARCH, realGARCH, ARFIMA mean): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L21
        - rugarch (R), ugarchfit: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1059
        - rugarch (R), persistence: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L2529
        - rugarch (R), halflife: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L2490
        - rugarch (R), uncvariance: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L3036
        - rugarch (R), infocriteria: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L2063

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            optimization_t (int, optional): Time steps of the returns series to use for the optimization.
            Defaults to the full length of the returns series.
            method (str, optional): The model. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch" (threshold GARCH),
                "ngarch" (nonlinear GARCH), "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH),
                "component" (component GARCH), "figarch" (FIGARCH(1, d, 1)), "realized" (realized GARCH(1, 1) on the
                daily Parkinson variance). Defaults to "garch".
            distribution (str, optional): The distribution of the standardized innovations z_t. Options are: "normal"
                (normal), "t" (Student-t, with a Shape v > 2), "skewt" (Hansen's skewed Student-t, with a Shape and a
                Skew λ in (-1, 1)), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t, the same
                distribution with a Skew ξ = √((1 + λ) / (1 - λ)), as in R's rugarch), "ged" (generalized error
                distribution, with a Shape v, 2 for the normal), "johnson_su" (Johnson's SU, with a Shape and a Skew).
                Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (zero mean, the returns themselves are the
                shocks), "constant" (constant mean Mu), "arma" (ARMA(1, 1)), "in_mean" (GARCH-in-mean, Mu + Lambda *
                sigma_t), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            diagnostics (bool, optional): Whether to add the Persistence, Half-Life (in periods), Unconditional
                Variance, Log-Likelihood, AIC, BIC, Shibata and Hannan-Quinn criteria and the Standard Error and Robust
                Standard Error of every parameter. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Omega, Alpha and Beta values per asset, with Gamma between Alpha and Beta for
            GJR-GARCH and EGARCH, the other parameters of the model as listed above (Beta = 1 - Alpha for
            IGARCH) and, with the diagnostics, the diagnostics below them. Omega and the unconditional variance
            are per period of the returns, not annualized.

        Notes:
        - Every asset is fitted on its own available returns, so an asset with a shorter history (or a gap)
        does not shorten the sample of the others.
        - GJR-GARCH nests GARCH ($$gamma = 0$$), so its fit never ends at a lower log-likelihood than the
        GARCH(1, 1) fit: if the search does, the GARCH weights with a $$gamma$$ of 0 are returned.
        - EGARCH's log-variance parameterization is less constrained than plain GARCH, which makes it
        prone to unstable, boundary-hugging fits on short return histories, which include quarterly
        data over a few years. Prefer daily or weekly returns. Its fit is a deterministic multi-start search
        that takes far longer than the others, about 45 seconds per ticker of daily returns.
        - The fitted parameters serve directly, for example to seed a separate volatility simulation, where the GARCH
        model and the GARCH forecast give the (forecasted) conditional variance path.
        - The log-likelihood is maximized with L-BFGS-B from a domain-informed initial guess and 32 points of a Sobol
        sequence, finished with Nelder-Mead, on the parameters scaled to their bounds. When the maximum lies on (or
        within 1e-3 of) the stationarity constraint, a final SLSQP step with that constraint converges onto it, as the
        arch package's fit does, so the parameters are the same on every machine. The models other than GARCH,
        GJR-GARCH and EGARCH with normal innovations and no mean are fitted on the returns divided by their standard
        deviation, and their parameters converted back. The variance recursion starts from a backcast, an exponentially
        weighted average (decay 0.94) of the first 75 squared returns, as the arch package does, so the estimates agree
        with it. Besides a persistence below 1, the bounds are $$delta$$ in [0.05, 4], D in [0, 1], a Shape in [2.05, 100]
        for the Student-t distributions, [1.01, 50] for the GED and [0.2, 20] for the Johnson SU, and a Skew in (-1, 1)
        for Hansen's, [0.1, 10] for Fernández and Steel's and [-10, 10] for the Johnson SU. The expectations over the
        innovation distribution, the Hessian and the scores are evaluated numerically, and the information criteria are
        per observation as in rugarch.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["LOW", "SBUX", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_garch_parameters(rounding=6)
        ```

        Which returns:

        |       |      LOW |     SBUX |     TSLA |   Benchmark |
        |:------|---------:|---------:|---------:|------------:|
        | Omega | 2.1e-05  | 0.000102 | 1.6e-05  |    5e-06    |
        | Alpha | 0.035851 | 0.057577 | 0.048624 |    0.153925 |
        | Beta  | 0.87526  | 0.716127 | 0.940179 |    0.811124 |
        """
        garch_model.validate_garch_family(method, distribution, mean)

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._historical_data[period]["Return"]
        names = garch_model.get_garch_family_parameter_names(method, distribution, mean)
        measure = self._get_realized_measure(method, period)

        columns = {}
        for ticker in returns.columns:
            # Each ticker is fitted on its own non-missing returns, see get_garch.
            ticker_series = returns[ticker].dropna()
            ticker_returns = ticker_series.to_numpy()
            ticker_measure = (
                measure[ticker].reindex(ticker_series.index).to_numpy(dtype=float)
                if measure is not None
                else None
            )
            weights = garch_model.get_garch_family_weights(
                ticker_returns,
                method,
                distribution,
                mean,
                optimization_t,
                realized_measure=ticker_measure,
            )
            values = dict(zip(names, weights, strict=True))
            if method == "igarch":
                # IGARCH's Beta is not estimated but follows from Alpha + Beta = 1.
                values = {
                    "Omega": values.pop("Omega"),
                    "Alpha": values.pop("Alpha"),
                    "Beta": 1 - weights[1],
                    **values,
                }
            if diagnostics:
                fitted = (
                    ticker_returns[:optimization_t]
                    if optimization_t is not None
                    else ticker_returns
                )
                values.update(
                    garch_model.get_garch_family_diagnostics(
                        fitted,
                        weights,
                        method,
                        distribution,
                        mean,
                        realized_measure=(
                            ticker_measure[: len(fitted)]
                            if ticker_measure is not None
                            else None
                        ),
                    )
                    if np.all(np.isfinite(weights))
                    else {}
                )
            columns[ticker] = pd.Series(values, dtype=float)

        parameters = pd.DataFrame(columns)

        return apply_rounding(
            parameters, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_news_impact_curve(
        self,
        period: str | None = None,
        method: Literal[
            "garch",
            "gjr",
            "egarch",
            "igarch",
            "aparch",
            "tgarch",
            "ngarch",
            "avgarch",
            "nagarch",
            "component",
            "figarch",
            "realized",
        ] = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the news impact curve of Engle and Ng (1993) of a GARCH-family model fitted to the returns of
        each asset: how a shock of each size moves the next period's volatility, the conditional variance of the next
        period as a function of this period's shock, with this period's variance at the unconditional (long-run)
        variance of the model.

        The news impact curve of Engle and Ng (1993) shows how a GARCH-family model lets news move volatility: the
        conditional variance of the next period as a function of this period's shock, with this period's variance at the
        unconditional (long-run) variance of the model.

        The formula for the news impact curve puts the residual $$e_t = z * sigma$$ and the variance
        $$sigma_t^2 = sigma^2$$ into the variance recursion of the model:

        - News Impact(z) = sigma(t+1)^2

        Where z is the shock in unconditional standard deviations and $$sigma^2$$ the unconditional variance of the model.
        The long-run component of component GARCH is also set to $$sigma^2$$. IGARCH and FIGARCH (with $$D > 0$$) have no
        unconditional variance, so their curve is NaN; the curve of EGARCH is taken at $$exp(omega / (1 - beta))$$, the
        exponential of its long-run log variance.

        The formula for the realized GARCH, whose shock moves the next log variance through its measurement
        equation (Hansen, Huang and Shek, 2012), is as follows:

        - News Impact(z) = exp(ln(sigma^2) + gamma * (tau_1 * z + tau_2 * (z^2 - 1)))
        - sigma^2 = exp((omega + gamma * xi) / (1 - beta - gamma * phi))

        A curve that is steeper on the left than on the right means bad news raises the next variance by more than good
        news of the same size, the leverage effect, and the GJR-GARCH curve has that shape whenever its leverage term is
        positive. For GARCH it is a parabola that is symmetric around zero, so a fall raises the next variance by as
        much as a rise of the same size. The curve holds the current variance at its unconditional level, so it shows
        how the model responds to a shock of each size rather than a forecast of volatility.

        For more information, see the following papers:

        - Engle, R.F. and Ng, V.K. (1993). "Measuring and Testing the Impact of News on Volatility." The Journal
        of Finance, 48(5), 1749-1778.
        - Hansen, P.R., Huang, Z. and Shek, H.H. (2012). "Realized GARCH: A Joint Model for Returns and Realized
        Measures of Volatility." Journal of Applied Econometrics, 27(6), 877-906.

        Also known as: NIC.

        Shares similar logic:
        - rugarch (R), newsimpact: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L2287

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            method (str, optional): The model. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch" (threshold GARCH),
                "ngarch" (nonlinear GARCH), "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH),
                "component" (component GARCH), "figarch" (FIGARCH(1, d, 1)), "realized" (realized GARCH(1, 1) on the
                daily Parkinson variance). Defaults to "garch".
            distribution (str, optional): The distribution of the standardized innovations z_t. Options are: "normal"
                (normal), "t" (Student-t, with a Shape v > 2), "skewt" (Hansen's skewed Student-t, with a Shape and a
                Skew λ in (-1, 1)), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t, the same
                distribution with a Skew ξ = √((1 + λ) / (1 - λ)), as in R's rugarch), "ged" (generalized error
                distribution, with a Shape v, 2 for the normal), "johnson_su" (Johnson's SU, with a Shape and a Skew).
                Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (zero mean, the returns themselves are the
                shocks), "constant" (constant mean Mu), "arma" (ARMA(1, 1)), "in_mean" (GARCH-in-mean, Mu + Lambda *
                sigma_t), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The conditional variance of the next period per asset, indexed by the shock z.

        Notes:
        - Every asset is fitted on its own available returns, see `get_garch_parameters`.
        - The variance is that of a single period of the chosen `period`, not annualized; its square root is the
        volatility.
        - A fit with a persistence of at least $$1 - 10^-6$$ is treated as integrated, as IGARCH, so its curve is NaN:
          its unconditional variance $$omega / (1 - P)$$ is unbounded as the persistence P approaches 1.
        - The shocks z run from -5 to 5 in steps of 0.5.
        - Related measures: `get_garch`, `get_garch_parameters`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_news_impact_curve(method="gjr", rounding=6).iloc[::4]
        ```

        Which returns:

        |   Shock |     AAPL |     MSFT |   Benchmark |
        |--------:|---------:|---------:|------------:|
        |      -5 | 0.002689 | 0.001411 |    0.001215 |
        |      -3 | 0.001218 | 0.000689 |    0.000523 |
        |      -1 | 0.000483 | 0.000328 |    0.000176 |
        |       1 | 0.000398 | 0.000288 |    0.000139 |
        |       3 | 0.000452 | 0.000327 |    0.00019  |
        |       5 | 0.000559 | 0.000404 |    0.000292 |
        """
        garch_model.validate_garch_family(method, distribution, mean)

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._historical_data[period]["Return"]
        measure = self._get_realized_measure(method, period)

        news_impact = pd.DataFrame(
            {
                # Each ticker is fitted on its own non-missing returns, see get_garch.
                ticker: garch_model.get_news_impact_curve(
                    garch_model.get_garch_family_weights(
                        returns[ticker].dropna().to_numpy(),
                        method,
                        distribution,
                        mean,
                        realized_measure=(
                            measure[ticker]
                            .reindex(returns[ticker].dropna().index)
                            .to_numpy(dtype=float)
                            if measure is not None
                            else None
                        ),
                    ),
                    method,
                    distribution,
                    mean,
                )
                for ticker in returns.columns
            }
        )

        return apply_rounding(
            news_impact, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_garch_simulation(
        self,
        period: str | None = None,
        forecast_steps: int = 10,
        simulations: int = 10000,
        seed: int | None = 0,
        output: str = "returns",
        method: Literal[
            "garch",
            "gjr",
            "egarch",
            "igarch",
            "aparch",
            "tgarch",
            "ngarch",
            "avgarch",
            "nagarch",
            "component",
            "figarch",
            "realized",
        ] = "garch",
        distribution: str = "normal",
        mean: str = "zero",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        bootstrap_fits: int | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a GARCH simulation of each asset: the spread of the returns (or the conditional volatility)
        a GARCH-family model fitted to its returns expects for the periods after the last return.

        A GARCH simulation draws many paths of the returns (or the conditional volatility) that a GARCH-family model
        fitted to the returns of an asset expects for the periods after the last return. Unlike the GARCH variance
        forecast, which gives the expected variance, the simulation shows the whole spread of outcomes the model implies,
        including the fat tails and skewness of the innovation distribution and the way a large shock raises the
        volatility of the periods after it. The percentiles of the cumulative return give a GARCH-based Value at Risk
        over the horizon.

        The formula for the GARCH simulation is as follows, for every forecast step h:

        - e_{n+h} = sigma_{n+h} * z_{n+h}
        - r_{n+h} = Mean_{n+h} + e_{n+h}

        Where n is the last return, $$sigma_{n+1}^2$$ the one-step-ahead variance of the fitted model, $$sigma_{n+h+1}^2$$
        follows from the variance recursion of the model, z is drawn from the fitted innovation
        distribution and $$Mean_{n+h}$$ is 0, $$mu$$, $$mu + AR_1 * r_{n+h-1} + MA_1 * e_{n+h-1}$$ or
        $$mu + lambda * sigma_{n+h}$$ by the mean model, with $$AR_1$$ and $$MA_1$$ the AR(1) and MA(1) parameters (the
        last return and residual start the ARMA mean; the ARFIMA
        mean continues its fractional difference over every return). FIGARCH continues its sum over the squared
        residuals of the returns, and the realized GARCH draws its realized measure from the measurement equation
        with a normal error u ~ $$N(0, sigma_u^2)$$. The cumulative return compounds the simulated returns,
        $$prod(k=1..h, 1 + r_{n+k}) - 1$$, treating them as simple returns.

        With bootstrap fits, the bootstrap forecast density of Pascual, Romo and Ruiz (2006) replaces the fitted
        innovation distribution with the model's own standardized residuals and adds the uncertainty of the
        estimated parameters:

        - z*_t drawn with replacement from the standardized residuals $$z_t$$ of the fit (and, for the realized
          GARCH, the measurement error of the same day)
        - a series r*_1, ..., r*_n as long as the returns simulated from the fitted parameters with those draws,
          starting after the last return, and the model fitted to it again, once for every bootstrap fit
        - every refitted model filters the actual returns to its own $$sigma_{n+1}^2$$ and simulates an equal share of
          the paths from there with the resampled z*
        - no bootstrap fits (0) keeps the fitted parameters and only resamples the residuals (the partial bootstrap)

        The spread of the first period's volatility then shows the parameter uncertainty, which a simulation
        from the fitted parameters does not have.

        For more information, see the following paper:

        - Pascual, L., Romo, J. and Ruiz, E. (2006). "Bootstrap Prediction for Returns and Volatilities in GARCH
        Models." Computational Statistics & Data Analysis, 50(9), 2293-2312.

        Also known as: GARCH Monte Carlo, GARCH bootstrap.

        Shares similar logic:
        - rugarch (R), ugarchsim: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1090
        - rugarch (R), ugarchpath: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1105
        - rugarch (R), ugarchboot (bootstrap forecast density): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1210

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            forecast_steps (int, optional): The number of periods to simulate. Defaults to 10.
            simulations (int, optional): The number of simulated paths per asset. Defaults to 10,000.
            seed (int | None, optional): The seed of the random draws, None for a different simulation every
                time. Defaults to 0.
            output (str, optional): What to simulate. Options are: "returns" (the return of each period),
                "cumulative_returns" (the compounded return from the last return to each period), "volatility" (the
                conditional volatility sigma of each period). Defaults to "returns".
            method (str, optional): The model. Options are: "garch" (GARCH(1, 1)), "gjr" (GJR-GARCH(1, 1, 1)),
                "egarch" (EGARCH(1, 1)), "igarch" (IGARCH(1, 1)), "aparch" (APARCH(1, 1)), "tgarch" (threshold GARCH),
                "ngarch" (nonlinear GARCH), "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH),
                "component" (component GARCH), "figarch" (FIGARCH(1, d, 1)), "realized" (realized GARCH(1, 1) on the
                daily Parkinson variance). Defaults to "garch".
            distribution (str, optional): The distribution of the standardized innovations z_t. Options are: "normal"
                (normal), "t" (Student-t, with a Shape v > 2), "skewt" (Hansen's skewed Student-t, with a Shape and a
                Skew λ in (-1, 1)), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t, the same
                distribution with a Skew ξ = √((1 + λ) / (1 - λ)), as in R's rugarch), "ged" (generalized error
                distribution, with a Shape v, 2 for the normal), "johnson_su" (Johnson's SU, with a Shape and a Skew).
                Defaults to "normal".
            mean (str, optional): The mean model. Options are: "zero" (zero mean, the returns themselves are the
                shocks), "constant" (constant mean Mu), "arma" (ARMA(1, 1)), "in_mean" (GARCH-in-mean, Mu + Lambda *
                sigma_t), "arfima" (ARFIMA(1, d, 1)). Defaults to "zero".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            bootstrap_fits (int | None, optional): The number of bootstrap series the model is fitted to again
                for the bootstrap forecast density of Pascual, Romo and Ruiz, 0 for the partial bootstrap that only
                resamples the residuals. Defaults to None, which draws from the fitted innovation distribution.

        Returns:
            pd.DataFrame: The Mean, 5%, 25%, 50%, 75% and 95% of the simulated values per asset, indexed by the
            periods after the last return. Variances and returns are per period of the returns, not annualized.

        Notes:
        - Every asset is fitted on its own available returns, see `get_garch_parameters`.
        - The paths of every asset are drawn independently of the other assets.
        - Every bootstrap refit is a local search from the fitted parameters (with the multi-start search when it
          starts or ends on a bound), about 0.5 seconds for GARCH(1, 1) on ten years of daily returns, several
          seconds for FIGARCH, the realized GARCH and the ARFIMA mean.
        - The paths are summarized per period: the mean and the 5th, 25th, 50th, 75th and 95th percentiles.
        - Related measures: `get_garch_forecast`, `get_garch`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_garch_simulation(
            output="cumulative_returns", distribution="t", show_columns="AAPL"
        )
        ```

        Which returns:

        |            |    Mean |      5% |     25% |     50% |    75% |    95% |
        |:-----------|--------:|--------:|--------:|--------:|-------:|-------:|
        | 2026-01-01 |  0      | -0.0155 | -0.0054 | -0.0002 | 0.0053 | 0.0151 |
        | 2026-01-02 | -0.0001 | -0.0227 | -0.0084 | -0.0001 | 0.0079 | 0.0225 |
        | 2026-01-05 | -0.0002 | -0.0286 | -0.0106 | -0.0003 | 0.0102 | 0.0279 |
        | 2026-01-06 | -0.0003 | -0.033  | -0.0126 | -0.0004 | 0.012  | 0.0326 |
        | 2026-01-07 | -0.0003 | -0.038  | -0.0144 | -0.0002 | 0.0138 | 0.0372 |
        | 2026-01-08 | -0.0002 | -0.0419 | -0.0159 | -0.0005 | 0.0152 | 0.0418 |
        | 2026-01-09 | -0.0002 | -0.045  | -0.0176 | -0.0009 | 0.0167 | 0.0456 |
        | 2026-01-12 | -0.0001 | -0.0487 | -0.0188 | -0.0004 | 0.0181 | 0.0497 |
        | 2026-01-13 | -0.0001 | -0.0532 | -0.0201 | -0.0006 | 0.0193 | 0.0528 |
        | 2026-01-14 | -0.0003 | -0.0561 | -0.0214 | -0.0007 | 0.0208 | 0.0561 |
        """
        garch_model.validate_garch_family(method, distribution, mean)

        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._historical_data[period]["Return"].dropna(how="all")
        measure = self._get_realized_measure(method, period)

        if returns.empty:
            # No last return to simulate from: no steps, the columns of every ticker.
            quantiles = garch_model.SIMULATION_QUANTILES
            statistics = ["Mean", *(f"{quantile:.0%}" for quantile in quantiles)]
            return pd.DataFrame(
                index=returns.index,
                columns=pd.MultiIndex.from_product([returns.columns, statistics]),
                dtype=float,
            )

        simulation = pd.concat(
            calculate_each(
                returns.columns,
                # Each ticker is fitted on its own non-missing returns, see get_garch.
                lambda ticker: garch_model.get_garch_simulation(
                    returns[ticker].dropna().to_numpy(),
                    method=method,
                    distribution=distribution,
                    mean=mean,
                    forecast_steps=forecast_steps,
                    simulations=simulations,
                    seed=seed,
                    output=output,
                    bootstrap_fits=bootstrap_fits,
                    realized_measure=(
                        measure[ticker]
                        .reindex(returns[ticker].dropna().index)
                        .to_numpy(dtype=float)
                        if measure is not None
                        else None
                    ),
                ),
                "GARCH simulation",
            ),
            axis=1,
        )
        simulation.index = _forecast_index(returns.index, period, forecast_steps)

        return apply_rounding(
            simulation, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_volatility(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "close_to_close",
            "parkinson",
            "garman_klass",
            "rogers_satchell",
            "yang_zhang",
            "garman_klass_yang_zhang",
            "compounded",
        ] = "close_to_close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Volatility: how much the returns of an investment portfolio or asset fluctuate in each
        period, from the daily prices.

        Volatility measures the amount of dispersion or variability in returns: it is the square root of the
        variance. The close-to-close volatility uses only the daily closes. The range-based estimators (Parkinson,
        Garman-Klass, Rogers-Satchell, Yang-Zhang and Garman-Klass Yang-Zhang) use more of the day's price action
        and are therefore more statistically efficient (they need fewer observations to reach the same precision),
        at the cost of additional assumptions about how prices move. The compounded volatility scales the daily
        returns as they compound rather than with the square root of time.

        The Close-to-Close Volatility is the standard deviation of the daily returns, scaled to the period.

        The formula for the Close-to-Close Volatility is as follows:

        - Volatility = std(Daily Return) * sqrt(Trading Days per Period)

        Where std is the sample standard deviation (with $$n - 1$$ in the denominator) of the daily returns within the
        period, scaled to the period by the trading days per period.

        A higher Volatility means the returns spread more widely around their average, so the outcome of holding the
        asset is less certain. Compare it with the benchmark and with the asset's own history over periods of the
        same length. It treats a rise like a fall. Volatility clusters, so calm periods tend to persist but can end
        abruptly, and a low value is no promise about the next period.

        The Parkinson Volatility of Parkinson (1980) uses the daily trading range (High against Low) rather than the
        close-to-close return, assuming prices follow a continuous geometric Brownian motion with no drift and no
        overnight jumps.

        The formula for the Parkinson Volatility is as follows:

        - Parkinson Variance = mean(ln(H / L)^2) / (4 * ln(2))
        - Parkinson Volatility = sqrt(Parkinson Variance * Trading Days per Period)

        Where H and L are the daily High and Low and mean the average over the days in the period.

        A higher Parkinson Volatility means wider daily ranges. Compare it with the Close-to-Close Volatility: it
        does not see the moves between one close and the next open, so it reads low for an asset that often gaps
        overnight.

        The Garman-Klass Volatility of Garman and Klass (1980) extends the Parkinson volatility with the Open and Close,
        which accounts for the move from the open to the close and makes it more efficient still, under the same
        assumptions of no drift and no overnight jumps.

        The formula for the Garman-Klass Volatility is as follows:

        - Garman Klass Variance = mean(0.5 * ln(H / L)^2 - (2 * ln(2) - 1) * ln(C / O)^2)
        - Garman-Klass Volatility = sqrt(Garman Klass Variance * Trading Days per Period)

        Where H, L, O and C are the daily High, Low, Open and Close and mean the average over the days in the period.

        A higher Garman-Klass Volatility means larger price moves during the day. Like the Parkinson Volatility it
        leaves out overnight gaps, so compare it with the Close-to-Close Volatility to see how much they matter.

        The Rogers-Satchell Volatility of Rogers and Satchell (1991) is drift-independent: it remains unbiased when the
        asset has a non-zero expected return over the period, at the cost of still assuming no overnight jumps.

        The formula for the Rogers-Satchell Volatility is as follows:

        - Rogers Satchell Variance = mean(ln(H / C) * ln(H / O) + ln(L / C) * ln(L / O))
        - Rogers-Satchell Volatility = sqrt(Rogers Satchell Variance * Trading Days per Period)

        Where H, L, O and C are the daily High, Low, Open and Close and mean the average over the days in the period.

        A higher Rogers-Satchell Volatility means larger price moves during the day, with a steady trend not counted
        as risk. It leaves out overnight gaps, so compare it with the Yang-Zhang Volatility, which includes them.

        The Yang-Zhang Volatility of Yang and Zhang (2000) is a weighted combination of the overnight (close-to-open)
        variance, the open-to-close variance and the Rogers-Satchell variance. It is both drift-independent and accounts
        for overnight jumps, which makes it the most statistically efficient of these range-based estimators.

        The formula for the Yang-Zhang Volatility is as follows:

        - Yang Zhang Variance = var(ln(O / C(t-1))) + k * var(ln(C / O)) + (1 - k) * Rogers Satchell Variance
        - k = 0.34 / (1.34 + (n + 1) / (n - 1))
        - Yang-Zhang Volatility = sqrt(Yang Zhang Variance * Trading Days per Period)

        Where O and C are the daily Open and Close, $$C(t-1)$$ the previous Close and var the sample variance (with
        $$n - 1$$ in the denominator) over the n days in the period.

        A higher Yang-Zhang Volatility means larger price moves, overnight and during the day together. It is read
        like the Close-to-Close Volatility and can be compared with it.

        The Garman-Klass Yang-Zhang Volatility is the Garman-Klass volatility with the squared overnight (close-to-open)
        return of Yang and Zhang (2000) added, so it accounts for overnight jumps while keeping the Garman-Klass term for
        the session (still assuming no drift).

        The formula for the Garman-Klass Yang-Zhang Volatility is as follows:

        - Garman Klass Yang Zhang Variance = mean(ln(O / C(t-1))^2 + 0.5 * ln(H / L)^2 - (2 * ln(2) - 1) * ln(C / O)^2)
        - Garman-Klass Yang-Zhang Volatility = sqrt(Garman Klass Yang Zhang Variance * Trading Days per Period)

        Where H, L, O and C are the daily High, Low, Open and Close, $$C(t-1)$$ the previous Close and mean the average
        over the days in the period.

        A higher Garman-Klass Yang-Zhang Volatility means larger price moves, overnight gaps included. A strong
        trend can raise it, as it assumes that prices have no drift.

        The Compounded Volatility keeps the close-to-close returns but scales them differently: rather than with the
        square root of time, it gives the standard deviation of the period's return when the daily returns compound, the
        exact value for independent daily returns with the measured mean and variance.

        The formula for the Compounded Volatility is as follows:

        - Compounded Volatility = sqrt((var(r) + (1 + g)^2)^P - (1 + g)^(2 * P))
        - g = prod(i=1..n, 1 + r_i)^(1 / n) - 1

        Where r are the daily returns, var their sample variance (with $$n - 1$$ in the denominator), g their geometric
        mean and P the trading days per period.

        A higher Compounded Volatility than the Close-to-Close Volatility means the daily returns are large enough that
        compounding changes the spread, as it does for a cryptocurrency's yearly figure; for small daily returns the two
        barely differ. Compare them for the same period: a gap shows that scaling with the square root of time is off
        for these returns, and the compounded figure is exact only for independent daily returns with the measured mean
        and variance.

        Also known as:
        - Close-to-Close Volatility: historical volatility, standard deviation of returns
        - Parkinson Volatility: high-low volatility, Parkinson's range-based volatility
        - Garman-Klass Volatility: Garman-Klass estimator
        - Rogers-Satchell Volatility: drift-independent volatility
        - Yang-Zhang Volatility: Yang-Zhang estimator
        - Garman-Klass Yang-Zhang Volatility: GK-YZ volatility

        For more information about the range-based estimators, see the following papers:

        - Parkinson, M. (1980). "The Extreme Value Method for Estimating the variance of the
        Rate of Return." Journal of Business, 53(1), 61-65.
        - Garman, M.B., & Klass, M.J. (1980). "On the Estimation of Security Price
        Volatilities from Historical Data." Journal of Business, 53(1), 67-78.
        - Rogers, L.C.G., & Satchell, S.E. (1991). "Estimating variance from High, Low and
        Closing Prices." Annals of Applied Probability, 1(4), 504-512.
        - Yang, D., & Zhang, Q. (2000). "Drift-Independent volatility Estimation Based on
        High, Low, Open, and Close Prices." Journal of Business, 73(3), 477-492.

        Shares similar logic:
        - TTR (R), volatility (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang, Garman-Klass Yang-Zhang): https://github.com/joshuaulrich/TTR/blob/v0.24.4/R/volatility.R#L139
        - backtesting.py, compute_stats (compounded, volatility (Ann.) [%]): https://github.com/kernc/backtesting.py/blob/0.6.4/backtesting/_stats.py#L140

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            Volatility is calculated over a rolling window of this many periods (e.g. period='monthly'
            and rolling=6 gives the rolling 6-month volatility) instead of one value per `period`: the
            standard deviation of the period's returns, not annualized (multiply by √12 for monthly
            returns). Only available for method="close_to_close". At least 2. Defaults to None.
            method (str, optional): The volatility estimator, as described above. Options are: "close_to_close"
                (Close-to-Close Volatility), "parkinson" (Parkinson Volatility), "garman_klass" (Garman-Klass
                Volatility), "rogers_satchell" (Rogers-Satchell Volatility), "yang_zhang" (Yang-Zhang Volatility),
                "garman_klass_yang_zhang" (Garman-Klass Yang-Zhang Volatility), "compounded" (Compounded
                Volatility). Defaults to "close_to_close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the volatility values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Volatility values with time as the index.

        Notes:
        - The method retrieves the daily historical price data and calculates the volatility for
        the specified `period` for each asset in the Toolkit instance. The close-to-close estimator
        only needs the daily returns, Parkinson needs the High and Low, and the remaining
        estimators need the Open, High, Low and Close.
        - A range-based estimator leaves out each day on which a price it uses is 0 or below (a bad bar, as some
        feeds report for illiquid days), since its logarithm is undefined; the period is measured over the
        remaining days. The Yang-Zhang overnight return also needs the previous Close.
        - backtesting.py (Zach Lûster) applies the compounded volatility to the daily returns of a whole backtest
        with 252 (or 365) days, and TTR scales the range-based estimators by a fixed number of days per year.
        - The close-to-close volatility is the default. The trading days per period are 252 / 52 (weekly), 252 / 12
        (monthly), 252 / 4 (quarterly) or 252 (yearly). A ticker with returns on weekends, such as a cryptocurrency,
        has a return on every calendar day and uses 365 days a year instead (365 / 52 weekly), so its volatility is not
        understated against the stocks.
        - With rolling, the result is the sample standard deviation of the last rolling returns of the chosen period
        itself, without scaling.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "BTCUSD", "^GSPC", "GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_volatility(period="yearly")
        ```

        Which returns:

        | Date   |   EURUSD |   BTCUSD |   ^GSPC |   GCUSD |   Benchmark |
        |:-------|---------:|---------:|--------:|--------:|------------:|
        | 2021   |   0.0564 |   0.8133 |  0.1303 |  0.1456 |      0.1293 |
        | 2022   |   0.0996 |   0.639  |  0.2417 |  0.1563 |      0.2424 |
        | 2023   |   0.0744 |   0.4408 |  0.1309 |  0.136  |      0.1308 |
        | 2024   |   0.0588 |   0.5345 |  0.1265 |  0.1521 |      0.1257 |
        | 2025   |   0.074  |   0.4194 |  0.1875 |  0.2011 |      0.1949 |
        """
        check_option(
            "method",
            method,
            (
                "close_to_close",
                "parkinson",
                "garman_klass",
                "rogers_satchell",
                "yang_zhang",
                "garman_klass_yang_zhang",
                "compounded",
            ),
        )

        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        if rolling and method != "close_to_close":
            raise InvalidArgumentError(
                "The rolling parameter is only available for method='close_to_close'."
            )

        if method == "close_to_close":
            if rolling:
                period_returns = self._historical_data[period]["Return"]
                volatility = risk_model.get_volatility(
                    period_returns, period, window=rolling
                )
            else:
                returns = self._historical_data["daily"]["Return"]
                volatility = risk_model.get_volatility(returns, period)
        elif method == "compounded":
            volatility = risk_model.get_compounded_volatility(
                self._historical_data["daily"]["Return"], period
            )
        elif method == "parkinson":
            volatility = realized_volatility_model.get_parkinson_volatility(
                self._get_prices("High"),
                self._get_prices("Low"),
                period,
            )
        else:
            estimators = {
                "garman_klass": realized_volatility_model.get_garman_klass_volatility,
                "rogers_satchell": realized_volatility_model.get_rogers_satchell_volatility,
                "yang_zhang": realized_volatility_model.get_yang_zhang_volatility,
                "garman_klass_yang_zhang": realized_volatility_model.get_garman_klass_yang_zhang_volatility,
            }

            volatility = estimators[method](
                self._get_prices("Open"),
                self._get_prices("High"),
                self._get_prices("Low"),
                self._get_prices("Close"),
                period,
            )

        volatility = volatility.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=volatility,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_har_rv_forecast(
        self,
        estimator: str = "squared_return",
        weekly_window: int = 5,
        monthly_window: int = 22,
        horizon: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Corsi (2009) Heterogeneous Autoregressive Realized Volatility (HAR-RV) forecast: the daily
        Realized Variance each asset is expected to have next, from its daily, weekly and monthly averages.

        The Heterogeneous Autoregressive Realized Volatility (HAR-RV) model of Corsi (2009) forecasts the daily Realized
        Variance of an asset from its daily, weekly and monthly averages. Volatility clustering happens across multiple,
        overlapping time horizons at once, and HAR-RV captures this cheaply, without the numerical optimization a
        GARCH-family fit requires, by regressing future daily Realized Variance on trailing daily, weekly and monthly
        average Realized Variance components.

        The daily Realized Variance itself can be constructed in several ways. The simplest is the squared daily
        return, while the OHLC range-based estimators of the volatility use the daily term behind each of those
        estimators instead (before it is aggregated over a period), which is more statistically efficient since it uses
        the daily trading range rather than only the close-to-close move.

        The formula for the HAR-RV forecast is as follows:

        - RV_t = Return_t^2
        - RV_W = sum(k=0..4, RV(t-k)) / 5
        - RV_M = sum(k=0..21, RV(t-k)) / 22
        - RV Forecast = b_0 + b_d * RV_t + b_w * RV_W + b_m * RV_M

        Where $$RV_t$$ is the Realized Variance of day t, $$RV_W$$ and $$RV_M$$ are the weekly and monthly averages and
        $$b_0$$, $$b_d$$, $$b_w$$ and $$b_m$$ are estimated by ordinary least squares. The range-based estimators replace
        $$RV_t$$ with the daily Parkinson, Garman-Klass or Rogers-Satchell variance term.

        A higher HAR-RV forecast means the model expects more Realized Variance on the next day, in squared daily
        returns and not annualized, so take its square root for the daily volatility. The forecast is a fitted mix of
        today's variance and its weekly and monthly averages, so a forecast above today's value usually means those
        averages are above today's variance. The coefficients are estimated on the same sample the values are fitted to,
        so the values show how well the regression tracks past days; the last horizon days are forecasts of days not yet
        observed, made with those same coefficients.

        For more information about the method, see the following paper:

        - Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized
        Volatility." Journal of Financial Econometrics, 7(2), 174-196.

        Also known as: HAR-RV model, Corsi's HAR model, Heterogeneous Autoregressive model.

        Args:
            estimator (str, optional): How to construct the daily Realized Variance input. Options are:
                "squared_return" (the squared daily return), "parkinson" (Parkinson), "garman_klass" (Garman-Klass),
                "rogers_satchell" (Rogers-Satchell). Defaults to "squared_return".
            weekly_window (int, optional): The trailing window (in trading days) for the weekly RV
            component. Defaults to 5.
            monthly_window (int, optional): The trailing window (in trading days) for the monthly RV
            component. Defaults to 22.
            horizon (int, optional): The number of days ahead to forecast. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the HAR-RV forecast values over
            time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The HAR-RV forecast of Realized Variance with time as the index.

        Notes:
        - The method retrieves daily historical price data and calculates the HAR-RV forecast for each
        asset in the Toolkit instance.
        - The formula shows the squared return, a weekly window of 5 days, a monthly window of 22 days and a horizon of
        1 day.
        - The coefficients are estimated once over each asset's full history, and the RV Forecast, the forecast of
        RV(t+1), is shown at date t.
        - Related measures: `get_volatility`, `get_garch`.

        In the example below, the last row is the forecast for the first trading day after the end date,
        which has not been observed yet.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "QQQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.risk.get_har_rv_forecast(estimator="squared_return").tail(5)
        ```

        Which returns:

        | Date       |    SPY |    QQQ |
        |:-----------|-------:|-------:|
        | 2025-12-24 | 0.0001 | 0.0001 |
        | 2025-12-26 | 0.0001 | 0.0001 |
        | 2025-12-29 | 0.0001 | 0.0001 |
        | 2025-12-30 | 0.0001 | 0.0001 |
        | 2025-12-31 | 0.0001 | 0.0001 |
        """
        check_option(
            "estimator",
            estimator,
            (
                "squared_return",
                "parkinson",
                "garman_klass",
                "rogers_satchell",
            ),
        )

        if estimator == "squared_return":
            # The forecast drops missing values per ticker, so only rows without any return go.
            realized_variance = (
                self._historical_data["daily"]["Return"].dropna(how="all") ** 2
            )
        else:
            # A bad bar (a price of 0 or below) has no logarithm and is left out, as in
            # get_volatility, instead of putting an infinite variance into the regression.
            open_prices, high_prices, low_prices, close_prices = (
                prices.where(prices > 0)
                for prices in (
                    self._get_prices(column)
                    for column in ("Open", "High", "Low", "Close")
                )
            )

            if estimator == "parkinson":
                realized_variance = np.log(high_prices / low_prices) ** 2 / (
                    4 * np.log(2)
                )
            elif estimator == "garman_klass":
                realized_variance = (
                    0.5 * np.log(high_prices / low_prices) ** 2
                    - (2 * np.log(2) - 1) * np.log(close_prices / open_prices) ** 2
                )
            else:
                realized_variance = np.log(high_prices / close_prices) * np.log(
                    high_prices / open_prices
                ) + np.log(low_prices / close_prices) * np.log(low_prices / open_prices)

        forecast = realized_volatility_model.get_har_rv_forecast(
            realized_variance, weekly_window, monthly_window, horizon
        )

        forecast = forecast.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=forecast,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    def _get_realized_measures_per_ticker(self) -> pd.DataFrame:
        """
        The realized measures of every ticker and the Benchmark per day, from the intraday bars
        of the Toolkit's `intraday_period` (see `realized_volatility_model.get_realized_measures`),
        with a column per measure and ticker. Each ticker is measured on the bars it traded.
        """
        if self._historical_data["intraday"].empty:
            raise InvalidArgumentError(
                "The realized measures are calculated from intraday returns. Initialise the "
                "Toolkit with an intraday_period, such as intraday_period='5min'."
            )

        open_prices = self._get_prices("Open", "intraday")
        close_prices = self._get_prices("Close", "intraday")

        measures = pd.concat(
            {
                ticker: realized_volatility_model.get_realized_measures(
                    realized_volatility_model.get_intraday_returns(
                        open_prices[ticker], close_prices[ticker]
                    )
                )
                for ticker in close_prices.columns
                if ticker != "Portfolio"
            },
            axis=1,
        ).swaplevel(0, 1, axis=1)

        return measures.loc[self._start_date : self._end_date]

    @handle_errors
    @transform_result
    def get_realized_variance(
        self,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Realized Variance of every day from its intraday returns: how much the price moved within the
        day, split into the upside and downside semivariance and into the continuous part and the jumps.

        The realized variance sums the squared intraday returns of a day and converges to its integrated variance
        plus its squared jumps as the bars get shorter (Andersen, Bollerslev, Diebold and Labys, 2003). It measures
        each day's volatility on its own, where the close-to-close volatility needs many days.

        - Realized Variance and Realized Volatility: the sum of the squared intraday returns and its square root.
        - Positive and Negative Semivariance: the part of the realized variance from the rises and from the falls
          (Barndorff-Nielsen, Kinnebrock and Shephard, 2010). In their study the downside semivariance told most
          about the volatility to come.
        - Bipower Variation: the integrated variance without the jumps, from the products of neighbouring absolute
          returns, as a single jump only enters next to an ordinary return (Barndorff-Nielsen and Shephard, 2004).
        - Jump Variation: the part of the realized variance the bipower variation leaves out. The jump test shows
          whether it is significant.

        The formula for the Realized Variance is as follows, with $$r_j$$ the M intraday log returns of a day:

        - Realized Variance = sum(j=1..M, r_j^2)
        - Positive Semivariance = sum(j=1..M, max(r_j, 0)^2)
        - Negative Semivariance = sum(j=1..M, min(r_j, 0)^2)
        - Bipower Variation = mu_1^(-2) * (M / (M - 1)) * sum(j=2..M, abs(r_j) * abs(r_{j-1}))
        - Jump Variation = max(Realized Variance - Bipower Variation, 0)

        Where the first return $$r_1 = ln(Close_1 / Open_1)$$ runs from the open to the close of the first bar and every
        later one from the close of the bar before, so the overnight return is left out. The semivariances sum the squares
        of the positive and the negative returns, $$mu_1 = sqrt(2 / pi)$$ is the mean absolute value of a standard normal
        and $$M / (M - 1)$$ the small-sample factor of Huang and Tauchen (2005), which matters for hourly bars with
        $$M = 7$$.

        A higher Realized Variance means the day's price moved more, measured per day and not annualized, and its square
        root is the Realized Volatility on the scale of the returns. Read it with the semivariances: a Negative
        Semivariance larger than the Positive one means the day's variance came mostly from falls. A large Jump
        Variation relative to the Realized Variance means the day's move came from jumps rather than from many small
        steps, and the jump test says whether that gap is significant.

        For more information, see the following papers:

        - Andersen, T.G., Bollerslev, T., Diebold, F.X. and Labys, P. (2003). "Modeling and Forecasting
          Realized Volatility." Econometrica, 71(2), 579-625.
        - Barndorff-Nielsen, O.E. and Shephard, N. (2004). "Power and Bipower Variation with Stochastic
          Volatility and Jumps." Journal of Financial Econometrics, 2(1), 1-37.
        - Barndorff-Nielsen, O.E., Kinnebrock, S. and Shephard, N. (2010). "Measuring Downside Risk:
          Realised Semivariance." In Volatility and Time Series Econometrics: Essays in Honor of Robert F.
          Engle, Oxford University Press, 117-136.
        - Huang, X. and Tauchen, G. (2005). "The Relative Contribution of Jumps to Total Price Variance."
          Journal of Financial Econometrics, 3(4), 456-499.

        Also known as: RV, realized volatility.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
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
            pd.DataFrame: The Realized Variance, Realized Volatility, Positive Semivariance, Negative Semivariance,
            Bipower Variation, Jump Variation and Observations (M) per day, with a column per measure and ticker, as
            daily (not annualized) decimals.

        Notes:
        - The intraday bars are those of the Toolkit's `intraday_period`, so a Toolkit without one raises. Shorter
          bars measure more precisely, until the bid-ask bounce of bars of a minute or less biases the realized
          variance upwards; five minutes is the usual compromise.
        - Each ticker is measured on the bars it traded. A day with a single return has no Bipower Variation and
          one with two returns no Tripower Quarticity.
        - The measures are per day; multiply the Realized Variance by 252 (and the Realized Volatility by
          $$sqrt(252)$$) for a yearly figure that leaves the overnight moves out. A daily variance is small (1e-4 is a
          daily volatility of 1%), so pass a higher rounding to read the variances.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-12-22",
            end_date="2025-12-31",
            intraday_period="5min",
        )

        toolkit.risk.get_realized_variance()["Realized Volatility"]
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-22 | 0.0068 | 0.0071 |      0.0029 |
        | 2025-12-23 | 0.0069 | 0.0039 |      0.0028 |
        | 2025-12-24 | 0.0079 | 0.0038 |      0.0014 |
        | 2025-12-26 | 0.0057 | 0.0041 |      0.0027 |
        | 2025-12-29 | 0.006  | 0.0059 |      0.0029 |
        | 2025-12-30 | 0.0044 | 0.0065 |      0.0026 |
        | 2025-12-31 | 0.0064 | 0.0055 |      0.0039 |
        """
        # The tripower quarticity (about 1e-8 a day) only scales the jump test.
        measures = self._get_realized_measures_per_ticker().drop(
            columns="Tripower Quarticity", level=0
        )

        return apply_rounding(
            measures, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_jump_test(
        self,
        alpha: float = 0.05,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the jump test of every day from its intraday returns: whether the price jumped within the day,
        from how far its realized variance exceeds its bipower variation.

        A jump test asks whether the price of an asset jumped within a day. Without jumps the realized variance and
        the bipower variation estimate the same integrated variance, and their relative gap is asymptotically normal
        (Barndorff-Nielsen and Shephard, 2006). The test uses the ratio statistic with the tripower quarticity,
        bounded below as in the formula, which Huang and Tauchen (2005) found to keep its size best on finite samples.
        A day with a significant statistic has its jump variation as its jump component (Andersen, Bollerslev and
        Diebold, 2007), such as the day of an earnings announcement or a macroeconomic release.

        The formula for the jump test is as follows, with M the number of intraday returns of the day:

        - Relative Jump = (Realized Variance - Bipower Variation) / Realized Variance
        - Tripower Quarticity = M * mu_q^(-3) * (M / (M - 2)) * sum(j=3..M, abs(r_j)^(4 / 3) * abs(r_{j-1})^(4 / 3) *
          abs(r_{j-2})^(4 / 3))
        - Z Statistic = Relative Jump / sqrt(((pi / 2)^2 + pi - 5) * (1 / M) * max(1, Tripower Quarticity / Bipower
          Variation^2))
        - P Value = 1 - Phi(Z Statistic)
        - Significant Jump Variation = max(Realized Variance - Bipower Variation, 0) if Z Statistic > Phi_inv(1 - alpha)
        - Significant Jump Variation = 0 if Z Statistic <= Phi_inv(1 - alpha)
        - mu_q = 2^(2 / 3) * Gamma(7 / 6) / Gamma(1 / 2)

        Where $$r_j$$ are the intraday log returns, the Realized Variance and Bipower Variation those of the day, alpha
        the significance level, $$Phi$$ the standard normal distribution and $$Phi_inv$$ its quantile, so the p-value is
        one-sided, and $$mu_q = E(abs(Z)^(4 / 3))$$ of a standard normal Z. The tripower quarticity estimates the
        integrated
        quarticity, which sets the variance of the statistic.

        A Z Statistic above the quantile of the significance level, or a P Value below that level, is read as a jump
        within that day. A day that does not reach it may still hold a small jump hidden by a volatile day, and over
        many days some are flagged by chance, at about the significance level for days without a jump.

        For more information, see the following papers:

        - Barndorff-Nielsen, O.E. and Shephard, N. (2006). "Econometrics of Testing for Jumps in Financial
          Economics Using Bipower Variation." Journal of Financial Econometrics, 4(1), 1-30.
        - Huang, X. and Tauchen, G. (2005). "The Relative Contribution of Jumps to Total Price Variance."
          Journal of Financial Econometrics, 3(4), 456-499.
        - Andersen, T.G., Bollerslev, T. and Diebold, F.X. (2007). "Roughing It Up: Including Jump
          Components in the Measurement, Modeling, and Forecasting of Return Volatility." The Review of
          Economics and Statistics, 89(4), 701-720.

        Also known as: BNS jump test, Barndorff-Nielsen Shephard jump test, Huang-Tauchen test, ratio jump statistic.

        Args:
            alpha (float, optional): The significance level of the one-sided test. Defaults to 0.05.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Relative Jump, z-Statistic, p-Value and Significant Jump Variation per day, with a
            column per measure and ticker.

        Notes:
        - The intraday bars are those of the Toolkit's `intraday_period`, so a Toolkit without one raises. The
          asymptotics need many returns a day: with hourly bars ($$M = 7$$) the test has little power.
        - A day without movement or with fewer than three returns has no statistic.
        - Testing many days flags about alpha of the days without a jump by chance; Andersen, Bollerslev and
          Diebold (2007) use $$alpha = 0.001$$ for that reason.
        - Z Statistic and P Value are the z-Statistic and p-Value of the result.
        - Related measures: `get_realized_variance`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-12-22",
            end_date="2025-12-31",
            intraday_period="5min",
        )

        toolkit.risk.get_jump_test()["p-Value"]
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-22 | 0.7609 | 0.0001 |      0.3991 |
        | 2025-12-23 | 0.8155 | 0.2146 |      0.1185 |
        | 2025-12-24 | 0.0321 | 0.7255 |      0.5802 |
        | 2025-12-26 | 0.588  | 0.1077 |      0.7052 |
        | 2025-12-29 | 0.8087 | 0.2618 |      0.6111 |
        | 2025-12-30 | 0.4424 | 0      |      0.0444 |
        | 2025-12-31 | 0.2173 | 0.7474 |      0.5194 |
        """
        validate_alpha(alpha)
        measures = self._get_realized_measures_per_ticker()

        jump_test = pd.concat(
            {
                ticker: realized_volatility_model.get_jump_test(
                    measures["Realized Variance"][ticker],
                    measures["Bipower Variation"][ticker],
                    measures["Tripower Quarticity"][ticker],
                    measures["Observations"][ticker],
                    alpha,
                )
                for ticker in measures["Realized Variance"].columns
            },
            axis=1,
        ).swaplevel(0, 1, axis=1)

        return apply_rounding(
            jump_test, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_excess_volatility(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Excess Volatility: how much the returns of an investment portfolio or asset above the risk
        free rate fluctuate in each period.

        Excess Volatility is the volatility of the Excess Return, the daily return minus the risk free rate, scaled to
        the given period in the same way as the volatility. It measures how much the returns above the risk free rate
        fluctuate, the risk that the Sharpe ratio sets the excess return against: Sharpe (1994) defines the ratio with
        the standard deviation of the differential return, not of the return itself.

        The formula for the Excess Volatility is as follows:

        - Excess Volatility = std(Daily Return - Daily Risk Free Rate) * sqrt(Trading Days per Period)

        Where std is the sample standard deviation (with $$n - 1$$ in the denominator) over the days within the period,
        the Daily Risk Free Rate is the annualized risk free rate converted to the rate earned with each return, and
        Trading Days per Period scales the daily figure to the period, so the yearly figure is the daily one times the
        square root of the number of trading days in the year. With a rolling window it is the standard deviation of the
        last excess returns of the chosen period instead, such as the last twelve monthly ones, with the risk free rate
        compounded over each of those periods.

        Read it like the volatility: a higher Excess Volatility means a more uncertain return above cash. For most
        assets it is almost identical to the volatility, as the risk free rate moves little from day to day compared
        with the returns; the two differ when rates change quickly, or for assets whose returns are close to the rate
        themselves, such as short-term bonds and money market funds, where the variation of the rate is a sizeable part
        of the variation of the return.

        The figure inherits the assumptions of the volatility: scaling with the square root of time assumes independent
        returns with a constant variance, which volatility clustering and serial correlation break. It counts gains and
        losses alike, which the downside deviation does not. The risk free rate used is a single series for all tickers
        (by default the 10-year Treasury yield, unless the Toolkit is initialised with another one), so for assets in
        another currency the excess return is over a rate their investors do not earn. The Sharpe ratio divides the mean
        excess return by this standard deviation, and the volatility of the same module leaves the risk free rate out.

        For more information, see the following paper:

        - Sharpe, W.F. (1994). "The Sharpe Ratio." Journal of Portfolio Management, 21(1), 49-58.

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            Excess Volatility is calculated over a rolling window of this many periods (e.g.
            period='monthly' and rolling=6 gives the rolling 6-month Excess Volatility) instead of
            one value per `period`: the standard deviation of the period's excess returns, not
            annualized (multiply by √12 for monthly returns). At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Excess Volatility values
            over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Excess Volatility values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the Excess Volatility for
        the specified `period` for each asset in the Toolkit instance.
        - The risk-free rate is often represented by the return of a risk-free investment, such as a Treasury bond.
        - The risk free rate earned with each return is a trading day of it, 1 / 252 of a year, or for a ticker that
        trades on weekends the calendar days since its previous return, on 365 days a year. The trading days per
        period are 252 / 52 (weekly), 252 / 12 (monthly), 252 / 4 (quarterly) or 252 (yearly), or 365 days a year for
        a ticker with returns on weekends.
        - With rolling, the result is the sample standard deviation of the last rolling excess returns of the chosen
        period itself, without scaling, with the risk free rate compounded over the dates in each period on which the
        ticker has a return.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ADBE", "CRM", "ORCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_excess_volatility(period="yearly")
        ```

        Which returns:

        | Date   |   ADBE |    CRM |   ORCL |   Benchmark |
        |:-------|-------:|-------:|-------:|------------:|
        | 2021   | 0.2924 | 0.2821 | 0.2927 |      0.1293 |
        | 2022   | 0.4506 | 0.4722 | 0.3053 |      0.2424 |
        | 2023   | 0.3178 | 0.2958 | 0.302  |      0.1308 |
        | 2024   | 0.3663 | 0.3594 | 0.3226 |      0.1257 |
        | 2025   | 0.3062 | 0.319  | 0.617  |      0.1949 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._historical_data[period]["Return"]
            # Each ticker earns the risk free rate compounded over its own dates in each period, so a weekend at the turn of a month that only a cryptocurrency trades on stays in the month of a stock's next trading day.  # noqa: E501
            risk_free_rate = self._risk_free_rate_data[period].reindex(
                index=period_returns.index, columns=period_returns.columns
            )
            excess_volatility = risk_model.get_excess_volatility(
                period_returns, risk_free_rate, period, window=rolling
            )
        else:
            returns = self._historical_data["daily"]["Return"]
            # Each ticker earns the risk free rate per observation of its own calendar: a trading day of it per return, or the calendar days since its previous return for a ticker that trades on weekends.  # noqa: E501
            risk_free_rate = self._risk_free_rate_data["daily"][returns.columns]

            excess_volatility = risk_model.get_excess_volatility(
                returns, risk_free_rate, period
            )

        excess_volatility = excess_volatility.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=excess_volatility,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_downside_deviation(
        self,
        period: str | None = None,
        minimum_acceptable_return: float | str = 0.0,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Downside Deviation: how widely the returns of an investment portfolio or asset fall below a
        minimum acceptable return, the volatility of the losses.

        The Downside Deviation, also known as semi-deviation, measures the dispersion of the returns
        below a minimum acceptable return (MAR), isolating the volatility of negative outcomes from the
        volatility of the overall return distribution. It underlies risk-adjusted
        return measures such as the Sortino Ratio and the Omega Ratio.

        The formula for the Downside Deviation is as follows:

        - Downside Deviation = sqrt(sum(t=1..n, min(Return_t - MAR, 0)^2) / n)

        Where MAR is the minimum acceptable return and n the number of all returns, so returns above the MAR count as a
        shortfall of zero rather than being left out.

        A higher Downside Deviation means the shortfalls below the MAR are larger or more frequent, in the units of the
        returns. Returns above the MAR count as zero, so a higher MAR counts more returns as shortfalls and raises the
        figure, and the value is only comparable at the same MAR. The Sortino Ratio divides the mean excess return by
        the Downside Deviation at a MAR of zero on the excess returns, so only that setting matches it, and a lower
        Downside Deviation makes the same excess return look better.

        The Semi-Deviation of Markowitz (1959) is the Downside Deviation with the mean as the minimum acceptable
        return: the dispersion below each sample's own mean.

        The formula for the Semi-Deviation is as follows:

        - Semi Deviation = sqrt(sum(t=1..n, min(Return_t - Mean, 0)^2) / (n - 1))

        Where Mean is the average return and the sum is divided by $$n - 1$$, as the sample variance is, since the mean is
        estimated from the same returns. Its square is the semi-variance.

        A higher Semi-Deviation means the returns scatter more below their own average over the window. Because it is
        measured from the mean rather than from a chosen MAR, it does not depend on that choice, which makes it the one
        to compare across assets over the same window. Only the returns below the mean enter it, so a long left tail
        tends to raise it relative to the standard deviation.

        For more information, see the following sources:

        - Sortino, F.A. and Price, L.N. (1994). "Performance Measurement in a Downside Risk Framework." The
        Journal of Investing, 3(3), 59-64.
        - Semi-Deviation: Markowitz, H.M. (1959). "Portfolio Selection: Efficient Diversification of Investments."
        John Wiley & Sons, chapter 9 (the semi-variance).

        Also known as: semi-deviation, downside volatility.

        Referenced against:
        - Riskfolio-Lib, SemiDeviation: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.SemiDeviation
        - skfolio, semi_deviation: https://skfolio.org/generated/skfolio.measures.semi_deviation.html

        Shares similar logic:
        - PerformanceAnalytics (R), DownsideDeviation: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/DownsideDeviation.R#L104
        - PerformanceAnalytics (R), SemiDeviation: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SemiDeviation.R#L4
        - skfolio, semi_variance: https://skfolio.org/generated/skfolio.measures.semi_variance.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            minimum_acceptable_return (float | str, optional): The minimum acceptable return (MAR) used as the
            threshold below which returns are considered downside, per observation of the chosen `period`, or
            "mean" for the Semi-Deviation below the mean. Defaults to 0.0.
            within_period (bool, optional): Whether to calculate the Downside Deviation within the specified
            period or for the entire period. Thus whether to look at the Downside Deviation within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Downside
            Deviation is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Downside Deviation values over
            time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Downside Deviation values with time as the index.

        Notes:
        - With the default MAR of 0 the result agrees with PerformanceAnalytics' DownsideDeviation over all
        returns. With the mean as the MAR it agrees with Riskfolio-Lib's SemiDeviation and skfolio's
        `semi_deviation` (skfolio's `semi_variance` is its square), while PerformanceAnalytics' SemiDeviation
        divides by n.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NEE", "DUK", "SO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_downside_deviation()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | NEE       |  0.0124 |
        | DUK       |  0.0074 |
        | SO        |  0.0079 |
        | Benchmark |  0.0081 |
        """
        period = period if period else "daily"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )
        check_rolling(rolling, self._historical_data, period)
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )
        if growth and not within_period and not rolling:
            raise InvalidArgumentError(
                "Growth calculations need one value per period, while "
                "within_period=False produces a single value for the entire period. "
                "Set within_period=True to calculate growth."
            )

        if rolling:
            returns = self._historical_data[period]["Return"]
            downside_deviation = risk_model.get_downside_deviation(
                returns, minimum_acceptable_return, window=rolling
            )
        else:
            returns = self._get_returns(period, within_period)

            downside_deviation = risk_model.get_downside_deviation(
                returns, minimum_acceptable_return
            )

        if rolling or within_period:
            downside_deviation = downside_deviation.loc[
                self._start_date : self._end_date
            ]

        return finalize_dataset(
            dataset=downside_deviation,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_upside_deviation(
        self,
        period: str | None = None,
        minimum_acceptable_return: float = 0.0,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Upside Deviation: how widely the returns of an investment portfolio or asset rise above a
        minimum acceptable return, the volatility an investor welcomes.

        The Upside Deviation is the mirror image of the Downside Deviation: it measures the dispersion of the returns
        above a minimum acceptable return (MAR), the volatility an investor welcomes. Next to the Downside Deviation it
        shows whether an asset's volatility comes from its gains or from its losses, and their ratio is the Variability
        Skewness. The idea of splitting the risk at a target return goes back to the downside risk framework of Sortino
        and van der Meer (1991).

        The formula for the Upside Deviation is as follows:

        - Upside Deviation = sqrt(sum(t=1..n, max(Return_t - MAR, 0)^2) / n)

        Where MAR is the minimum acceptable return per return, 0 by default (so with daily returns a daily figure), and
        n the number of all returns, so returns below the MAR count as zero rather than being left out. Its square is
        the upside variance, and the upper partial moment of order 1 is the upside potential. By default it runs over
        all daily returns in the date range, not scaled to a year; it can also be taken within each period or over a
        rolling window of the chosen period's returns.

        A higher Upside Deviation means larger and more frequent returns above the MAR. Read it against the Downside
        Deviation at the same MAR: an Upside Deviation above the Downside Deviation means the asset's swings lean to the
        upside, as for a positively skewed return stream, and the reverse means they lean to the downside. Bacon (2008)
        uses the upside measures in ratios such as the upside potential ratio, which divides the upside potential by the
        Downside Deviation.

        Because the deviations are measured from the MAR rather than from the mean, an asset with a high average return
        has a high Upside Deviation even when it is steady: a fund that gains 0.1% every day has an Upside Deviation of
        0.001 at a MAR of 0 without any variability. Raising the MAR lowers it. Dividing by all returns rather than only
        those above the MAR keeps it comparable with the Downside Deviation, but makes it depend on how often the asset
        beats the MAR as much as on by how much. Compare figures at the same MAR, frequency and date range. The partial
        moments of the risk module give the upper and lower moments of any order, and the volatility skewness gives the
        ratio of the upside to the downside variance.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." John Wiley & Sons, chapter
          4 (upside risk).
        - Sortino, F.A. and van der Meer, R. (1991). "Downside Risk." The Journal of Portfolio Management, 17(4), 27-31.
          https://doi.org/10.3905/jpm.1991.409343

        Also known as: upside volatility, upside semi-deviation.

        Shares similar logic:
        - PerformanceAnalytics (R), UpsideRisk: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpsideRisk.R#L54

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) per
            observation of the chosen `period` (e.g. per day), above which returns count as upside.
            Defaults to 0.0.
            within_period (bool, optional): Whether to calculate the Upside Deviation within the specified period or
            for the entire period. Thus whether to look at the Upside Deviation within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Upside Deviation
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Upside Deviation values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Upside Deviation values, per ticker, or per period (or date) and ticker.

        Notes:
        - The result agrees with the upside risk of PerformanceAnalytics' UpsideRisk over all returns.
        - Related measures: `get_downside_deviation`, `get_volatility_skewness`, `get_partial_moment`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NEE", "DUK", "SO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_upside_deviation(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    NEE |    DUK |     SO |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.0098 | 0.0077 | 0.0072 |      0.0062 |
        | 2022 | 0.014  | 0.0091 | 0.0102 |      0.0105 |
        | 2023 | 0.0112 | 0.0081 | 0.0085 |      0.0063 |
        | 2024 | 0.0109 | 0.0076 | 0.0081 |      0.0058 |
        | 2025 | 0.0124 | 0.0076 | 0.0078 |      0.0092 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = risk_model.get_partial_moment(
            returns,
            order=2,
            minimum_acceptable_return=minimum_acceptable_return,
            side="upper",
            root=True,
            window_size=rolling,
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_volatility_skewness(
        self,
        period: str | None = None,
        minimum_acceptable_return: float = 0.0,
        method: Literal["volatility", "variability"] = "volatility",
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Volatility Skewness or Variability Skewness: whether the returns of an investment portfolio
        or asset spread out more on the gain side than on the loss side of a minimum acceptable return.

        The Volatility Skewness (Bacon 2008) divides the upside variance by the downside variance around a minimum
        acceptable return (MAR). The Variability Skewness is its square root, the Upside Deviation over the Downside
        Deviation, on the scale of the returns. Both describe the asymmetry of the return distribution without the third
        moment, which a single extreme return can dominate.

        The formula for the Volatility Skewness is as follows:

        - Volatility Skewness = sum(t=1..n, max(Return_t - MAR, 0)^2) / sum(t=1..n, max(MAR - Return_t, 0)^2)
        - Variability Skewness = sqrt(Volatility Skewness)

        Where MAR is the minimum acceptable return and the sums run over all n returns of the sample, so it is the
        upside variance over the downside variance, both divided by the number of all returns, and the Variability
        Skewness equals the Upside Deviation over the Downside Deviation.

        A Volatility Skewness above 1 means the returns spread out more above the MAR than below it, and below 1 the
        volatility comes mostly from losses. The Variability Skewness reads the same way on the scale of the returns: a
        value above 1 means the Upside Deviation exceeds the Downside Deviation. A higher MAR raises the downside
        variance and lowers the upside one, so the ratio falls as the MAR rises.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." John Wiley &
        Sons, chapter 4.

        Also known as: variability skewness, upside to downside variance ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), VolatilitySkewness: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VolatilitySkewness.R#L41

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) per
            observation of the chosen `period` (e.g. per day). Defaults to 0.0.
            method (str, optional): The ratio. Options are: "volatility" (Volatility Skewness, the ratio of
            the variances), "variability" (Variability Skewness, the ratio of the deviations). Defaults to
            "volatility".
            within_period (bool, optional): Whether to calculate the Volatility Skewness within the specified period or
            for the entire period. Thus whether to look at the Volatility Skewness within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Volatility Skewness
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Volatility Skewness values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Volatility Skewness values, per ticker, or per period (or date) and ticker.

        Notes:
        - The result agrees with the volatility and variability statistics of PerformanceAnalytics'
        VolatilitySkewness.
        - A sample without a return below the MAR gives NaN.
        - Related measures: `get_upside_deviation`, `get_downside_deviation`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "QQQ", "IWM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_volatility_skewness(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    QQQ |    IWM |   Benchmark |
        |:-----|-------:|-------:|------------:|
        | 2021 | 1.1361 | 1.1843 |      1.2921 |
        | 2022 | 0.8549 | 0.9106 |      0.9091 |
        | 2023 | 1.7396 | 1.3442 |      1.4283 |
        | 2024 | 1.0406 | 1.1335 |      1.1207 |
        | 2025 | 1.2522 | 1.1954 |      1.289  |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = risk_model.get_volatility_skewness(
            returns,
            minimum_acceptable_return=minimum_acceptable_return,
            method=method,
            window_size=rolling,
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_ewma_volatility(
        self,
        lambda_: float = 0.94,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the exponentially weighted moving average (EWMA) Volatility: how volatile the daily returns of
        an investment portfolio or asset are now, weighing recent returns most, following RiskMetrics.

        The exponentially weighted moving average (EWMA) Volatility of RiskMetrics weighs recent returns more heavily
        than older ones. Unlike a fixed-window rolling Volatility, it reacts faster to changes in the underlying
        volatility regime, and it is a simpler, more interpretable alternative to a full GARCH fit. It answers how
        volatile an asset is now, rather than on average over a window, which is what a Value at Risk for tomorrow or a
        position size for today needs.

        The formula for the EWMA Volatility is as follows:

        - EWMA Variance = lambda * EWMA Variance(t-1) + (1 - lambda) * Return(t-1)^2
        - EWMA Volatility = sqrt(EWMA Variance)

        Where $$lambda$$ is the decay factor, 0.94 by default, and Return(t-1) the previous daily return, so the value on
        a day only uses the returns before it and is a forecast for that day. The recursion starts from the first squared
        return. As in RiskMetrics the mean return is taken as zero, so the squared returns themselves stand for the
        variance. The result is the volatility of one daily return, not annualized: multiply by the square root of the
        number of trading days in a year for a yearly figure.

        RiskMetrics sets the decay factor at 0.94 for daily and 0.97 for monthly data in its Technical Document. With
        0.94, about 70% of the weight sits on the last 20 trading days, so EWMA Volatility reacts within days to a
        market shock and falls back almost as quickly. A higher $$lambda$$ gives a smoother, slower series, a lower one a
        faster, noisier one. Compare the EWMA Volatility with the volatility of the year: when the EWMA figure is far
        above it, the market has just turned turbulent.

        The EWMA is a GARCH(1,1) without a constant term, so it has no long-run variance to return to: a forecast for
        many days ahead stays at today's level rather than drifting back to the average, which the GARCH model and its
        forecasts do. The decay factor is fixed rather than estimated for each asset, so it can be too fast for a
        slow-moving asset and too slow for a fast one. The first values depend on the starting point and need a few
        weeks to settle. A single extreme return enters squared and dominates the series for weeks. The GARCH and the
        GARCH forecast of the risk module estimate the weights from the data, and the realized variance measures the
        volatility from intraday returns.

        For more information, see the following source:

        - J.P. Morgan/Reuters (1996). "RiskMetrics -- Technical Document." 4th edition.

        Also known as: RiskMetrics volatility, exponentially weighted volatility.

        Shares similar logic:
        - arch, EWMAVariance: https://bashtage.github.io/arch/univariate/generated/arch.univariate.EWMAVariance.html

        Args:
            lambda_ (float, optional): The decay factor. Higher values weight the past
            more heavily (slower to react), lower values weight recent returns more
            heavily (faster to react). RiskMetrics uses 0.94 for daily data. Defaults to 0.94.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the EWMA Volatility values over
            time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Daily EWMA Volatility values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the EWMA Volatility for
        each asset in the Toolkit instance.
        - arch's EWMAVariance runs the same recursion but starts it from a backcast of the first
        returns, while this one starts from the first squared return, so the two differ by
        $$lambda^t$$ times the difference of their starting values and agree once that has decayed.
        - $$lambda$$ is 0.94 by default, and the recursion starts from the first squared return.
        - The values are daily; multiply them by the square root of 252 (365 for a ticker that trades on weekends) for
        an annualized figure comparable with the yearly `get_volatility`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["USDJPY", "EURUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_ewma_volatility().tail(5)
        ```

        Which returns:

        | Date       |   USDJPY |   EURUSD |   Benchmark |
        |:-----------|---------:|---------:|------------:|
        | 2025-12-26 |   0.0046 |   0.0021 |      0.0071 |
        | 2025-12-28 |   0.0045 |   0.0021 |             |
        | 2025-12-29 |   0.0044 |   0.002  |      0.0069 |
        | 2025-12-30 |   0.0042 |   0.002  |      0.0067 |
        | 2025-12-31 |   0.0041 |   0.002  |      0.0065 |
        """
        returns = self._historical_data["daily"]["Return"]
        ewma_volatility = risk_model.get_ewma_volatility(returns, lambda_)

        ewma_volatility = ewma_volatility.loc[self._start_date : self._end_date]
        ewma_volatility = ewma_volatility.dropna(how="all", axis=0)

        return finalize_dataset(
            dataset=ewma_volatility,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )
