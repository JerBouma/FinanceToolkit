"""Value at Risk Module"""

__docformat__ = "google"

import functools

import numpy as np
import pandas as pd

from financetoolkit.helpers import handle_portfolio
from financetoolkit.risk.helpers import (
    as_float,
    check_rolling,
    compound_into_shared_dates,
)
from financetoolkit.risk.value_at_risk import (
    backtesting_model,
    cvar_model,
    evar_model,
    var_model,
)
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
    finalize_dataset,
    whole_range_period,
)

# ruff: noqa: E501

logger = get_logger()

# The tests of get_var_backtest with the name of their P-Value row when several are run.
VAR_BACKTESTS = {
    "kupiec": "Kupiec",
    "christoffersen": "Christoffersen",
    "conditional_coverage": "Conditional Coverage",
    "duration": "Duration",
    "dynamic_quantile": "Dynamic Quantile",
    "mcneil_frey": "McNeil-Frey",
    "tick_loss": "Tick Loss",
}


def _default_window(period: str, method: str) -> int:
    """
    The rolling window of the backtests: a year of observations with a minimum of 20, as
    `get_move_significance` uses (252 is a year of daily returns but more than the history
    holds of quarterly or yearly ones), and two years with a minimum of 100 for a GARCH
    fit, which needs a longer sample (`var_model.MINIMUM_GARCH_OBSERVATIONS`).
    """
    if method == "garch":
        return max(2 * PERIODS_PER_YEAR[period], var_model.MINIMUM_GARCH_OBSERVATIONS)

    return max(PERIODS_PER_YEAR[period], 20)


def _get_backtest_window(
    window: int | None, period: str, method: str, alpha: float, returns: pd.DataFrame
) -> int:
    """
    The rolling window of a backtest: the default of `_default_window` for None, else the
    window, which the caller checked is at least 2 (a window of one return has no tail). A window
    in which not a single observation falls in the alpha tail (window * alpha < 1), or one
    as long as the returns (no out-of-sample estimate is left), gives statistics that mean
    nothing, which is logged once, for the default window as well as a chosen one.
    """
    if window is None:
        window = _default_window(period, method)

    if window * alpha < 1:
        logger.warning(
            "A window of %s %s returns holds no observation in the %s tail (window * alpha < 1), so the VaR "
            "estimates are the window's extremes and the backtest statistics mean nothing. Use a window of at "
            "least %s returns.",
            window,
            period,
            alpha,
            int(np.ceil(1 / alpha)),
        )
    if window >= len(returns):
        logger.warning(
            "A window of %s %s returns is at least as long as the %s %s returns in the data, so no "
            "out-of-sample estimate is left to backtest and every statistic is NaN. Use a shorter window "
            "or a longer date range.",
            window,
            period,
            len(returns),
            period,
        )

    return window


def _check_garch_options(garch_method: str, garch_distribution: str) -> None:
    """
    Check the GARCH model and distribution also when another method is chosen, which does
    not use them: a misspelled option is a mistake in the call either way.
    """
    check_option(
        "garch_method", garch_method, list(garch_model.GARCH_FAMILY_VARIANCE_PARAMETERS)
    )
    check_option(
        "garch_distribution",
        garch_distribution,
        list(garch_model.GARCH_FAMILY_DISTRIBUTION_PARAMETERS),
    )


def _get_out_of_sample_estimates(
    returns: pd.DataFrame,
    measure: str,
    method: str,
    alpha: float,
    window: int,
    refit_every: int = 21,
    garch_method: str = "garch",
    garch_distribution: str = "normal",
    threshold_percentile: float = 0.90,
) -> pd.DataFrame:
    """
    Builds the rolling, out-of-sample Value at Risk, Conditional Value at Risk or volatility
    path of every ticker, as used by the VaR and Expected Shortfall backtests.

    Each ticker is rolled over its own non-missing returns, so a ticker with a shorter
    history (or a missing day) does not shorten the sample of the others, and the window
    always holds `window` actual observations. The path is shifted by one
    observation so that every estimate only uses the returns before the one it is
    compared against.

    Args:
        returns (pd.DataFrame): The returns, one column per ticker.
        measure (str): "var", "cvar" or "volatility" (the sample standard deviation of the
            window, ddof=1, or the GARCH volatility forecast).
        method (str): One of "historic", "gaussian", "studentt", "evt" or "garch".
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        window (int): The number of observations in each rolling window.
        refit_every (int, optional): The number of returns between two GARCH fits. Defaults
            to 21.
        garch_method (str, optional): The GARCH variance model. Defaults to "garch".
        garch_distribution (str, optional): The GARCH innovation distribution. Defaults to
            "normal".
        threshold_percentile (float, optional): The percentile of losses above which the
            EVT method fits the Generalized Pareto Distribution in every window. Defaults
            to 0.90.

    Returns:
        pd.DataFrame: The out-of-sample estimates, on the index of `returns`.
    """
    parametric_estimators = {
        ("var", "gaussian"): var_model.get_var_gaussian,
        ("var", "studentt"): var_model.get_var_studentt,
        ("var", "evt"): var_model.get_var_evt,
        ("cvar", "gaussian"): cvar_model.get_cvar_gaussian,
        ("cvar", "studentt"): cvar_model.get_cvar_studentt,
        ("cvar", "evt"): cvar_model.get_cvar_evt,
    }

    if method == "evt" and measure != "volatility":
        # The fit needs MINIMUM_NUMBER_OF_EXCEEDANCES losses above the threshold in a window, see var_model.fit_gpd_tail. A shorter window gives NaN everywhere, so that is reported once instead of fitting every window.  # noqa: E501
        exceedances_per_window = var_model.get_number_of_exceedances(
            pd.DataFrame(np.arange(window, dtype=float)), threshold_percentile
        ).iloc[0]

        if exceedances_per_window < var_model.MINIMUM_NUMBER_OF_EXCEEDANCES:
            logger.warning(
                "A window of %s returns holds %s losses above the %s percentile, fewer than the %s the "
                "Extreme Value Theory fit needs, so the estimates are NaN. Use a window of at least %s "
                "or a lower threshold_percentile.",
                window,
                int(exceedances_per_window),
                threshold_percentile,
                var_model.MINIMUM_NUMBER_OF_EXCEEDANCES,
                int(
                    np.ceil(
                        var_model.MINIMUM_NUMBER_OF_EXCEEDANCES
                        / (1 - threshold_percentile)
                    )
                ),
            )

            return pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)

        parametric_estimators[(measure, method)] = functools.partial(
            parametric_estimators[(measure, method)],
            threshold_percentile=threshold_percentile,
            warn=False,
        )

    estimates = {}

    for column in returns.columns:
        column_returns = returns[column].dropna()

        if method == "garch":
            # One rolling fit serves the VaR, the CVaR and the volatility, see garch_model.get_garch_family_rolling_forecast.  # noqa: E501
            if len(column_returns) < window:
                estimates[column] = pd.Series(np.nan, index=returns.index)
                continue
            if measure == "volatility":
                estimate = garch_model.get_garch_family_rolling_forecast(
                    column_returns,
                    window,
                    refit_every,
                    garch_method,
                    garch_distribution,
                    "constant",
                )["Volatility"]
            else:
                estimate = var_model.get_var_garch(
                    column_returns,
                    alpha,
                    window,
                    refit_every,
                    garch_method,
                    garch_distribution,
                    expected_shortfall=measure == "cvar",
                )
        elif measure == "volatility":
            estimate = column_returns.rolling(window=window).std(ddof=1)
        elif method == "historic":
            estimate = (
                var_model.get_var_historic(column_returns, alpha, window=window)
                if measure == "var"
                else cvar_model.get_cvar_historic(column_returns, alpha, window=window)
            )
        elif method == "gaussian":
            # The gaussian estimate only needs the mean and the sample standard deviation, which
            # a rolling window gives in one pass, so the same formula is applied to it directly.
            estimate = parametric_estimators[(measure, method)](
                column_returns.rolling(window=window), alpha
            )
        else:
            # The Student-t and EVT estimates fit a distribution to every window, which takes
            # seconds per thousand windows.
            estimator = parametric_estimators[(measure, method)]
            estimate = column_returns.rolling(window=window).apply(
                lambda window, estimator=estimator: as_float(estimator(window, alpha)),
                raw=False,
            )

        # A trailing rolling window includes the current observation (and a GARCH forecast is dated by the last return it uses), so without the shift each estimate would be compared against a return it was computed from.  # noqa: E501
        estimates[column] = estimate.shift(1).reindex(returns.index)

    return pd.DataFrame(estimates, index=returns.index, columns=returns.columns)


@filter_shown_columns
@track_sources
@whole_range_period
class ValueAtRiskRisk:
    """
    Value at Risk and its relatives: the Generalized Pareto tail fit and mean excess function behind the EVT VaR, conditional and entropic VaR, the higher moment coherent risk and expected quadratic shortfall, marginal and component VaR, and the VaR and expected shortfall backtests.
    """

    @handle_portfolio
    @handle_errors
    def get_value_at_risk(
        self,
        period: str | None = None,
        alpha: float = 0.05,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: str = "historic",
        threshold_percentile: float = 0.90,
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Value at Risk (VaR) of an investment portfolio or asset's returns: the return that a period
        only falls below with a small probability alpha, a bad-case loss.

        The Value at Risk (VaR) is a risk measure: the return that a period only falls below with a small probability
        alpha, so a 5% VaR of -0.03 means a loss of more than 3% in about one period out of twenty. Risk managers set
        limits with it (Jorion, 2006) and the Basel rules of 1996 built banks' market-risk capital on it (their
        current framework of 2019 uses the Expected Shortfall), as it sums up the risk of a position in one number in the
        unit that matters, the loss. The VaR is a return (negative for a loss). The methods differ in how they estimate
        the tail of the returns, from the plain history to fitted distributions and volatility models.

        A VaR says how bad a period gets at the chosen confidence level, not how bad the periods beyond it are, so two
        assets with the same VaR can have very different tails (see the Conditional Value at Risk for that). Assets
        compare only over the same period and confidence level. Scaling a daily VaR to a longer horizon with the square
        root of time assumes independent and identically distributed returns, which volatility clustering breaks.

        The Historical VaR is the empirical quantile of the returns: no distribution is assumed, the past returns are
        the distribution.

        The formula for the Historical VaR is as follows:

        - Historical VaR = Quantile(Returns, alpha)

        Where Returns are the past returns and $$alpha$$ the tail probability (0.05 for the 95% confidence level). The
        quantile interpolates linearly between the two nearest returns. The Historical VaR depends heavily on the
        window: one calm year gives a much smaller figure than a window that includes a crisis, and it can never be
        worse than the worst return in the window.

        The Gaussian VaR, also called the parametric or variance-covariance VaR, assumes normally distributed returns.

        The formula for the Gaussian VaR is as follows:

        - Gaussian VaR = Mean + z * Std

        Where Mean and Std are the average and the sample standard deviation of the returns (with $$n - 1$$ in the
        denominator), z the standard normal quantile at $$alpha$$ and $$alpha$$ the tail probability (0.05 for the 95%
        confidence level). It needs only the mean and the standard deviation.

        A more negative Gaussian VaR means a larger loss at the chosen confidence level, and a less negative one a
        smaller loss. Compare it with the Historical VaR over the same window: when the historic figure is clearly
        further below zero, the returns have fatter tails than the normal distribution, and the Gaussian VaR understates
        the loss, more so at small alphas. The figure is the mean plus a multiple of the standard deviation, so from one
        window to the next it moves mostly with the volatility.

        The Cornish-Fisher VaR, also called the modified VaR, corrects the Gaussian VaR for the skewness and excess
        kurtosis of the returns with the Cornish-Fisher expansion of the quantile.

        The formula for the Cornish-Fisher VaR starts from the standard normal quantile z at the tail probability
        $$alpha$$ (0.05 for the 95% confidence level) and corrects it for the sample skewness S and the sample excess
        kurtosis K of the returns:

        - z_cf = z + (z^2 - 1) * S / 6 + (z^3 - 3 * z) * K / 24 - (2 * z^3 - 5 * z) * S^2 / 36

        The VaR then takes that corrected quantile in place of z in the Gaussian VaR, with Mean and Std the average
        and the sample standard deviation of the returns (with $$n - 1$$ in the denominator):

        - Cornish-Fisher VaR = Mean + z_cf * Std

        Negative skewness and fat tails make it worse than the Gaussian VaR; for very skewed or fat-tailed returns the
        expansion itself becomes unreliable.

        The Student-T VaR takes the quantile of a Student-T distribution fitted to the returns, which allows for
        fatter tails than the normal distribution.

        The formula for the Student-T VaR is as follows:

        - Student-T VaR = Location + Scale * InverseStudentT(alpha, v)

        Where InverseStudentT is the quantile function of the standard Student-T distribution, $$alpha$$ the tail
        probability (0.05 for the 95% confidence level), and the degrees of freedom v, Location and Scale are fitted to
        the returns by maximum likelihood.

        A Student-T VaR further below zero than the Gaussian VaR at the same alpha means the fitted tails are fatter
        than the normal ones, and the fewer the degrees of freedom, the larger that gap. Compare it with the Historical
        VaR too: a Student-T figure close to the Historical VaR means the fitted tail matches the shape of the returns,
        while a large difference points to a fit that misses the tail. A short window pins the degrees of freedom down
        poorly, so the tail is then less certain.

        The EVT VaR uses Extreme Value Theory: it fits a Generalized Pareto Distribution to the losses beyond a high
        threshold only (peaks over threshold) and takes the VaR from that tail.

        The formula for the EVT VaR is as follows:

        - EVT VaR = -(u + (Scale_GPD / xi) * ((alpha / p)^(-xi) - 1))

        Where u is the loss at a high percentile of the losses (the threshold), $$xi$$ and $$Scale_GPD$$ the shape and
        scale of the Generalized Pareto Distribution fitted to the losses above it, p the fraction of losses above it and
        $$alpha$$ the tail probability (0.05 for the 95% confidence level). It models the extreme tail directly and suits
        small alphas, but rests on few observations, so it needs a long history.

        The Kernel VaR is a smoothed Historical VaR: the alpha quantile of a Gaussian kernel density of the returns.

        The formula for the Kernel VaR first sets the bandwidth h, how far each return is smoothed out, with
        Silverman's rule from the sample standard deviation Std of the n returns:

        - h = Std * (4 / (3 * n))^(1 / 5)

        Each return $$Return_i$$ then becomes a small normal curve of width h around it, and the Kernel VaR is the level
        below which these curves together hold the tail probability $$alpha$$ (0.05 for the 95% confidence level), with
        NormalCDF the standard normal distribution function:

        - mean(NormalCDF((Kernel VaR - Return_i) / h)) = alpha

        It keeps the shape of the history but moves less from one window to the next than the Historical VaR.

        The GARCH VaR is the conditional VaR of the next period: it scales a quantile with the volatility that a
        GARCH-family model forecasts from the latest returns.

        The formula for the GARCH VaR is as follows:

        - GARCH VaR = Mu + Volatility_{t+1} * InverseF(alpha)

        Where Mu is the constant mean and $$Volatility_{t+1}$$ the one-step volatility forecast of a GARCH-family model
        fitted by maximum likelihood, InverseF the quantile function of its standardized innovations (normal, Student-t
        or skewed) and $$alpha$$ the tail probability (0.05 for the 95% confidence level).

        A more negative GARCH VaR means the model expects larger losses in the next period than the returns of the whole
        window suggest. Volatility clusters: a turbulent day tends to follow a turbulent day, and the GARCH VaR builds
        that in. Compare it with the Gaussian or Historical VaR over the same window: a GARCH VaR well below them says
        the latest volatility is high, while one close to them or less negative says the market has calmed. It is a
        forecast for the next period from the latest returns, so it is not the VaR of an average day in the window.

        The Filtered Historical VaR, from filtered historical simulation (FHS), combines the GARCH VaR with the
        Historical VaR: it takes the empirical quantile of the standardized residuals of the GARCH fit instead of a
        distribution's quantile.

        The formula for the Filtered Historical VaR starts from a GARCH-family model fitted to the returns, with a
        constant mean Mu and a fitted volatility $$Volatility_s$$ for every period s. Dividing each return $$Return_s$$ by
        the volatility of its own period filters out the volatility clusters and leaves the standardized residuals
        $$z_s$$:

        - z_s = (Return_s - Mu) / Volatility_s

        The VaR then takes the empirical quantile of these residuals at the tail probability $$alpha$$ (0.05 for the 95%
        confidence level) and scales it back up with the model's volatility forecast for the next period,
        $$Volatility_{t+1}$$:

        - Filtered Historical VaR = Mu + Volatility_{t+1} * Quantile(z, alpha)

        The tail is that of the history, with its skewness and fat tails, scaled to today's volatility: it keeps the
        strength of the Historical VaR, no assumed distribution, and adds the GARCH VaR's response to the current
        market.

        The Expectile VaR is the alpha expectile of the returns: the level at which the expected gains above it,
        weighted by alpha, balance the expected losses below it.

        The formula for the Expectile VaR is as follows:

        - alpha * E(max(Return - Expectile VaR, 0)) = (1 - alpha) * E(max(Expectile VaR - Return, 0))

        Where E is the expected value over the returns and $$alpha$$ the tail probability (0.05 for the 95% confidence
        level). It weighs how large the losses below it are, not only how often they occur, and for an alpha of at most
        one half it is coherent and elicitable (Bellini, Klar, Müller and Rosazza Gianin, 2014), the only law-invariant
        risk measure with both properties (Ziegel, 2016).

        A more negative Expectile VaR means the losses below it are larger on average, not only more frequent, because
        the expectile weighs the size of each loss. It lies closer to the mean than the quantile at the same alpha: for
        normal returns the 1% quantile matches about the 0.15% expectile. Compare it with the Historical VaR at the same
        alpha: where the two differ, the size of the losses below the level, rather than how often they occur, is what
        separates them.

        For more information, see the following sources:

        - Historical VaR, Gaussian VaR: Jorion, P. (2006). "Value at Risk: The New Benchmark for Managing
        Financial Risk." 3rd edition, McGraw-Hill.
        - Gaussian VaR: J.P. Morgan and Reuters (1996). "RiskMetrics Technical Document." 4th edition.
        - Cornish-Fisher VaR: Cornish, E.A. and Fisher, R.A. (1938). "Moments and Cumulants in the Specification of
        Distributions." Revue de l'Institut International de Statistique, 5(4), 307-320.
        - Cornish-Fisher VaR: Favre, L. and Galeano, J.A. (2002). "Mean-Modified Value-at-Risk Optimization with
        Hedge Funds." Journal of Alternative Investments, 5(2), 21-25.
        - Kernel VaR: Gourieroux, C., Laurent, J.P. and Scaillet, O. (2000). "Sensitivity Analysis of Values at
        Risk." Journal of Empirical Finance, 7(3-4), 225-245.
        - Kernel VaR: Silverman, B.W. (1986). "Density Estimation for Statistics and Data Analysis." Chapman and
        Hall.
        - EVT VaR, GARCH VaR: McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for
        Heteroscedastic Financial Time Series: An Extreme Value Approach." Journal of Empirical Finance, 7(3-4),
        271-300.
        - Filtered Historical VaR: Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). "VaR without
        Correlations for Portfolios of Derivative Securities." Journal of Futures Markets, 19(5), 583-602.
        - Filtered Historical VaR: Hull, J. and White, A. (1998). "Incorporating Volatility Updating into the
        Historical Simulation Method for Value-at-Risk." Journal of Risk, 1(1), 5-19.
        - Expectile VaR: Newey, W.K. and Powell, J.L. (1987). "Asymmetric Least Squares Estimation and Testing."
        Econometrica, 55(4), 819-847.
        - Expectile VaR: Bellini, F., Klar, B., Müller, A. and Rosazza Gianin, E. (2014). "Generalized Quantiles
        as Risk Measures." Insurance: Mathematics and Economics, 54, 41-48.
        - Expectile VaR: Ziegel, J.F. (2016). "Coherence and Elicitability." Mathematical Finance, 26(4), 901-918.
        - Historical VaR: Basel Committee on Banking Supervision (1996). "Amendment to the Capital Accord to
        Incorporate Market Risks."
        - Historical VaR: Basel Committee on Banking Supervision (2019). "Minimum capital requirements for market
        risk."

        Also known as:
        - Historical VaR: VaR, historical simulation VaR
        - Gaussian VaR: parametric VaR, variance-covariance VaR, delta-normal VaR, normal VaR
        - Cornish-Fisher VaR: modified VaR, CF VaR
        - Student-T VaR: Student-t VaR, t VaR
        - EVT VaR: extreme value VaR, peaks over threshold VaR, POT VaR, GPD VaR
        - Kernel VaR: kernel density VaR, smoothed historical VaR
        - GARCH VaR: GARCH-based VaR, volatility-adjusted VaR
        - Filtered Historical VaR: filtered historical simulation, FHS
        - Expectile VaR: expectile, expectile-based VaR

        Referenced against:
        - scipy, gaussian_kde (Kernel VaR): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html
        - arch, GARCH (GARCH VaR): https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html

        Shares similar logic:
        - PerformanceAnalytics (R), VaR (Historical VaR, Gaussian VaR, Cornish-Fisher VaR): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329
        - empyrical, value_at_risk (Historical VaR): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2095
        - quantstats, value_at_risk (Gaussian VaR): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2014
        - Riskfolio-Lib, VaR_Hist (Historical VaR): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.VaR_Hist
        - skfolio, value_at_risk (Historical VaR): https://skfolio.org/generated/skfolio.measures.value_at_risk.html
        - empyrical, gpd_risk_estimates (EVT VaR): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1675
        - rugarch (R), ugarchroll (GARCH VaR): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1141

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float, optional): The tail probability for the VaR calculation (e.g., 0.05 for the 95%
            confidence level). Defaults to 0.05.
            within_period (bool, optional): Whether to calculate VaR within the specified period or for the entire
            period. Thus whether to look at the VaR within a specific year (if period = 'yearly') or look at the entirety
            of all years. Defaults to False. Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, VaR is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period` (e.g. a rolling 60-day VaR). Only available for the historic, GARCH and filtered
            historic methods (the number of returns of every fit, at least 100); see `get_var_backtest` for a rolling, out-of-sample VaR path under the other
            parametric distributions. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the VaR values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The estimator of the VaR, a distribution or a model. Options are: "historic"
            (Historical VaR, the empirical quantile), "gaussian" (Gaussian VaR, a normal distribution),
            "cornish-fisher" (Cornish-Fisher VaR, the Cornish-Fisher expansion), "studentt" (Student-T VaR, a
            Student-T distribution), "evt" (EVT VaR, Extreme Value Theory), "kernel" (Kernel VaR, a Gaussian kernel
            density), "garch" (GARCH VaR, a GARCH-family model), "filtered_historic" (Filtered Historical VaR,
            filtered historical simulation), "expectile" (Expectile VaR, the alpha expectile). Defaults to "historic".
            The parametric distributions use the sample standard deviation; "cornish-fisher" adjusts the gaussian
            quantile for the skewness and excess kurtosis of the returns (see `var_model.get_var_cornish_fisher`),
            "studentt" uses the quantile of a Student-T distribution fitted by maximum likelihood and "kernel" the
            quantile of a Gaussian kernel density of the returns. "garch" fits a GARCH-family model per ticker (and
            per period with `within_period`), which takes one to five seconds per fit and needs at least 100 returns;
            a ticker or period with fewer is NaN. "filtered_historic" fits the same model.
            threshold_percentile (float, optional): Only used with the "evt" method. The percentile
            of losses above which the Generalized Pareto Distribution is fitted; `alpha` can be at most
            the share of the losses above the threshold (about 1 - `threshold_percentile`), and a larger
            `alpha` raises an InvalidArgumentError. At alpha = 1 - `threshold_percentile` the EVT VaR is
            the threshold itself, the historic VaR, so alpha is taken below it. The fit needs at least 10
            losses above the threshold (about 100 returns at 0.90); a period with fewer is NaN, with a
            logged warning. Defaults to 0.90.
            refit_every (int, optional): Only used with the GARCH and filtered historic methods and `rolling`.
            The number of returns between two fits; the fitted model filters the returns in between. Every refit after the
            first starts from the previous fit and takes a fraction of a second. Defaults to 21.
            garch_method (str, optional): Only used with the GARCH and filtered historic methods. The variance
            model of `get_garch`.
            Options are: "garch" (GARCH), "gjr" (GJR-GARCH), "egarch"
            (EGARCH), "igarch" (IGARCH), "aparch" (APARCH), "tgarch" (threshold GARCH), "ngarch" (nonlinear GARCH),
            "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH), "component" (component GARCH),
            "figarch" (FIGARCH). Defaults to "garch".
            garch_distribution (str, optional): Only used with the GARCH and filtered historic methods. The
            innovation distribution.
            Options are: "normal" (normal), "t" (Student-t), "skewt" (Hansen's skewed
            Student-t), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t), "ged" (generalized error
            distribution), "johnson_su" (Johnson's SU). Defaults to "normal".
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
            pd.Series: VaR values with time as the index.

        Notes:
        - The VaR is calculated over the whole period, per period with `within_period` or over each trailing
        window of `rolling` returns. With the GARCH and filtered historical methods and `rolling`, the model is
        refitted every `refit_every` returns on the `rolling` returns before it, and the value at each date is
        the VaR of the next period given the returns up to that date (McNeil and Frey 2000). Their model is
        `garch_method` with innovations `garch_distribution`; for the filtered historical VaR the
        distribution only serves the fit. The EVT threshold is `threshold_percentile`.
        - At an `alpha` of 1 - `threshold_percentile` the EVT VaR is the threshold itself, the historic VaR, so alpha is
        taken below it: the default threshold of 0.90 fits the worst 10% of the losses, as McNeil and Frey (2000) do.
        - The kernel VaR equals the quantile of scipy's `gaussian_kde` with Silverman's bandwidth. It differs
        from PerformanceAnalytics' kernel VaR, which is the kernel estimator of the component VaR of
        Epperlein and Smillie (2006) and is not defined for a single asset.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "ETHUSD", "^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_value_at_risk(period="yearly", within_period=True)
        ```

        Which returns:

        |      |   BTCUSD |   ETHUSD |   ^GSPC |   Benchmark |
        |:-----|---------:|---------:|--------:|------------:|
        | 2021 |  -0.0626 |  -0.0838 | -0.013  |     -0.0126 |
        | 2022 |  -0.0574 |  -0.0742 | -0.0264 |     -0.0263 |
        | 2023 |  -0.0312 |  -0.0374 | -0.0138 |     -0.0138 |
        | 2024 |  -0.0407 |  -0.0533 | -0.0134 |     -0.0132 |
        | 2025 |  -0.0358 |  -0.0569 | -0.0161 |     -0.0165 |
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

        check_option(
            "method",
            method,
            [
                "historic",
                "gaussian",
                "cornish-fisher",
                "studentt",
                "evt",
                "kernel",
                "garch",
                "filtered_historic",
                "expectile",
            ],
        )
        _check_garch_options(garch_method, garch_distribution)
        validate_alpha(alpha)
        if rolling and method not in ("historic", "garch", "filtered_historic"):
            raise InvalidArgumentError(
                "The rolling parameter is only available for method='historic', method='garch' "
                "and method='filtered_historic'. Use get_var_backtest to obtain a rolling, out-of-sample "
                "VaR path under one of the other parametric distributions instead."
            )

        if method in ("garch", "filtered_historic"):
            value_at_risk = var_model.get_var_garch(
                (
                    self._historical_data[period]["Return"]
                    if rolling
                    else self._get_returns(period, within_period)
                ),
                alpha,
                rolling,
                refit_every,
                garch_method,
                garch_distribution,
                filtered=method == "filtered_historic",
            )
        elif rolling:
            returns = self._historical_data[period]["Return"]
            value_at_risk = var_model.get_var_historic(returns, alpha, window=rolling)
        else:
            returns = self._get_returns(period, within_period)

            if method == "historic":
                value_at_risk = var_model.get_var_historic(returns, alpha)
            elif method == "gaussian":
                value_at_risk = var_model.get_var_gaussian(returns, alpha)
            elif method == "cornish-fisher":
                value_at_risk = var_model.get_var_cornish_fisher(returns, alpha)
            elif method == "studentt":
                value_at_risk = var_model.get_var_studentt(returns, alpha)
            elif method == "evt":
                value_at_risk = var_model.get_var_evt(
                    returns, alpha, threshold_percentile
                )
            elif method == "expectile":
                value_at_risk = var_model.get_var_expectile(returns, alpha)
            else:
                value_at_risk = var_model.get_var_kernel(returns, alpha)

        if rolling or within_period:
            value_at_risk = value_at_risk.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=value_at_risk,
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
    def get_conditional_value_at_risk(
        self,
        period: str | None = None,
        alpha: float | list[float] = 0.05,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: str = "historic",
        threshold_percentile: float = 0.90,
        alpha_weights: list[float] | None = None,
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Conditional Value at Risk (CVaR) of an investment portfolio or asset's returns: the average
        return in the worst $$alpha$$ share of the periods, how bad the bad cases are.

        The Conditional Value at Risk (CVaR), also called the Expected Shortfall (ES), is the average return of the
        periods that fall at or below the Value at Risk (VaR). Where the VaR says how bad a period gets at the chosen
        confidence level, the CVaR says how bad the periods beyond it are on average: a 5% CVaR of -0.045 means that
        the worst one in twenty periods lose 4.5% on average. At the same $$alpha$$ the CVaR is always at least as bad as
        the VaR, and the gap between the two shows how fat the tail is.

        The CVaR exists because the VaR has two flaws. Artzner, Delbaen, Eber and Heath (1999) set out the properties
        a coherent risk measure needs, and the VaR fails one of them, subadditivity: the VaR of a portfolio can exceed
        the sum of the VaRs of its parts, so it can penalise diversification. The VaR also ignores everything beyond
        its quantile, so a position with rare but catastrophic losses can have the same VaR as a much safer one. The
        CVaR is coherent (Acerbi and Tasche, 2002) and weighs the size of the losses in the tail, and Rockafellar and
        Uryasev (2000) showed that it can be minimized as a linear program in portfolio optimization. The Basel
        Committee's minimum capital requirements for market risk (the Fundamental Review of the Trading Book) replaced the
        99% VaR with the 97.5% Expected Shortfall for banks' market-risk capital.

        The CVaR is a return (negative for a loss). It rests on the few returns in the tail (a year of daily returns at
        the 95% confidence level leaves about 12 days), so a single extreme day can move it a lot; a longer window or a
        fitted distribution gives a steadier figure. Assets compare only over the same period and confidence level. The
        methods differ in how they estimate the tail, from the plain history to fitted distributions and volatility
        models.

        The Weighted Conditional Value at Risk (Weighted CVaR) combines several tail probabilities $$alpha_1$$ to
        $$alpha_K$$: it is the weighted sum of the CVaR at each of them.

        The formula for the Weighted Conditional Value at Risk is as follows:

        - Weighted CVaR = sum(k=1..K, Weight_k * CVaR(alpha_k))

        Where $$CVaR(alpha_k)$$ is the CVaR at the tail probability $$alpha_k$$ and $$Weight_k$$ its weight. With
        non-negative
        weights that sum to 1 this is a spectral risk measure (Acerbi, 2002): it weighs the worst returns more than
        the CVaR at the largest alpha does, and any weighting of the tail can be built from enough tail probabilities.

        The Historical CVaR is the average of the returns at or below the Historical VaR: no distribution is assumed,
        the past returns are the distribution.

        The formula for the Historical CVaR first takes the Historical VaR, the empirical quantile of the n returns
        at the tail probability $$alpha$$ (0.05 for the 95% confidence level), interpolated linearly between the two
        nearest returns:

        - VaR = Quantile(Return, alpha)

        It then averages the returns $$Return_t$$ at or below that VaR, with the indicator $$I_t$$ marking those returns:

        - I_t = 1 if Return_t <= VaR
        - I_t = 0 if Return_t > VaR
        - Historical CVaR = sum(t=1..n, I_t * Return_t) / sum(t=1..n, I_t)

        The Historical CVaR depends heavily on the window: a calm year gives a much smaller figure than a window that
        includes a crisis, and it can never be worse than the worst return in the window.

        The Gaussian CVaR, also called the parametric or variance-covariance CVaR, assumes normally distributed
        returns, for which the average of the tail has a closed form.

        The formula for the Gaussian CVaR is as follows:

        - Gaussian CVaR = Mean - Std * NormalPDF(z) / alpha

        Where Mean and Std are the average and the sample standard deviation of the returns (with $$n - 1$$ in the
        denominator), z the standard normal quantile at alpha, NormalPDF the standard normal density and $$alpha$$ the
        tail probability (0.05 for the 95% confidence level). At the 95% confidence level the Gaussian CVaR lies about
        2.06 standard deviations below the mean, against 1.645 for the Gaussian VaR. It needs only the mean and the
        standard deviation.

        A more negative Gaussian CVaR means a larger average loss in the worst alpha share of periods, and it is always
        further below zero than the Gaussian VaR at the same alpha. Compare it with the Historical CVaR over the same
        window: when the historic figure is clearly further below zero, the tail is fatter than the normal distribution,
        and the Gaussian CVaR understates the average loss, more so at small alphas. Because it is set by the mean and
        the standard deviation alone, it changes only as those two move.

        The Cornish-Fisher CVaR, also called the modified CVaR or modified Expected Shortfall, corrects the Gaussian
        CVaR for the skewness and excess kurtosis of the returns. It averages the returns below the Cornish-Fisher
        quantile under the Edgeworth expansion of their density, the density that belongs to the same skewness and
        excess kurtosis, which has a closed form (Boudt, Peterson and Croux, 2008).

        The formula for the Cornish-Fisher CVaR first corrects the standard normal quantile z at the tail probability
        $$alpha$$ (0.05 for the 95% confidence level) for the sample skewness S and the sample excess kurtosis K of the
        returns with the Cornish-Fisher expansion:

        - h = z + (z^2 - 1) * S / 6 + (z^3 - 3 * z) * K / 24 - (2 * z^3 - 5 * z) * S^2 / 36

        The average standardized loss E below h under the Edgeworth density then follows from the standard normal
        density NormalPDF at h:

        - E = NormalPDF(h) * (1 + h^3 * S / 6 + (h^6 - 9 * h^4 + 9 * h^2 + 3) * S^2 / 72 + (h^4 - 2 * h^2 - 1) * K / 24) / alpha

        The CVaR scales it with Mean and Std, the average and the sample standard deviation of the returns (with
        $$n - 1$$ in the denominator), and is never less negative than the Cornish-Fisher VaR (Mean + h * Std):

        - Cornish-Fisher CVaR = Mean - Std * max(E, -h)

        Negative skewness and fat tails make it worse than the Gaussian CVaR, and without skewness and excess kurtosis
        it is the Gaussian CVaR. The expansion is only a valid distribution for moderate skewness and excess kurtosis
        (Maillard, 2012); beyond that E can fall below the VaR, and the CVaR is then the Cornish-Fisher VaR.

        The Student-T CVaR averages the tail of a Student-T distribution fitted to the returns, which allows for
        fatter tails than the normal distribution.

        The formula for the Student-T CVaR first takes the quantile t of the standard Student-T distribution with v
        degrees of freedom at $$1 - alpha$$, with $$alpha$$ the tail probability (0.05 for the 95% confidence level) and
        InverseStudentT the quantile function of that distribution:

        - t = InverseStudentT(1 - alpha, v)

        The average of the tail then follows in closed form from the density StudentTPDF of that distribution at t,
        shifted and scaled by the fitted Location and Scale:

        - Student-T CVaR = Location - Scale * (v + t^2) / (v - 1) * StudentTPDF(t, v) / alpha

        Where v, Location and Scale are fitted to the returns by maximum likelihood. The tail only has a mean for more
        than one degree of freedom.

        A Student-T CVaR further below zero than the Gaussian CVaR at the same alpha means the fitted tail is fatter,
        and the fewer the degrees of freedom, the larger the gap. Compare it with the Student-T VaR at the same alpha:
        the difference between the two is the average loss beyond the level, which is what the CVaR adds to the VaR. The
        fitted degrees of freedom decide how far that average loss reaches, so a window that changes them changes the
        CVaR most.

        The Laplace CVaR assumes a Laplace (double exponential) distribution of the returns, whose tails decay
        exponentially and so are fatter than those of the normal distribution.

        The formula for the Laplace CVaR first sets the scale b of the Laplace distribution so that its variance,
        $$2 * b^2$$, matches the sample variance of the returns, with Std the sample standard deviation (with $$n - 1$$ in
        the denominator):

        - b = Std / sqrt(2)

        The average of the tail then has a closed form for a tail probability $$alpha$$ (0.05 for the 95% confidence
        level) of at most one half, with Mean the average return:

        - Laplace CVaR = Mean - b * (1 - ln(2 * alpha))

        At the 95% confidence level the Laplace CVaR lies about 2.34 standard deviations below the mean, against about
        2.06 for the Gaussian CVaR with the same mean and standard deviation.

        The Logistic CVaR assumes a logistic distribution of the returns, bell-shaped like the normal distribution
        but with somewhat fatter tails.

        The formula for the Logistic CVaR first sets the scale s of the logistic distribution so that its variance,
        $$pi^2 * s^2 / 3$$, matches the sample variance of the returns, with Std the sample standard deviation (with
        $$n - 1$$ in the denominator):

        - s = Std * sqrt(3) / pi

        The average of the tail then has a closed form, with Mean the average return and $$alpha$$ the tail probability
        (0.05 for the 95% confidence level):

        - Logistic CVaR = Mean - s * ln((1 - alpha)^(1 - 1 / alpha) / alpha)

        At the 95% confidence level the Logistic CVaR lies about 2.19 standard deviations below the mean, between the
        Gaussian CVaR (about 2.06) and the Laplace CVaR (about 2.34) with the same mean and standard deviation.

        The EVT CVaR uses Extreme Value Theory: it fits a Generalized Pareto Distribution to the losses beyond a high
        threshold only (peaks over threshold) and averages the tail of that distribution.

        The formula for the EVT CVaR starts from the EVT VaR as a positive loss, with u the loss at a high percentile
        of the losses (the threshold), $$xi$$ and $$Scale_GPD$$ the shape and scale of the Generalized Pareto Distribution
        fitted to the losses above it, p the fraction of losses above it and $$alpha$$ the tail probability (0.05 for the
        95% confidence level):

        - VaR_Loss = u + (Scale_GPD / xi) * ((alpha / p)^(-xi) - 1)

        The losses beyond the VaR exceed it on average by the mean excess of the Generalized Pareto Distribution,
        which rises linearly with the level, and the CVaR is the resulting average loss as a return:

        - EVT CVaR = -(VaR_Loss + Scale_GPD - xi * u) / (1 - xi)

        It models the extreme tail directly and suits small alphas, but rests on few observations, so it needs a long
        history. A larger shape $$xi$$ means a fatter tail; for a shape of 1 or more the tail has no mean and the EVT CVaR
        does not exist, while the EVT VaR still does.

        The Kernel CVaR is a smoothed Historical CVaR: the average return below the Kernel VaR under a Gaussian kernel
        density of the returns.

        The formula for the Kernel CVaR first sets the bandwidth h, how far each return is smoothed out, with
        Silverman's rule from the sample standard deviation Std of the n returns:

        - h = Std * (4 / (3 * n))^(1 / 5)

        Each return $$Return_i$$ then becomes a small normal curve of width h around it, and the Kernel VaR is the level
        below which these curves together hold the tail probability $$alpha$$ (0.05 for the 95% confidence level), with
        NormalCDF the standard normal distribution function:

        - mean(NormalCDF((Kernel VaR - Return_i) / h)) = alpha

        The Kernel CVaR is the average of the smoothed density below that level, which has a closed form in the
        distance $$u_i$$ of each return to the Kernel VaR, with NormalPDF the standard normal density:

        - u_i = (Kernel VaR - Return_i) / h
        - Kernel CVaR = mean(Return_i * NormalCDF(u_i) - h * NormalPDF(u_i)) / alpha

        It keeps the shape of the history but moves less from one window to the next than the Historical CVaR.

        The GARCH CVaR is the conditional CVaR of the next period: it scales the average tail of the standardized
        innovations of a GARCH-family model with the volatility that the model forecasts from the latest returns.

        The formula for the GARCH CVaR first takes the expected shortfall $$ES_z$$ of the standardized innovations z of
        the model (normal, Student-t or skewed), the average of z below its own $$alpha$$ quantile, with InverseF the
        quantile function of their distribution, $$alpha$$ the tail probability (0.05 for the 95% confidence level) and
        the indicator I marking the tail:

        - I = 1 if z <= InverseF(alpha)
        - I = 0 if z > InverseF(alpha)
        - ES_z = E(z * I) / alpha

        The CVaR then scales it with the forecast of the model, with Mu the constant mean and $$Volatility_{t+1}$$ the
        one-step volatility forecast of the GARCH-family model fitted by maximum likelihood:

        - GARCH CVaR = Mu + Volatility_{t+1} * ES_z

        Volatility clusters: a turbulent day tends to follow a turbulent day. The GARCH CVaR builds that in, so it
        responds to the latest volatility where a CVaR estimated from the returns of the period weighs every return
        equally: it rises quickly in a turbulent market and falls back as the market calms. That makes it the CVaR of
        tomorrow given today, rather than the CVaR of an average day of the period.

        The Filtered Historical CVaR, from filtered historical simulation (FHS), combines the GARCH CVaR with the
        Historical CVaR: it averages the empirical tail of the standardized residuals of the GARCH fit instead of the
        tail of an assumed distribution.

        The formula for the Filtered Historical CVaR starts from a GARCH-family model fitted to the n returns, with a
        constant mean Mu and a fitted volatility $$Volatility_s$$ for every period s. Dividing each return $$Return_s$$ by
        the volatility of its own period filters out the volatility clusters and leaves the standardized residuals
        $$z_s$$:

        - z_s = (Return_s - Mu) / Volatility_s

        It then averages the residuals at or below their empirical quantile at the tail probability $$alpha$$ (0.05 for
        the 95% confidence level), with the indicator $$I_s$$ marking those residuals:

        - I_s = 1 if z_s <= Quantile(z, alpha)
        - I_s = 0 if z_s > Quantile(z, alpha)
        - ES_z = sum(s=1..n, I_s * z_s) / sum(s=1..n, I_s)

        The CVaR scales that average back up with the volatility forecast of the model for the next period,
        $$Volatility_{t+1}$$:

        - Filtered Historical CVaR = Mu + Volatility_{t+1} * ES_z

        The tail is that of the history, with its skewness and fat tails, scaled to today's volatility: it keeps the
        strength of the Historical CVaR, no assumed distribution, and adds the GARCH CVaR's response to the current
        market.

        For more information, see the following sources:

        - Conditional Value at Risk: Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). "Coherent Measures
        of Risk." Mathematical Finance, 9(3), 203-228.
        - Historical CVaR: Acerbi, C. and Tasche, D. (2002). "On the Coherence of Expected Shortfall." Journal of
        Banking & Finance, 26(7), 1487-1503.
        - Historical CVaR: Rockafellar, R.T. and Uryasev, S. (2000). "Optimization of Conditional Value-at-Risk."
        Journal of Risk, 2(3), 21-41.
        - Conditional Value at Risk: Basel Committee on Banking Supervision (2019). "Minimum capital requirements
        for market risk."
        - Weighted CVaR: Acerbi, C. (2002). "Spectral Measures of Risk: A Coherent Representation of Subjective Risk
        Aversion." Journal of Banking & Finance, 26(7), 1505-1518.
        - Weighted CVaR: Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework."
        SSRN Electronic Journal.
        - Cornish-Fisher CVaR: Boudt, K., Peterson, B.G. and Croux, C. (2008). "Estimation and decomposition of
        downside risk for portfolios with non-normal returns." Journal of Risk, 11(2), 79-103.
        - Cornish-Fisher CVaR: Cornish, E.A. and Fisher, R.A. (1938). "Moments and Cumulants in the Specification of
        Distributions." Revue de l'Institut International de Statistique, 5(4), 307-320.
        - Cornish-Fisher CVaR: Maillard, D. (2012). "A User's Guide to the Cornish Fisher Expansion." SSRN Working
        Paper 1997178.
        - EVT CVaR, GARCH CVaR: McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for
        Heteroscedastic Financial Time Series: An Extreme Value Approach." Journal of Empirical Finance, 7(3-4),
        271-300.
        - Kernel CVaR: Scaillet, O. (2004). "Nonparametric Estimation and Sensitivity Analysis of Expected
        Shortfall." Mathematical Finance, 14(1), 115-129.
        - Kernel CVaR: Silverman, B.W. (1986). "Density Estimation for Statistics and Data Analysis." Chapman and
        Hall.
        - Filtered Historical CVaR: Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). "VaR without
        Correlations for Portfolios of Derivative Securities." Journal of Futures Markets, 19(5), 583-602.

        Also known as:
        - Historical CVaR: CVaR, conditional value at risk, expected shortfall, ES, expected tail loss, ETL, average
        value at risk, AVaR, historical simulation CVaR
        - Gaussian CVaR: parametric CVaR, variance-covariance CVaR, normal CVaR, Gaussian expected shortfall
        - Cornish-Fisher CVaR: modified CVaR, modified expected shortfall, mES, CF CVaR
        - Student-T CVaR: Student-t CVaR, t CVaR, Student-t expected shortfall
        - Laplace CVaR: double exponential CVaR, Laplace expected shortfall
        - Logistic CVaR: logistic expected shortfall
        - EVT CVaR: extreme value CVaR, peaks over threshold CVaR, POT CVaR, GPD expected shortfall
        - Kernel CVaR: kernel density CVaR, kernel expected shortfall, smoothed historical CVaR
        - GARCH CVaR: GARCH expected shortfall, conditional expected shortfall, volatility-adjusted CVaR
        - Filtered Historical CVaR: filtered historical simulation CVaR, FHS expected shortfall
        - Weighted CVaR: WCVaR

        Referenced against:
        - scipy, gaussian_kde (Kernel CVaR): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html
        - PerformanceAnalytics (R), ES (Cornish-Fisher CVaR): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/PortfolioRisk.R#L156

        Shares similar logic:
        - PerformanceAnalytics (R), ES (Historical CVaR, Gaussian CVaR): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ES.R#L245
        - empyrical, conditional_value_at_risk (Historical CVaR): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2115
        - quantstats, conditional_value_at_risk (Historical CVaR): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2086
        - Riskfolio-Lib, CVaR_Hist (Historical CVaR): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.CVaR_Hist
        - skfolio, cvar (Historical CVaR): https://skfolio.org/generated/skfolio.measures.cvar.html
        - empyrical, gpd_risk_estimates (EVT CVaR): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1675
        - Riskfolio-Lib, owa_wcvar (Weighted CVaR): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#OwaWeights.owa_wcvar

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float | list[float], optional): The tail probability for the CVaR calculation (e.g., 0.05 for
            the 95% confidence level), or a list of them for the Weighted CVaR. Defaults to 0.05.
            within_period (bool, optional): Whether to calculate CVaR within the specified period or for the entire
            period. Thus whether to look at the CVaR within a specific year (if period = 'yearly') or look at the entirety
            of all years. Defaults to False. Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, CVaR is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period` (e.g. a rolling 60-day CVaR). Only available for the historic, GARCH and filtered
            historic methods (the number of returns of every fit, at least 100); see `get_acerbi_szekely_test` for a rolling, out-of-sample CVaR path under the
            other parametric distributions. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the CVaR values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The estimator of the CVaR, a distribution or a model. Options are: "historic"
            (Historical CVaR, the empirical tail average), "gaussian" (Gaussian CVaR, a normal distribution),
            "cornish-fisher" (Cornish-Fisher CVaR, the Cornish-Fisher expansion), "studentt" (Student-T CVaR, a
            Student-T distribution), "laplace" (Laplace CVaR, a Laplace distribution), "logistic" (Logistic CVaR, a
            logistic distribution), "evt" (EVT CVaR, Extreme Value Theory), "kernel" (Kernel CVaR, a Gaussian kernel
            density), "garch" (GARCH CVaR, a GARCH-family model), "filtered_historic" (Filtered Historical CVaR,
            filtered historical simulation). Defaults to "historic". "garch" and
            "filtered_historic" fit a GARCH-family model per ticker (and per period with `within_period`), see
            `get_value_at_risk`.
            threshold_percentile (float, optional): Only used with the "evt" method. The percentile
            of losses above which the Generalized Pareto Distribution is fitted; `alpha` can be at most
            the share of the losses above the threshold (about 1 - `threshold_percentile`), and a larger
            `alpha` raises an InvalidArgumentError. At alpha = 1 - `threshold_percentile` the EVT VaR is
            the threshold itself, the historic VaR, so alpha is taken below it. The fit needs at least 10
            losses above the threshold (about 100 returns at 0.90); a period with fewer is NaN, with a
            logged warning. Defaults to 0.90.
            alpha_weights (list[float] | None, optional): The weight of the CVaR at each tail probability in `alpha`,
            non-negative and summing to 1. Defaults to None, which weighs every tail probability equally.
            refit_every (int, optional): Only used with the GARCH and filtered historic methods and `rolling`.
            The number of returns between two fits. Defaults to 21.
            garch_method (str, optional): Only used with the GARCH and filtered historic methods. The variance
            model of `get_garch`.
            Options are: "garch" (GARCH), "gjr" (GJR-GARCH), "egarch"
            (EGARCH), "igarch" (IGARCH), "aparch" (APARCH), "tgarch" (threshold GARCH), "ngarch" (nonlinear GARCH),
            "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH), "component" (component GARCH),
            "figarch" (FIGARCH). Defaults to "garch".
            garch_distribution (str, optional): Only used with the GARCH and filtered historic methods. The
            innovation distribution.
            Options are: "normal" (normal), "t" (Student-t), "skewt" (Hansen's skewed
            Student-t), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t), "ged" (generalized error
            distribution), "johnson_su" (Johnson's SU). Defaults to "normal".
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
            pd.Series: CVaR values with time as the index.

        Notes:
        - With a list of tail probabilities in `alpha`, the result is the Weighted CVaR with the weights
        `alpha_weights` (equal weights by default); each CVaR in it uses the chosen `method`.
        - The Student-T CVaR is NaN for $$v <= 1$$, the Laplace CVaR for an `alpha` above 0.5 and the EVT CVaR for a
        shape $$xi >= 1$$, each with a logged warning. The EVT threshold is `threshold_percentile`.
        - At an `alpha` of 1 - `threshold_percentile` the EVT VaR is the threshold itself, the historic VaR, so alpha is
        taken below it: the default threshold of 0.90 fits the worst 10% of the losses, as McNeil and Frey (2000) do.
        - PerformanceAnalytics' modified ES computes the Cornish-Fisher CVaR with the moment estimators (the
        standard deviation with n in the denominator, skewness and kurtosis from the population moments), where the
        Toolkit uses the sample standard deviation and the bias-corrected skewness and excess kurtosis of the
        Cornish-Fisher VaR; the two agree as the sample grows.
        - The GARCH and filtered historical CVaR use the model `garch_method` with innovations `garch_distribution`
        and a constant mean; with `rolling` the model is refitted every `refit_every` returns, as for the GARCH Value
        at Risk (McNeil and Frey 2000). For the filtered historical CVaR the distribution
        only serves the fit.
        - Riskfolio-Lib's Weighted CVaR applies the ordered weighted average weights of its CVaR, the exact
        tail average of Rockafellar and Uryasev (2002) that counts the return at the boundary with a fraction,
        where the historic CVaR here averages the returns up to the interpolated quantile; the weighted sum is
        the same, so the two differ by the difference of the CVaR estimators. Riskfolio-Lib reports the loss
        as a positive number, the Toolkit as a return.
        - The kernel CVaR equals the mean below the quantile of scipy's `gaussian_kde` with Silverman's
        bandwidth. PerformanceAnalytics' kernel ES is defined for the component
        Expected Shortfall of a portfolio only.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "COP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_conditional_value_at_risk()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | XOM       | -0.0359 |
        | CVX       | -0.0383 |
        | COP       | -0.0532 |
        | Benchmark | -0.0275 |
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

        if rolling and method not in ("historic", "garch", "filtered_historic"):
            raise InvalidArgumentError(
                "The rolling parameter is only available for method='historic', method='garch' "
                "and method='filtered_historic'. Use get_acerbi_szekely_test to obtain a rolling, "
                "out-of-sample CVaR path under one of the other parametric distributions instead."
            )

        estimators = {
            "historic": cvar_model.get_cvar_historic,
            "gaussian": cvar_model.get_cvar_gaussian,
            "studentt": cvar_model.get_cvar_studentt,
            "laplace": cvar_model.get_cvar_laplace,
            "logistic": cvar_model.get_cvar_logistic,
            "cornish-fisher": cvar_model.get_cvar_cornish_fisher,
            "evt": functools.partial(
                cvar_model.get_cvar_evt, threshold_percentile=threshold_percentile
            ),
            "kernel": cvar_model.get_cvar_kernel,
            "garch": functools.partial(
                cvar_model.get_cvar_garch,
                window_size=rolling,
                refit_every=refit_every,
                method=garch_method,
                distribution=garch_distribution,
            ),
            "filtered_historic": functools.partial(
                cvar_model.get_cvar_garch,
                window_size=rolling,
                refit_every=refit_every,
                method=garch_method,
                distribution=garch_distribution,
                filtered=True,
            ),
        }

        check_option("method", method, list(estimators))
        _check_garch_options(garch_method, garch_distribution)

        alphas = alpha if isinstance(alpha, list | tuple) else [alpha]
        for tail in alphas:
            validate_alpha(tail)

        if rolling:
            returns = self._historical_data[period]["Return"]
            conditional_values_at_risk = [
                (
                    estimators[method](returns, tail)
                    if method in ("garch", "filtered_historic")
                    else cvar_model.get_cvar_historic(returns, tail, window=rolling)
                )
                for tail in alphas
            ]
        else:
            returns = self._get_returns(period, within_period)
            conditional_values_at_risk = [
                estimators[method](returns, tail) for tail in alphas
            ]

        conditional_value_at_risk = (
            conditional_values_at_risk[0]
            if not isinstance(alpha, list | tuple) and alpha_weights is None
            else cvar_model.get_weighted_cvar(
                conditional_values_at_risk,
                (
                    alpha_weights
                    if alpha_weights is not None
                    else [1 / len(alphas)] * len(alphas)
                ),
            )
        )

        if rolling or within_period:
            conditional_value_at_risk = conditional_value_at_risk.loc[
                self._start_date : self._end_date
            ]

        return finalize_dataset(
            dataset=conditional_value_at_risk,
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
    def get_generalized_pareto_fit(
        self,
        period: str | None = None,
        threshold_percentile: float = 0.90,
        threshold: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Generalized Pareto Distribution to the losses above a threshold (Peak-over-Threshold): how heavy
        the tail of each asset's losses is, with the shape and scale behind the Extreme Value Theory VaR.

        The Generalized Pareto Distribution (GPD) describes the losses above a high threshold. By the
        Pickands-Balkema-de Haan theorem, these losses follow a GPD for a wide class of return distributions, which is
        the basis of the Peak-over-Threshold method of Extreme Value Theory. The shape $$xi$$ says how heavy the tail is:
        above 0 a power-law tail (as Student-t returns, with tail index $$1 / xi$$), 0 an exponential tail (as normal
        returns) and below 0 a tail with a finite end point.

        The formula for the Generalized Pareto fit is as follows:

        - Loss_i = -Return_i
        - y_i = Loss_i - u
        - ln(f(y)) = -ln(beta) - (1 + 1 / xi) * ln(1 + xi * y / beta)
        - Shape Standard Error = (1 + xi) / sqrt(N_u)
        - Scale Standard Error = beta * sqrt(2 * (1 + xi) / N_u)
        - Exceedance Probability = N_u / n

        Where $$Return_i$$ are the returns of the asset, u the threshold, $$y_i$$ the excesses of every $$Loss_i > u$$, f
        the density of the GPD, $$N_u$$ the number of losses above u and n the number of returns. The shape $$xi$$ and the
        scale beta maximize the sum of $$ln(f(y_i))$$: the Maximum Likelihood fit maximizes the profile likelihood in
        $$theta = xi / beta$$ (Grimshaw 1993), and the standard errors are the asymptotic ones of Smith (1987), which hold
        for $$xi > -0.5$$ (NaN below).

        The fitted shape and scale give the Extreme Value Theory VaR and CVaR. The EVT VaR at a tail probability alpha is
        $$u + (beta / xi) * ((alpha / p)^(-xi) - 1)$$ as a loss, with p the Exceedance Probability and the exponential
        limit $$u - beta * ln(alpha / p)$$ at $$xi = 0$$. A shape of 1 or more means the tail has no mean, so the EVT CVaR
        is NaN. The fit depends on the threshold, and the Mean Excess Function helps to choose one.

        For more information about the method, see the following sources:

        - Smith, R.L. (1987). "Estimating Tails of Probability Distributions." The Annals of Statistics,
        15(3), 1174-1207.
        - Grimshaw, S.D. (1993). "Computing Maximum Likelihood Estimates for the Generalized Pareto
        Distribution." Technometrics, 35(2), 185-191.
        - McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for Heteroscedastic
        Financial Time Series: An Extreme Value Approach." Journal of Empirical Finance, 7(3-4), 271-300.
        - McNeil, A.J., Frey, R. and Embrechts, P. (2015). "Quantitative Risk Management: Concepts,
        Techniques and Tools." Revised Edition, Princeton University Press, Section 5.2.

        Also known as: GPD fit, peaks over threshold, POT, extreme value theory tail fit.

        Referenced against:
        - scipy, genpareto: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            threshold_percentile (float, optional): The percentile of losses above which the GPD is fitted
            (e.g. 0.90 fits the GPD on the worst 10% of losses). Defaults to 0.90.
            threshold (float | None, optional): A loss threshold as a positive decimal (0.03 fits the GPD to
            the losses beyond 3%), which replaces `threshold_percentile`. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The threshold, the number of exceedances, the exceedance probability, the shape,
            the scale and their standard errors, per asset. The fit needs at least 10 losses above the
            threshold; with fewer the shape, scale and standard errors are NaN.

        Notes:
        - scipy's genpareto.fit with the location fixed at 0 maximizes the same likelihood with a Nelder-Mead
        search; the estimates agree to about four significant digits and its log-likelihood is never higher.
        - The threshold u is the `threshold_percentile` percentile of the losses (linear interpolation) or the given
        threshold.
        - Related measures: `get_value_at_risk`, `get_conditional_value_at_risk`, `get_mean_excess_function`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "^GSPC", "GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_generalized_pareto_fit()
        ```

        Which returns:

        |                        |   BTCUSD |    ^GSPC |    GCUSD |   Benchmark |
        |:-----------------------|---------:|---------:|---------:|------------:|
        | Threshold              |   0.0315 |   0.0116 |   0.0113 |      0.0118 |
        | Exceedances            | 183      | 126      | 130      |    126      |
        | Exceedance Probability |   0.1003 |   0.1005 |   0.1    |      0.1005 |
        | Shape (xi)             |   0.0296 |   0.0425 |   0.0318 |      0.0893 |
        | Scale (beta)           |   0.022  |   0.0074 |   0.0071 |      0.0069 |
        | Shape Standard Error   |   0.0761 |   0.0929 |   0.0905 |      0.097  |
        | Scale Standard Error   |   0.0023 |   0.001  |   0.0009 |      0.0009 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if not 0 < threshold_percentile < 1:
            raise InvalidArgumentError(
                f"threshold_percentile must lie between 0 and 1, received {threshold_percentile}. "
                "Use 0.90 to fit the worst 10% of losses."
            )
        if threshold is not None and threshold < 0:
            raise InvalidArgumentError(
                f"threshold is a loss as a positive decimal, received {threshold}. Use 0.03 for losses "
                "beyond 3%."
            )

        returns = self._get_returns(period, within_period=False)

        result = var_model.get_generalized_pareto_fit(
            returns, threshold_percentile, threshold
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_mean_excess_function(
        self,
        period: str | None = None,
        quantiles: list[float] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Mean Excess Function of the losses: the average amount by which the losses exceed a
        range of thresholds, the plot used to choose the threshold of a Generalized Pareto fit.

        The Mean Excess Function gives, for a range of thresholds, the average amount by which the losses exceed each
        threshold. Its plot helps to choose the threshold of a Generalized Pareto fit: above a threshold
        where the losses follow a Generalized Pareto Distribution, the mean excess is a straight line in the threshold
        with slope $$xi / (1 - xi)$$, rising for a heavy (power-law) tail, flat for an exponential tail and falling for a
        tail with an end point.

        The formula for the Mean Excess Function is as follows:

        - Loss_i = -Return_i
        - e(u) = sum(i=1..n, max(Loss_i - u, 0)) / N_u

        Where $$Return_i$$ are the n returns, u the threshold and $$N_u$$ the number of losses above u, so $$e(u)$$ is the
        average excess of those losses.

        A good threshold for the Generalized Pareto fit and the Extreme Value Theory VaR is the lowest one above which the
        line is close to straight; the last points rest on a handful of losses and are noisy.

        For more information about the method, see the following sources:

        - Davison, A.C. and Smith, R.L. (1990). "Models for Exceedances over High Thresholds." Journal of
        the Royal Statistical Society, Series B, 52(3), 393-442.
        - McNeil, A.J., Frey, R. and Embrechts, P. (2015). "Quantitative Risk Management: Concepts,
        Techniques and Tools." Revised Edition, Princeton University Press, Section 5.2.

        Also known as: mean excess plot, mean residual life plot, ME plot.

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            quantiles (list[float] | None, optional): The quantiles of the losses to use as thresholds, each
            between 0 and 1. Defaults to None, which uses 0.80, 0.81, ..., 0.99.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The threshold, the mean excess and the number of exceedances for each quantile,
            with a top-level column per asset.

        Notes:
        - The thresholds u are the quantiles of each asset's losses at each of the given quantiles (linear
        interpolation).
        - Related measures: `get_generalized_pareto_fit`, `get_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_mean_excess_function(quantiles=[0.9, 0.95, 0.975, 0.99], show_columns="Mean Excess")
        ```

        Which returns:

        |   Quantile |   BTCUSD |   ^GSPC |   Benchmark |
        |-----------:|---------:|--------:|------------:|
        |      0.9   |   0.0227 |  0.0078 |      0.0076 |
        |      0.95  |   0.0227 |  0.0083 |      0.0082 |
        |      0.975 |   0.0243 |  0.0091 |      0.0093 |
        |      0.99  |   0.0252 |  0.0086 |      0.0095 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        if quantiles is not None and not all(
            0 < quantile < 1 for quantile in quantiles
        ):
            raise InvalidArgumentError(
                f"quantiles must each lie between 0 and 1, received {quantiles}. Use for example "
                "[0.9, 0.95, 0.99]."
            )

        returns = self._get_returns(period, within_period=False)

        result = var_model.get_mean_excess_function(returns, quantiles)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_entropic_value_at_risk(
        self,
        period: str | None = None,
        alpha: float = 0.05,
        within_period: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: str = "gaussian",
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Entropic Value at Risk (EVaR) of an investment portfolio or asset's returns: an upper bound
        on the VaR and CVaR from the Chernoff inequality, the most conservative of the three.

        The Entropic Value at Risk (EVaR) of Ahmadi-Javid (2012) is an upper bound on the Value at Risk (VaR) and the
        Conditional Value at Risk (CVaR) at the same confidence level, obtained from the Chernoff inequality. It is the
        most conservative of the three and, like the CVaR, a coherent risk measure.

        The EVaR can assume normally distributed returns, for which the Chernoff bound has a closed form.

        The formula for the Entropic Value at Risk with normally distributed returns is as follows:

        - EVaR = Mean - Std * sqrt(-2 * ln(alpha))

        Where Mean is the average return, Std the sample standard deviation (with $$n - 1$$ in the denominator) and
        alpha the tail probability (0.05 for the 95% confidence level). It is an upper bound of the gaussian VaR and
        CVaR at the same confidence level.

        A more negative Gaussian EVaR means a larger loss at the chosen alpha, and it is the most conservative of the
        three measures at that alpha, so it sits at or below the Gaussian CVaR and VaR. The gap to the Gaussian CVaR is
        slack in the Chernoff bound rather than extra risk in the returns, so compare it with the Historic EVaR over the
        same window as well. Since it uses only the mean and the standard deviation of the returns, it does not reflect
        their skewness or fat tails, and at high confidence levels it can be less severe than the historical CVaR of an
        asset with heavy tails.

        The Historic Entropic Value at Risk uses the empirical moment generating function of the returns instead of the
        normal distribution, so it reflects their skewness and fat tails.

        The formula for the Historic Entropic Value at Risk is as follows:

        - EVaR = -min(z * ln(mean(exp(-Return_i / z)) / alpha))

        Where the minimum (the infimum) runs over $$z > 0$$, the risk aversion of the entropic risk measure, and the mean
        runs over the n returns. It always lies between the historical CVaR and the worst return: when the worst return
        holds a share of the returns of at least alpha (for instance fewer than 20 returns at an alpha of 0.05), the EVaR
        is that worst return.

        A more negative Historic EVaR means a larger loss at the chosen alpha. It sits between the historic CVaR and the
        worst return of the window, so it is further below zero than the historic CVaR. A figure equal to the worst
        return says the window is too short to resolve the tail at that alpha.

        For more information about the method, see the following sources:

        - Ahmadi-Javid, A. (2012). "Entropic Value-at-Risk: A New Coherent Risk Measure." Journal of
        Optimization Theory and Applications, 155(3), 1105-1123.

        Also known as: EVaR, entropic VaR.

        Referenced against:
        - skfolio, evar (Historic Entropic Value at Risk): https://skfolio.org/generated/skfolio.measures.evar.html
        - Riskfolio-Lib, EVaR_Hist (Historic Entropic Value at Risk): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.EVaR_Hist

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float, optional): The tail probability for the EVaR calculation (e.g., 0.05 for the 95%
            confidence level). Defaults to 0.05.
            within_period (bool, optional): Whether to calculate EVaR within the specified period or for the entire
            period. Thus whether to look at the EVaR within a specific year (if period = 'yearly') or look at the entirety
            of all years. Defaults to False. Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the CVaR values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The estimator of the EVaR. Options are: "gaussian" (Entropic Value at Risk, the
            closed form of normally distributed returns) or "historic" (Historic Entropic Value at Risk, the empirical
            moment generating function of the returns). Defaults
            to "gaussian".
            rolling (int, optional): The rolling window size to use for the calculation. If set, EVaR is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period`. At least 2. Defaults to None.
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
            pd.Series: EVaR values with time as the index.

        Notes:
        - The historic EVaR agrees with Riskfolio-Lib's `EVaR_Hist` and skfolio's evar, which report the loss as a
        positive number; the Toolkit keeps the sign of a return, as for the VaR and CVaR.
        - The gaussian method is the default. The historic bound is minimized over z numerically (on the logarithm
        of $$1 / z$$, with scipy's brentq).
        - Related measures: `get_entropic_risk_measure`, `get_entropic_drawdown_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CLUSD", "NGUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_entropic_value_at_risk(period="yearly", within_period=True)
        ```

        Which returns:

        |      |   CLUSD |   NGUSD |   Benchmark |
        |:-----|--------:|--------:|------------:|
        | 2021 | -0.052  | -0.0837 |     -0.0188 |
        | 2022 | -0.0736 | -0.1505 |     -0.0381 |
        | 2023 | -0.0513 | -0.1016 |     -0.0192 |
        | 2024 | -0.0434 | -0.115  |     -0.0185 |
        | 2025 | -0.0471 | -0.1005 |     -0.0293 |
        """
        period = period if period else "daily"

        check_option("method", method, ["gaussian", "historic"])
        validate_alpha(alpha)

        returns = self._get_measure_returns(period, within_period, rolling, growth)

        entropic_value_at_risk = (
            evar_model.get_evar_historic(returns, alpha, window_size=rolling)
            if method == "historic"
            else evar_model.get_evar_gaussian(returns, alpha, window_size=rolling)
        )

        return self._finalize_measure(
            entropic_value_at_risk,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_entropic_risk_measure(
        self,
        period: str | None = None,
        risk_aversion: float = 1.0,
        alpha: float = 0.05,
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
        Calculate the Entropic Risk Measure (ERM) of an investment portfolio or asset's returns at a given
        risk aversion: the entropic bound on the tail loss of an investor with that risk aversion.

        The Entropic Risk Measure (ERM) is the certainty equivalent loss of an investor with exponential utility and risk
        aversion z, shifted by the confidence level: by the Chernoff inequality the loss exceeds it with a probability of
        at most alpha, whatever the risk aversion. The Entropic Value at Risk is its smallest value over z, so the ERM at
        any risk aversion is at least as severe as the historic EVaR, and equal to it at the z that minimizes it.

        The formula for the Entropic Risk Measure is as follows:

        - ERM = -z * ln(mean(exp(-Return_i / z)) / alpha)

        Where z is the risk aversion, $$alpha$$ the tail probability and the mean runs over the returns $$Return_i$$.

        A z close to the size of the returns (about 0.01 for daily returns) gives a value near the EVaR; a large z gives
        a value dominated by $$z * ln(1 / alpha)$$.

        For more information, see the following sources:

        - Föllmer, H. and Schied, A. (2002). "Convex Measures of Risk and Trading Constraints." Finance and
        Stochastics, 6(4), 429-447.
        - Ahmadi-Javid, A. (2012). "Entropic Value-at-Risk: A New Coherent Risk Measure." Journal of
        Optimization Theory and Applications, 155(3), 1105-1123.

        Also known as: ERM, entropic risk, exponential utility risk measure.

        Referenced against:
        - skfolio, entropic_risk_measure: https://skfolio.org/generated/skfolio.measures.entropic_risk_measure.html
        - Riskfolio-Lib, Entropic_RM: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Entropic_RM

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            risk_aversion (float, optional): The risk aversion z, larger than 0, in the units of the returns.
                Defaults to 1, the default of Riskfolio-Lib and skfolio.
            alpha (float, optional): The tail probability (e.g., 0.05 for the 95% confidence level).
                Defaults to 0.05.
            within_period (bool, optional): Whether to calculate the ERM within the specified period or for the
            entire period. Thus whether to look at the ERM within a specific year (if period = 'yearly') or look at
            the entirety of all years. Defaults to False. Note that this requires intraday data when period =
            'daily', since a single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the ERM is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ERM values over time. Defaults to False.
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
            pd.Series | pd.DataFrame: ERM values, per ticker, or per period (or date) and ticker.

        Notes:
        - Equals Riskfolio-Lib's `Entropic_RM` and skfolio's `entropic_risk_measure`, which report the loss as a
        positive number; the Toolkit keeps the sign of a return. The exponential average is taken in log
        space (logsumexp), so a small risk aversion does not overflow.
        - The result is a return, negative for a loss, as the VaR, CVaR and EVaR of the Toolkit are.
        - The default risk aversion is 1 with an alpha of 0.05, the defaults of Riskfolio-Lib and skfolio. The risk
        aversion z is in the units of the returns: for decimal daily returns, which move about 0.01 to 0.02 a day, a z
        of 1 makes $$exp(-Return_i / z)$$ almost 1 for every return, so the ERM is close to $$Mean + z * ln(alpha)$$,
        about $$-ln(20) = -3.0$$ for every ticker at an alpha of 0.05, and says little about the tail. Pass a z of the
        order of the standard deviation of the returns (0.01 for daily returns, a multiple of it for weekly or monthly
        ones) to measure the tail, or use `get_entropic_value_at_risk`, which picks the z with the smallest bound.
        - Related measures: `get_entropic_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GLD", "SLV", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_entropic_risk_measure(period="yearly", within_period=True, risk_aversion=0.01)
        ```

        Which returns:

        |      |     GLD |     SLV |     USO |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 | -0.0349 | -0.0614 | -0.0871 |     -0.0326 |
        | 2022 | -0.0345 | -0.0434 | -0.0922 |     -0.0423 |
        | 2023 | -0.0329 | -0.0438 | -0.0502 |     -0.0323 |
        | 2024 | -0.0346 | -0.0496 | -0.0448 |     -0.0329 |
        | 2025 | -0.0444 | -0.0638 | -0.0612 |     -0.0429 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        entropic_risk_measure = evar_model.get_entropic_risk_measure(
            returns, risk_aversion=risk_aversion, alpha=alpha, window_size=rolling
        )

        return self._finalize_measure(
            entropic_risk_measure,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_higher_moment_coherent_risk(
        self,
        period: str | None = None,
        order: float = 2,
        alpha: float = 0.05,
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
        Calculate the Higher Moment Coherent Risk (HMCR) of an investment portfolio or asset's returns: a tail
        loss like the CVaR that weighs the deepest losses more, by default the Coherent Second Moment (CSM).

        The Higher Moment Coherent Risk (HMCR) of Krokhmal (2007) is a tail loss like the Conditional Value at Risk that
        weighs the deepest losses more. The CVaR averages the losses beyond a threshold, so a loss twice as deep counts
        twice. The HMCR measures those losses with a higher moment instead: of order 2, the Coherent Second Moment (CSM),
        it takes the root mean square of the losses beyond the threshold, so a loss twice as deep counts four times
        inside the square, and the measure reacts more to fat tails than the CVaR does.

        It stays a coherent risk measure: it scales with the position, shifts with cash, rewards diversification and
        rises with the losses, which makes it a portfolio objective (the minimum CSM portfolio) that the variance and the
        VaR are not.

        The formula for the Higher Moment Coherent Risk is as follows:

        - Loss = -Return
        - HMCR = min(zeta + (1 / alpha) * mean(max(Loss - zeta, 0)^`order`)^(1 / `order`))

        Where $$alpha$$ is the tail probability, order the moment, the minimum runs over $$zeta$$, a threshold, and the
        mean runs over the n returns. With an order of 1 it is the CVaR in the minimization form of Rockafellar and
        Uryasev (2002).

        A higher order weighs the deepest losses more, so the HMCR rises with the order towards the worst return.

        For more information, see the following sources:

        - Krokhmal, P.A. (2007). "Higher Moment Coherent Risk Measures." Quantitative Finance, 7(4), 373-387.
        - Rockafellar, R.T. and Uryasev, S. (2002). "Conditional Value-at-Risk for General Loss
        Distributions." Journal of Banking & Finance, 26(7), 1443-1471.

        Also known as: HMCR, Coherent Second Moment, CSM, higher moment risk, second moment coherent risk.

        Shares similar logic:
        - PortfolioAnalytics (R), extract_risk: https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/extractrisk.R#L22

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            order (float, optional): The order p of the moment, at least 1. Defaults to 2.
            alpha (float, optional): The tail probability (e.g., 0.05 for the 95% confidence level).
                Defaults to 0.05.
            within_period (bool, optional): Whether to calculate the HMCR within the specified period or for the
            entire period. Thus whether to look at the HMCR within a specific year (if period = 'yearly') or look at
            the entirety of all years. Defaults to False. Note that this requires intraday data when period =
            'daily', since a single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the HMCR is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the HMCR values over time. Defaults to False.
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
            pd.Series | pd.DataFrame: HMCR values, per ticker, or per period (or date) and ticker.

        Notes:
        - The HMCR of order 1 is the exact tail average of Rockafellar and Uryasev (2002), which counts the
        return at the boundary with a fraction; `get_conditional_value_at_risk` averages the returns up to the
        interpolated quantile, so the two differ slightly.
        - The objective follows Krokhmal (2007), with the moment as a mean over the n returns. PortfolioAnalytics'
        CSM objective takes the Euclidean norm of the excess losses without the factor $$1 / sqrt(n)$$, which makes it
        grow with the length of the sample until it equals the worst loss; the Toolkit keeps the mean, so the
        measure does not depend on the number of returns.
        - With n returns the minimum lies at the worst loss whenever n^(-1 / order) >= alpha, the tail then
        holding less than one return's worth of the moment (for an order of 1, $$n <= 1 / alpha$$). For an order of 2
        and an alpha of 0.05 that is any sample of 400 returns or fewer, so within a year of daily returns the CSM is the
        worst day; use the whole history, a rolling window above 400 returns or a larger alpha.
        - The minimum is found by bisection on the derivative, which the convexity of the objective makes increasing.
        - The result is a return, negative for a loss, as the VaR, CVaR and EVaR of the Toolkit are.
        - The default order is 2 with an alpha of 0.05.
        - Related measures: `get_conditional_value_at_risk`, `get_expected_quadratic_shortfall`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GLD", "SLV", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_higher_moment_coherent_risk()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | GLD       | -0.0511 |
        | SLV       | -0.0798 |
        | USO       | -0.107  |
        | Benchmark | -0.052  |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        higher_moment_coherent_risk = cvar_model.get_higher_moment_coherent_risk(
            returns, order=order, alpha=alpha, window_size=rolling
        )

        return self._finalize_measure(
            higher_moment_coherent_risk,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_expected_quadratic_shortfall(
        self,
        period: str | None = None,
        alpha: float = 0.05,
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
        Calculate the Expected Quadratic Shortfall (EQS) of an investment portfolio or asset's returns: the
        average squared loss in the worst $$alpha$$ share of the periods.

        The Expected Quadratic Shortfall (EQS) is the average squared loss in the worst $$alpha$$ share of the periods.
        Where the Conditional Value at Risk averages the worst $$alpha$$ share of the returns, the EQS averages the worst
        alpha share of the squared losses, so a loss twice as deep counts four times. It is the semi-variance restricted
        to the tail: gains and small losses do not count.

        The EQS is convex and rises with the losses, which makes it a portfolio objective that a linear program can
        minimize, but it is not a coherent risk measure: it is in squared returns, so doubling the position quadruples
        it, and adding cash does not lower it by that amount. The Coherent Second Moment of the Higher Moment Coherent
        Risk is a coherent measure that weighs the tail by its second moment.

        The formula for the Expected Quadratic Shortfall is as follows:

        - Squared Loss_i = max(-Return_i, 0)^2
        - EQS = min(zeta + sum(i=1..n, max(Squared Loss_i - zeta, 0)) / (n * alpha))

        Where $$Return_i$$ are the n returns, $$alpha$$ the tail probability and the minimum runs over the threshold
        $$zeta$$. The minimum is the average of the $$n * alpha$$ largest squared losses, the squared loss at the boundary
        counted with the fraction of it inside the tail (the Conditional Value at Risk of Rockafellar and Uryasev (2002)
        applied to the squared losses).

        A higher EQS means deeper losses in the tail, but it is in squared returns, so the number to read is its square
        root: the size of a typical tail loss on the scale of the returns. Compare that root with the Conditional Value
        at Risk of the same asset at the same alpha. The root equals the CVaR when the tail losses are of similar size
        and sits above it when a few tail losses are much deeper than the rest, since squaring gives them more weight.

        For more information, see the following sources:

        - Rockafellar, R.T. and Uryasev, S. (2002). "Conditional Value-at-Risk for General Loss
        Distributions." Journal of Banking & Finance, 26(7), 1443-1471.

        Also known as: EQS, expected squared shortfall, tail semi-variance.

        Shares similar logic:
        - PortfolioAnalytics (R), extract_risk: https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/extractrisk.R#L22

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float, optional): The tail probability (e.g., 0.05 for the 95% confidence level).
                Defaults to 0.05.
            within_period (bool, optional): Whether to calculate the EQS within the specified period or for the
            entire period. Thus whether to look at the EQS within a specific year (if period = 'yearly') or look at
            the entirety of all years. Defaults to False. Note that this requires intraday data when period =
            'daily', since a single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the EQS is
            calculated over a rolling window of this many periods across the full return history instead
            of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the EQS values over time. Defaults to False.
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
            pd.Series | pd.DataFrame: EQS values, per ticker, or per period (or date) and ticker.

        Notes:
        - The values are small for daily returns (a tail of 3% losses gives about 0.0009), so set `rounding`
        to 6 or more decimals, or take the square root.
        - PortfolioAnalytics' EQS objective squares the positive part of the portfolio returns, the gains, while
        its ES and CSM objectives next to it work on the losses; the Toolkit squares the losses.
        - The result is positive, in squared returns. The default alpha is 0.05.
        - Related measures: `get_higher_moment_coherent_risk`, `get_conditional_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GLD", "SLV", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_expected_quadratic_shortfall(period="yearly", within_period=True, rounding=6)
        ```

        Which returns:

        |      |      GLD |      SLV |      USO |   Benchmark |
        |:-----|---------:|---------:|---------:|------------:|
        | 2021 | 0.000533 | 0.00192  | 0.002941 |    0.000356 |
        | 2022 | 0.000397 | 0.00117  | 0.004368 |    0.001163 |
        | 2023 | 0.000303 | 0.001332 | 0.00198  |    0.000252 |
        | 2024 | 0.00053  | 0.001643 | 0.001455 |    0.000389 |
        | 2025 | 0.000904 | 0.002514 | 0.002213 |    0.000961 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        expected_quadratic_shortfall = cvar_model.get_expected_quadratic_shortfall(
            returns, alpha=alpha, window_size=rolling
        )

        return self._finalize_measure(
            expected_quadratic_shortfall,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    def _get_portfolio_weights(
        self, returns: pd.DataFrame, weights: dict[str, float] | pd.Series | None
    ) -> pd.Series:
        if weights is None:
            constituent_tickers = [
                ticker
                for ticker in returns.columns
                if ticker not in ("Portfolio", "Benchmark")
            ]
            if not constituent_tickers:
                raise InvalidArgumentError(
                    "No tickers available to build equal weights from. Please "
                    "provide the `weights` argument explicitly."
                )
            return pd.Series(1 / len(constituent_tickers), index=constituent_tickers)

        weights_series = (
            pd.Series(weights) if isinstance(weights, dict) else weights.copy()
        )
        missing_tickers = [
            ticker for ticker in weights_series.index if ticker not in returns.columns
        ]
        if missing_tickers:
            raise InvalidArgumentError(
                f"weights contains tickers not present in the Toolkit: {missing_tickers}. Please "
                "pass weights for the tickers of the Toolkit only."
            )

        return weights_series

    @staticmethod
    def _get_shared_returns(returns: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        The returns of the portfolio constituents on the dates all of them have one. The returns of a
        date only some of them traded on (a holiday on one exchange, a weekend for a cryptocurrency) are
        compounded into the next shared date (see `helpers.compound_into_shared_dates`), so the portfolio
        return of a Monday combines each constituent's return since the Friday. A column other than a
        return (a price) only keeps the shared dates.

        A constituent without any value leaves no shared date and so empties the result of every
        constituent, which is logged with its name.
        """
        without_values = returns.columns[returns.count() == 0]
        if len(without_values):
            logger.warning(
                "%s has no %s values, so no date is shared by all the portfolio constituents and every "
                "value is NaN. Leave it out of the weights to calculate the others.",
                ", ".join(map(str, without_values)),
                column,
            )

        if column.endswith("Return"):
            return compound_into_shared_dates(returns)

        return returns.dropna()

    @handle_errors
    def get_marginal_value_at_risk(
        self,
        weights: dict[str, float] | None = None,
        period: str | None = None,
        column: str = "Return",
        alpha: float = 0.05,
        method: str = "historic",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Marginal Value at Risk (Marginal VaR) of each asset in a portfolio: how much the portfolio's
        VaR changes when the weight of that asset rises a little.

        The Marginal Value at Risk (Marginal VaR) of an asset is how much the VaR of a portfolio changes for an
        infinitesimal increase in the weight of that asset. Ordinary VaR treats each asset in isolation; the Marginal VaR
        measures the sensitivity of the portfolio's risk to each holding, not the risk of the holding on its own.

        The formula for the Marginal Value at Risk is as follows:

        - Portfolio Return = sum(i=1..N, w_i * Return_i)
        - Beta_i = cov(Return_i, Portfolio Return) / var(Portfolio Return)
        - Marginal VaR_i = Beta_i * Portfolio VaR

        Where $$w_i$$ are the weights of the N assets, normalized to sum to 1, the covariance and variance are sample
        estimates (with $$n - 1$$ in the denominator) and Portfolio VaR is the VaR of the portfolio return. An asset with
        $$Beta_i > 1$$ contributes disproportionately to portfolio risk, while $$Beta_i < 1$$ (and especially
        $$Beta_i < 0$$) indicates a diversifying holding. The beta-based sensitivity is exact for a zero-mean elliptical
        distribution and an approximation otherwise.

        The Gaussian Marginal Value at Risk uses the exact derivative instead of the beta-based sensitivity.

        The formula for the Gaussian Marginal Value at Risk is as follows:

        - Gaussian Marginal VaR_i = Mean_i + z_alpha * cov(Return_i, Portfolio Return) / std(Portfolio Return)

        Where $$Mean_i$$ is the average return of asset i and $$z_alpha$$ the standard normal quantile at alpha.

        A more negative Gaussian Marginal VaR for an asset means that adding a little weight to it moves the portfolio's
        VaR further below zero, so the figure is the risk that holding adds at the margin. Weighted by the portfolio
        weights, the marginal figures add up to the portfolio's Gaussian VaR, which makes each holding's share of that
        total comparable across assets. A positive value means the asset helps: adding weight lifts the portfolio's VaR
        toward zero.

        For more information about the method, see the following sources:

        - Garman, M.B. (1997). "Taking VaR to Pieces." Risk, 10(10), 70-71.
        - Litterman, R. (1996). "Hot Spots and Hedges." Goldman Sachs Risk Management
        Series.
        - Jorion, P. (2006). "Value at Risk: The New Benchmark for Managing Financial
        Risk." 3rd ed., McGraw-Hill, Chapter 7.

        Also known as: Marginal VaR, MVaR.

        Shares similar logic:
        - PerformanceAnalytics (R), VaR.Marginal: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.Marginal.R#L1

        Args:
            weights (dict[str, float] | None, optional): Portfolio weights
            keyed by ticker. Normalized internally to sum to 1. Defaults to None, which
            uses equal weights across every ticker in the Toolkit instance (excluding
            the "Portfolio" and "Benchmark" pseudo-tickers, if present).
            period (str, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to "daily", since a whole-series estimate needs far more observations than a single
                quarter or year holds.
            column (str, optional): The historical data column to use. Defaults to "Return".
            alpha (float, optional): The tail probability (e.g., 0.05 for the 95% confidence level).
            Defaults to 0.05.
            method (str, optional): The estimator of the underlying portfolio VaR. Options are:
            "historic" (historical), "gaussian" (Gaussian Marginal Value at Risk), "cornish-fisher"
            (Cornish-Fisher), "studentt" (Student-T). Defaults to "historic".
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Marginal VaR of each asset.

        Notes:
        - The returns are those of the dates all assets have a return (the returns of a date only some of them traded
        on are compounded into the next date all of them traded on), and the Portfolio VaR uses the chosen method of
        `get_value_at_risk`, the historic method by default.
        - Related measures: `get_component_value_at_risk`, `get_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VTI", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_marginal_value_at_risk(weights={"VTI": 0.6, "TLT": 0.3, "GLD": 0.1})
        ```

        Which returns:

        |     |   Marginal VaR |
        |:----|---------------:|
        | VTI |        -0.0159 |
        | TLT |        -0.0078 |
        | GLD |        -0.0053 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_price_column(period, column)
        weights_series = self._get_portfolio_weights(returns, weights)

        marginal_var = var_model.get_marginal_var(
            self._get_shared_returns(returns[weights_series.index], column),
            weights_series,
            alpha,
            method,
        )
        marginal_var.name = "Marginal VaR"

        return apply_rounding(
            marginal_var, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_component_value_at_risk(
        self,
        weights: dict[str, float] | None = None,
        period: str | None = None,
        column: str = "Return",
        alpha: float = 0.05,
        method: str = "historic",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Component Value at Risk (Component VaR) of each asset in a portfolio: the part of the
        portfolio's VaR that each holding accounts for.

        The Component Value at Risk (Component VaR) allocates the VaR of a portfolio across its assets, such that the
        allocations sum exactly back to the portfolio VaR: an Euler (or fully consistent) risk decomposition. Where the
        Marginal VaR measures each asset's risk sensitivity, the Component VaR measures its actual contribution in the
        same units as the portfolio VaR, which makes it directly usable to identify which holdings account for the
        largest share of portfolio risk.

        The formula for the Component Value at Risk is as follows:

        - Component VaR_i = w_i * Marginal VaR_i
        - sum(i=1..N, Component VaR_i) = Portfolio VaR

        Where $$w_i$$ are the weights of the N assets, normalized to sum to 1, and $$Marginal VaR_i$$ is the Marginal
        Value at Risk of asset i: $$Beta_i * Portfolio VaR$$ by default, or the exact derivative with the gaussian method.

        Component VaR is the basis of risk budgeting: a holding with a 20% weight that accounts for 45% of the portfolio
        VaR stands out immediately, and a component with the opposite sign of the portfolio VaR marks a holding that
        hedges the rest. The components always add up to the portfolio VaR, but the beta-based allocation is exact only
        for normally (elliptically) distributed returns and an approximation for the historical distribution used by
        default.

        For more information about the method, see the following sources:

        - Garman, M.B. (1997). "Taking VaR to Pieces." Risk, 10(10), 70-71.
        - Litterman, R. (1996). "Hot Spots and Hedges." Goldman Sachs Risk Management
        Series.
        - Jorion, P. (2006). "Value at Risk: The New Benchmark for Managing Financial
        Risk." 3rd ed., McGraw-Hill, Chapter 7.

        Also known as: VaR contribution, Euler VaR allocation.

        Shares similar logic:
        - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329
        - Riskfolio-Lib, Risk_Contribution: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Risk_Contribution

        Args:
            weights (dict[str, float] | None, optional): Portfolio weights
            keyed by ticker. Normalized internally to sum to 1. Defaults to None, which
            uses equal weights across every ticker in the Toolkit instance (excluding
            the "Portfolio" and "Benchmark" pseudo-tickers, if present).
            period (str, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to "daily", since a whole-series estimate needs far more observations than a single
                quarter or year holds.
            column (str, optional): The historical data column to use. Defaults to "Return".
            alpha (float, optional): The tail probability (e.g., 0.05 for the 95% confidence level).
            Defaults to 0.05.
            method (str, optional): The estimator of the underlying portfolio VaR. Options are:
            "historic" (historical), "gaussian" (gaussian), "cornish-fisher" (Cornish-Fisher), "studentt"
            (Student-T). Defaults to "historic".
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Component VaR of each asset, plus a "Portfolio" entry equal to
            their sum (the total portfolio VaR), for validation.

        Notes:
        - The Portfolio VaR uses the chosen method of `get_value_at_risk`, the historic method by default.
        - Related measures: `get_marginal_value_at_risk`, `get_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VTI", "AGG", "GLD", "VNQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_component_value_at_risk(
            weights={"VTI": 0.5, "AGG": 0.3, "GLD": 0.1, "VNQ": 0.1}
        )
        ```

        Which returns:

        |           |   Component VaR |
        |:----------|----------------:|
        | VTI       |         -0.0081 |
        | AGG       |         -0.0008 |
        | GLD       |         -0.0005 |
        | VNQ       |         -0.0015 |
        | Portfolio |         -0.0109 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_price_column(period, column)
        weights_series = self._get_portfolio_weights(returns, weights)

        component_var = var_model.get_component_var(
            self._get_shared_returns(returns[weights_series.index], column),
            weights_series,
            alpha,
            method,
        )
        component_var.loc["Portfolio"] = component_var.sum()
        component_var.name = "Component VaR"

        return apply_rounding(
            component_var, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_var_backtest(
        self,
        period: str | None = None,
        method: str = "historic",
        alpha: float = 0.05,
        window: int | None = None,
        test: str | list[str] = "both",
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        n_bootstrap: int = 1000,
        seed: int = 0,
        threshold_percentile: float = 0.90,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Backtest a Value at Risk model against realized returns: whether its breaches come as often and as
        independently as they should.

        A VaR backtest compares a rolling, out-of-sample VaR path, in which each estimate uses only the returns before
        it and never the return it is compared against, with the returns that followed. A Value at Risk estimate is only
        useful if it is well calibrated against reality: its breaches, the periods with a return below the VaR, should
        come as often as the tail probability says and independently of each other.

        Kupiec's Proportion of Failures test checks whether the overall breach rate is consistent with the tail
        probability alpha. Christoffersen's independence and conditional coverage tests check whether breaches are spread
        out over time or cluster together, and Christoffersen and Pelletier's duration test whether the time between
        breaches has no memory. Engle and Manganelli's dynamic quantile test checks whether breaches can be predicted,
        from the breaches of the four periods before or from the VaR itself. McNeil and Frey's exceedance residual test of
        the Expected Shortfall checks whether the losses beyond the VaR are as large as the CVaR says, and the tick loss
        ranks VaR models.

        The Basel Committee (1996) backtests VaR on the number of exceptions over the last 250 trading days (the
        traffic-light approach at 99% confidence), and Kupiec's test formalises the same question. With few exceptions
        the test has little power, so a model that passes is not necessarily well calibrated. Clustered exceptions,
        which Christoffersen's and the duration test detect, come from a VaR that does not follow rising volatility, as
        the historical VaR does not; the GARCH method follows the volatility from day to day.

        The formula for the VaR backtest is as follows:

        - Kupiec Statistic = -2 * ln((1 - alpha)^(n - x) * alpha^x / ((1 - x / n)^(n - x) * (x / n)^x))
        - Christoffersen Statistic = -2 * ln(L(pi) / L(pi_01, pi_11))
        - Duration Statistic = 2 * (ln(L(hat(a), hat(b))) - ln(L(a_0, 1)))
        - Dynamic Quantile Statistic = hat(beta)' * X' * X * hat(beta) / (alpha * (1 - alpha))
        - hat(beta) = Pinv(X) * Hit
        - McNeil Frey Statistic = mean(e) / (std(e) / sqrt(x))
        - e_t = (CVaR_t - Return_t) / Volatility_t if Breach_t = 1
        - Tick Loss = sum(t=1..n, (alpha - Breach_t) * (Return_t - VaR_t)) / n

        Where $$VaR_t$$ is the alpha quantile of the returns in the window before t, $$Breach_t$$ is 1 when
        $$Return_t < VaR_t$$ and 0 otherwise, n is the number of out-of-sample VaR estimates and x the number of breaches,
        the Breaches, against Expected Breaches of $$alpha * n$$. The Conditional Coverage Statistic is the sum of the
        Kupiec and Christoffersen Statistics. $$L(pi)$$ is the likelihood of the breach sequence with a single breach
        probability pi, and $$L(pi_01, pi_11)$$ that of a first-order Markov chain in which the breach probability
        depends
        on whether the previous period was a breach. $$L(a, b)$$ is the Weibull likelihood of the number of periods
        between breaches, with the periods before the first and after the last breach as censored durations, $$hat(a)$$
        and $$hat(b)$$ its estimates, $$a_0$$ the estimate with $$b = 1$$ and $$b = 1$$ the exponential distribution of a
        model without memory ($$b_hat$$ below 1 means breaches cluster). Hit holds $$Hit_t = Breach_t - alpha$$, the row
        of X for period t a constant, $$Hit_{t-1}$$ to $$Hit_{t-4}$$ and $$VaR_t$$, and Pinv is the Moore-Penrose
        pseudo-inverse. $$CVaR_t$$ is the Conditional Value at Risk of the same window and distribution and
        $$Volatility_t$$ the standard deviation (with $$n - 1$$ in the denominator) of the window (the volatility
        forecast with the GARCH method).

        The McNeil-Frey p-value is the share of bootstrap resamples of the residuals less their mean whose statistic is
        at least as large (one-sided). The Kupiec and Christoffersen statistics are compared with a χ² distribution with
        one degree of freedom and the conditional coverage statistic with two. The duration p-value is a Monte Carlo
        p-value, as Christoffersen and Pelletier (2004) use: (1 + the number of statistics at least as large) / 1,000
        over 999 random orderings of the same breaches, the exact distribution under the null given the number of
        breaches (the χ² distribution rejects a correct 5% VaR over 1,000 periods about 9% of the time at 5%). The
        dynamic quantile p-value is a Monte Carlo p-value as well, over 999 sequences of independent breaches with
        probability alpha (the χ² distribution rejects a correct 1% VaR over 500 periods about 17% of the time at 5%).

        With the GARCH method, $$VaR_t = Mu + Volatility_t * F_inv(alpha)$$ and $$CVaR_t = Mu + Volatility_t * E_tail$$
        come from a GARCH-family model with constant mean Mu and innovations z with distribution F, refitted at a fixed
        interval on the window of returns before it, with $$F_inv$$ the quantile function of F and $$E_tail$$ the
        expected z at or below $$F_inv(alpha)$$.

        For more information about the methods, see the following papers:

        - Kupiec, P.H. (1995). "Techniques for Verifying the Accuracy of Risk
        Measurement Models." The Journal of Derivatives, 3(2), 73-84.
        - Basel Committee on Banking Supervision (1996). "Supervisory Framework for the Use of 'Backtesting' in
        Conjunction with the Internal Models Approach to Market Risk Capital Requirements."
        - Christoffersen, P.F. (1998). "Evaluating Interval Forecasts." International
        Economic Review, 39(4), 841-862.
        - Christoffersen, P.F. and Pelletier, D. (2004). "Backtesting Value-at-Risk: A Duration-Based
        Approach." Journal of Financial Econometrics, 2(1), 84-108.
        - Engle, R.F. and Manganelli, S. (2004). "CAViaR: Conditional Autoregressive Value at Risk by Regression
        Quantiles." Journal of Business & Economic Statistics, 22(4), 367-381.
        - McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for Heteroscedastic
        Financial Time Series: An Extreme Value Approach." Journal of Empirical Finance, 7(3-4), 271-300.
        - González-Rivera, G., Lee, T.H. and Mishra, S. (2004). "Forecasting Volatility: A Reality Check Based
        on Option Pricing, Utility Function, Value-at-Risk, and Predictive Likelihood." International Journal
        of Forecasting, 20(4), 629-645.

        Also known as: VaR validation.

        Shares similar logic:
        - rugarch (R), VaRTest (Kupiec, Christoffersen, conditional coverage): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L418
        - rugarch (R), VaRDurTest (duration): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L469
        - rugarch (R), ESTest (McNeil-Frey): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-tests.R#L440
        - rugarch (R), VaRloss (tick loss): https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L3839

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
            "quarterly", "yearly". Defaults to "daily".
            method (str, optional): The estimator of the rolling VaR. Options are: "historic" (the empirical
            quantile), "gaussian" (normal distribution), "studentt" (Student-T distribution), "evt" (Extreme Value
            Theory), "garch" (GARCH-family model). Defaults to "historic".
            "studentt" and "evt" fit their distribution to every window, which takes minutes for
            years of daily data, where "historic" and "gaussian" take well under a second. "garch" takes
            one to five seconds for its first fit per ticker and a fraction of a second for every refit.
            alpha (float, optional): The tail probability for the VaR estimates (e.g., 0.05 for the 95%
            confidence level). Defaults to 0.05. With "evt" it can be at most the share of the losses above
            the `threshold_percentile` percentile in each window (about 1 - `threshold_percentile`); a larger
            `alpha` raises an InvalidArgumentError.
            window (int | None, optional): The rolling window (in number of return observations of
            `period`) used to estimate each VaR value. Defaults to None, which uses a year of observations
            with a minimum of 20 (252 daily, 52 weekly and 20 monthly, quarterly or yearly returns), and two
            years with a minimum of 100 for "garch" (504 daily, 104 weekly and 100 otherwise). At least 2;
            a window too short to hold an observation in the alpha tail logs a warning.
            test (str | list[str], optional): Which test(s) to run, one or a list of them. Options are: "kupiec"
            (Kupiec's test), "christoffersen" (Christoffersen's independence test), "conditional_coverage"
            (conditional coverage test), "duration" (duration test), "dynamic_quantile" (dynamic quantile test),
            "mcneil_frey" (McNeil-Frey test), "tick_loss" (tick loss), "both" (Kupiec and Christoffersen), "all"
            (every test). Defaults to "both".
            refit_every (int, optional): Only used with the "garch" method. The number of returns between
            two fits. Defaults to 21.
            garch_method (str, optional): Only used with the GARCH method. The variance model of `get_garch`.
            Options are: "garch" (GARCH), "gjr" (GJR-GARCH), "egarch"
            (EGARCH), "igarch" (IGARCH), "aparch" (APARCH), "tgarch" (threshold GARCH), "ngarch" (nonlinear GARCH),
            "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH), "component" (component GARCH),
            "figarch" (FIGARCH). Defaults to "garch".
            garch_distribution (str, optional): Only used with the GARCH method. The innovation distribution.
            Options are: "normal" (normal), "t" (Student-t), "skewt" (Hansen's skewed
            Student-t), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t), "ged" (generalized error
            distribution), "johnson_su" (Johnson's SU). Defaults to "normal".
            n_bootstrap (int, optional): The number of bootstrap resamples of the McNeil-Frey test. Defaults
            to 1000.
            seed (int, optional): The seed of the McNeil-Frey bootstrap. Defaults to 0.
            threshold_percentile (float, optional): Only used with the "evt" method. The percentile of losses
            above which the Generalized Pareto Distribution is fitted in every window. At alpha = 1 -
            `threshold_percentile` the EVT VaR is the threshold itself, the historic VaR, so alpha is taken
            below it. Defaults to 0.90.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Observations (n), the Breaches (x) and the Expected Breaches (alpha * n), then the
            statistic and p-value of every requested test (named after the test), the Weibull Shape of the duration
            test and the Tick Loss, per asset.

        Notes:
        - The rolling VaR path is calculated over the full return history, not the `within_period` slices
        used elsewhere in this module, since a meaningful rolling window generally needs more history than
        a single sub-period provides. Each asset is rolled over its own available returns, so a shorter
        history of one asset does not shorten the others.
        - The conditional coverage statistic adds Kupiec's statistic over all n estimates and
        Christoffersen's over the $$n - 1$$ transitions, as rugarch's VaRTest does.
        - rugarch's ESTest tests the unscaled gaps $$CVaR_t - Return_t$$ with a normal p-value; the McNeil-Frey
        test here scales them by the volatility forecast and bootstraps the p-value, as in the paper. rugarch's
        VaRloss smooths the breach indicator and reports the loss per period in percentage points; the Tick
        Loss here is the exact average in decimals.
        - The formula shows the default historic method, an alpha of 0.05 and daily returns, for which the window is
        252.
        - With the GARCH method the model is `garch_method` with innovations `garch_distribution`, refitted every
        `refit_every` returns on the window returns before it, as for the GARCH Value at Risk. The McNeil-Frey p-value
        uses `n_bootstrap` resamples.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "USDJPY", "GBPUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_var_backtest(test="kupiec")
        ```

        Which returns:

        |                   |    EURUSD |    USDJPY |    GBPUSD |   Benchmark |
        |:------------------|----------:|----------:|----------:|------------:|
        | Observations      | 1086      | 1099      | 1091      |   1002      |
        | Breaches          |   65      |   65      |   56      |     53      |
        | Expected Breaches |   54.3    |   54.95   |   54.55   |     50.1    |
        | Kupiec Statistic  |    2.0936 |    1.8323 |    0.0402 |      0.1736 |
        | P-Value           |    0.1479 |    0.1759 |    0.841  |      0.677  |
        """
        period = period if period else "daily"
        tests = (
            {
                "both": ["kupiec", "christoffersen"],
                "all": list(VAR_BACKTESTS),
            }.get(test, test)
            if isinstance(test, str)
            else test
        )
        tests = [tests] if isinstance(tests, str) else list(tests)

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        check_option(
            "method", method, ["historic", "gaussian", "studentt", "evt", "garch"]
        )
        _check_garch_options(garch_method, garch_distribution)
        validate_alpha(alpha)
        validate_window("window", window, 2)
        if not tests or any(name not in VAR_BACKTESTS for name in tests):
            raise InvalidArgumentError(
                f"test must be one of {', '.join(repr(name) for name in VAR_BACKTESTS)}, a list of them, 'both' or 'all', "
                f"not {test!r}. Please pass one of these as test."
            )

        returns = self._historical_data[period]["Return"].dropna(how="all")
        window = _get_backtest_window(window, period, method, alpha, returns)
        estimates = functools.partial(
            _get_out_of_sample_estimates,
            returns,
            method=method,
            alpha=alpha,
            window=window,
            refit_every=refit_every,
            garch_method=garch_method,
            garch_distribution=garch_distribution,
            threshold_percentile=threshold_percentile,
        )
        rolling_var = estimates("var")

        # The counts the tests start from, so a reader can check the breach rate by hand.
        results = [backtesting_model.get_breach_counts(returns, rolling_var, alpha)]
        for name in tests:
            if name == "kupiec":
                result = backtesting_model.get_kupiec_test(returns, rolling_var, alpha)
            elif name == "christoffersen":
                result = backtesting_model.get_christoffersen_test(returns, rolling_var)
            elif name == "conditional_coverage":
                result = backtesting_model.get_conditional_coverage_test(
                    returns, rolling_var, alpha
                )
            elif name == "duration":
                result = backtesting_model.get_duration_test(returns, rolling_var)
            elif name == "dynamic_quantile":
                result = backtesting_model.get_dynamic_quantile_test(
                    returns, rolling_var, alpha
                )
            elif name == "mcneil_frey":
                # The breaches are the Breaches row of get_breach_counts above, so the test's own count is dropped.  # noqa: E501
                result = backtesting_model.get_mcneil_frey_test(
                    returns,
                    rolling_var,
                    estimates("cvar"),
                    estimates("volatility"),
                    n_bootstrap,
                    seed,
                ).drop(index="Breaches")
            else:
                result = backtesting_model.get_tick_loss(returns, rolling_var, alpha)

            # Every test has a P-Value, so with more than one test each is named after its test.
            results.append(
                result.rename(index={"P-Value": f"{VAR_BACKTESTS[name]} P-Value"})
                if len(tests) > 1
                else result
            )

        result = pd.concat(results, axis=0)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_acerbi_szekely_test(
        self,
        period: str | None = None,
        method: str = "historic",
        alpha: float = 0.05,
        window: int | None = None,
        refit_every: int = 21,
        garch_method: str = "garch",
        garch_distribution: str = "normal",
        n_bootstrap: int = 1000,
        seed: int = 0,
        threshold_percentile: float = 0.90,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Backtest a Conditional Value at Risk (Expected Shortfall) model against realized returns with the
        Acerbi-Szekely (2014) Z2 statistic: whether the losses beyond the VaR are as severe as the CVaR predicted.

        The Acerbi-Szekely (2014) Z2 test backtests a Conditional Value at Risk (Expected Shortfall) model: whether the
        losses beyond the VaR are as severe as the CVaR predicted. A VaR backtest only checks how often (and how
        independently) the VaR threshold is breached, but says nothing about the severity of the losses on those breach
        days, which is exactly the extra information a CVaR estimate is supposed to add over the VaR. The test builds a
        rolling, out-of-sample CVaR (and VaR) path and compares the actual loss on each breach day with the CVaR that was
        supposed to describe the average loss on such days.

        The formula for the Acerbi-Szekely test is as follows:

        - Z_2 = sum(t=1..n, Return_t * Breach_t / CVaR_t) / (n * alpha) - 1
        - P Value = 1 - Phi(Z_2 / Standard Error)

        Where Phi is the standard normal distribution, $$VaR_t$$ and $$CVaR_t$$ are estimated from the window of returns
        before t, $$Breach_t$$ is 1 if $$Return_t < VaR_t$$ and 0 otherwise, $$alpha$$ is the tail probability, n is the
        number of estimates and the Standard Error is the sample standard deviation (with $$n - 1$$ in the denominator) of
        Z2 over paired bootstrap resamples.

        Returns and CVaR are both negative, so Z2 is about 0 for a well-calibrated model and positive when the realized
        tail losses exceed the CVaR (the opposite sign of the paper, which counts losses as positive).

        For more information about the method, see the following paper:

        - Acerbi, C., & Szekely, B. (2014). "Back-Testing Expected Shortfall." RISK
        Magazine, 27(11), 76-81.

        Also known as: Acerbi-Szekely test, ES backtest, Z2 test.

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
            "quarterly", "yearly". Defaults to "daily".
            method (str, optional): The estimator of the rolling VaR and CVaR. Options are: "historic" (the
            empirical quantile), "gaussian" (normal distribution), "studentt" (Student-T distribution), "evt"
            (Extreme Value Theory), "garch" (GARCH-family model). Defaults to "historic".
            "studentt" and "evt" fit their distribution to every window, which takes minutes for
            years of daily data, where "historic" and "gaussian" take well under a second. "garch" refits
            a GARCH-family model every `refit_every` returns (see `get_var_backtest`).
            alpha (float, optional): The tail probability for the VaR/CVaR estimates (e.g., 0.05 for the 95%
            confidence level). Defaults to 0.05. With "evt" it can be at most the share of the losses above
            the `threshold_percentile` percentile in each window (about 1 - `threshold_percentile`); a larger
            `alpha` raises an InvalidArgumentError.
            window (int | None, optional): The rolling window (in number of return observations
            of `period`) used to estimate each VaR/CVaR value. Defaults to None, which uses a year of
            observations with a minimum of 20 (252 daily, 52 weekly and 20 monthly, quarterly or yearly
            returns), and two years with a minimum of 100 for "garch". At least 2; a window too short to
            hold an observation in the alpha tail logs a warning.
            refit_every (int, optional): Only used with the "garch" method. The number of returns between
            two fits. Defaults to 21.
            garch_method (str, optional): Only used with the GARCH method. The variance model of `get_garch`.
            Options are: "garch" (GARCH), "gjr" (GJR-GARCH), "egarch"
            (EGARCH), "igarch" (IGARCH), "aparch" (APARCH), "tgarch" (threshold GARCH), "ngarch" (nonlinear GARCH),
            "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH), "component" (component GARCH),
            "figarch" (FIGARCH). Defaults to "garch".
            garch_distribution (str, optional): Only used with the GARCH method. The innovation distribution.
            Options are: "normal" (normal), "t" (Student-t), "skewt" (Hansen's skewed
            Student-t), "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t), "ged" (generalized error
            distribution), "johnson_su" (Johnson's SU). Defaults to "normal".
            n_bootstrap (int, optional): The number of bootstrap resamples used to estimate the Standard
            Error of Z2. Defaults to 1000.
            seed (int, optional): The seed for the bootstrap random number generator. Defaults to 0.
            threshold_percentile (float, optional): Only used with the "evt" method. The percentile of losses
            above which the Generalized Pareto Distribution is fitted in every window. At alpha = 1 -
            `threshold_percentile` the EVT VaR is the threshold itself, the historic VaR, so alpha is taken
            below it. Defaults to 0.90.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Z2 statistic, its bootstrap Standard Error, its one-sided p-value (a low
            value means the model underestimates the tail losses), and the number of breaches observed
            (returns strictly below the VaR), per asset.

        Notes:
        - The rolling VaR/CVaR path is calculated over the full return history, not the `within_period`
        slices used elsewhere in this module, since a meaningful rolling window generally needs more
        history than a single sub-period provides. Each asset is rolled over its own available returns.
        - The paper simulates the null distribution of Z2 from the model's predictive distributions; a
        rolling path does not carry those, so the p-value is approximated with a paired bootstrap of the
        observed (return, VaR, CVaR) triples and a normal approximation (see
        `backtesting_model.get_acerbi_szekely_test`).
        - $$Z_2$$ and P Value are the Z2 and P-Value of the result, and the bootstrap uses `n_bootstrap` resamples.
        - The formula shows the default historic method, an alpha of 0.05 and daily returns, for which the window is
        252.
        - Related measures: `get_var_backtest`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BA", "DAL", "CCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_acerbi_szekely_test().loc[["Acerbi-Szekely Statistic", "P-Value"]]
        ```

        Which returns:

        |                          |     BA |    DAL |    CCL |   Benchmark |
        |:-------------------------|-------:|-------:|-------:|------------:|
        | Acerbi-Szekely Statistic | 0.1548 | 0.2446 | 0.1403 |      0.2268 |
        | P-Value                  | 0.1685 | 0.0725 | 0.1939 |      0.0902 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        check_option(
            "method", method, ["historic", "gaussian", "studentt", "evt", "garch"]
        )
        _check_garch_options(garch_method, garch_distribution)
        validate_alpha(alpha)
        validate_window("window", window, 2)

        returns = self._historical_data[period]["Return"].dropna(how="all")
        window = _get_backtest_window(window, period, method, alpha, returns)
        rolling_var, rolling_cvar = (
            _get_out_of_sample_estimates(
                returns,
                measure,
                method,
                alpha,
                window,
                refit_every,
                garch_method,
                garch_distribution,
                threshold_percentile,
            )
            for measure in ("var", "cvar")
        )

        result = backtesting_model.get_acerbi_szekely_test(
            returns, rolling_var, rolling_cvar, alpha, n_bootstrap, seed
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )
