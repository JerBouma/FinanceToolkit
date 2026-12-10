"""Cointegration Model"""

__docformat__ = "google"

import warnings

import numpy as np
import pandas as pd

from financetoolkit.econometrics.helpers import import_optional
from financetoolkit.econometrics.stationarity.unitroot_model import (
    MINIMUM_TEST_OBSERVATIONS,
    default_max_lag,
    get_adf_regression,
    get_dickey_fuller_statistic,
)
from financetoolkit.utilities.error_model import InvalidArgumentError
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.statistics_model import newey_west_long_run_variance

logger = get_logger()

JOHANSEN_MINIMUM_NUMBER_OF_SERIES = 2
# The observations the Johansen test needs beyond the parameters of its VECM.
MINIMUM_JOHANSEN_FREEDOM = 3

# The conventional 5% significance level used for the "Cointegrated (5%)" flag.
SIGNIFICANCE_LEVEL = 0.05

# The R-squared of the cointegrating regression from which statsmodels' coint treats the two
# series as (almost) perfectly collinear: 1 - 100 x the square root of machine precision.
COLLINEAR_R_SQUARED = 1 - 100 * np.sqrt(np.finfo(float).eps)

# The share of the variance of the dependent series left in the residuals at or below which the
# cointegrating regression counts as an exact fit: only rounding errors are left, so a unit root
# test on them gives an arbitrary (often infinite) statistic.
EXACT_FIT_RESIDUAL_SHARE = np.finfo(float).eps


def get_degenerate_pair_reason(
    dependent: np.ndarray, independent: np.ndarray
) -> str | None:
    """
    Check whether a pair of series leaves a residual-based cointegration test nothing to test:
    a constant series, or two series that are exactly collinear.

    The pair is exactly collinear when the OLS regression of the dependent on the independent
    series and a constant leaves at most `EXACT_FIT_RESIDUAL_SHARE` of the variance of the
    dependent series in its residuals:

    - 1 - R^2 = sum(hat(u_t)^2) / sum((A_t - mean(A))^2)

    with $$hat(u_t)$$ the residuals and $$A_t$$ the dependent series. Its residuals are then only
    rounding errors, on which a unit root test returns an arbitrary statistic (an infinite
    Engle-Granger statistic with a p-value of 0 for a series and twice itself).

    Args:
        dependent (np.ndarray): The dependent series, without missing values.
        independent (np.ndarray): The independent series, without missing values.

    Returns:
        str | None: Why the pair cannot be tested, or None when it can.
    """
    if np.ptp(dependent) == 0 or np.ptp(independent) == 0:
        return "a series is constant, so there is no relation to test"

    design = np.column_stack([np.ones(len(independent)), independent])
    residuals = dependent - design @ np.linalg.lstsq(design, dependent, rcond=None)[0]
    deviations = dependent - dependent.mean()
    if residuals @ residuals <= EXACT_FIT_RESIDUAL_SHARE * (deviations @ deviations):
        return "the series are exactly collinear, so the spread has no variance to test"

    return None


def get_engle_granger_cointegration(
    series_a: pd.Series, series_b: pd.Series, max_lag: int | None = None
) -> pd.Series:
    """
    Calculate the Engle-Granger test: whether two series are cointegrated, held together by a
    long-run equilibrium so that the spread between them reverts.

    The test gives the results of statsmodels' coint, with the lag search of the ADF test on
    the residuals from one decomposition (see `unitroot_model.get_adf_regression`).

    Two individually non-stationary series (e.g. two stock prices, each following a
    random walk) are cointegrated if some linear combination of them is stationary,
    i.e. they share a long-run equilibrium relationship even though each wanders on
    its own in the short run. This is the classic statistical foundation for
    pairs-trading: if two series are cointegrated, deviations of the spread from its
    equilibrium level tend to revert, making the spread itself tradeable.

    The test proceeds in two steps:

    1. Regress `series_a` on `series_b` (plus a constant): `series_a = alpha + beta * series_b + residuals`.
    2. Run an Augmented Dickey-Fuller test (with no constant, since OLS residuals
       already have zero mean) on the regression residuals.

    The null hypothesis is that the two series are NOT cointegrated (the residuals
    have a unit root). Because the residuals come from an estimated regression rather
    than being observed directly, the test statistic must be compared against
    Engle-Granger specific critical values, which are more negative than plain ADF
    critical values.

    For more information about the method, see the following paper:

    - Engle, R.F. and Granger, C.W.J. (1987). "Co-integration and Error Correction:
    Representation, Estimation, and Testing." Econometrica, 55(2), 251-276.

    Also known as: EG test, residual-based cointegration test.

    Referenced against:
    - statsmodels, coint: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html

    Args:
        series_a (pd.Series): The dependent series.
        series_b (pd.Series): The independent series.
        max_lag (int, optional): The maximum number of lagged differences to consider in the
        underlying ADF test on the residuals. Defaults to the Schwert (1989) rule of thumb,
        capped at (n - 5) // 3 for short samples.

    Returns:
        pd.Series: The Engle-Granger statistic, its p-value, the 1%/5%/10% critical values,
        and whether cointegration is found at the 5% level. NaN, with a logged warning, when
        either series is constant or the two are exactly collinear (the regression leaves no
        residual variance), as there is no spread to test.
    """
    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    stattools = import_optional(
        "statsmodels.tsa.stattools", "The Engle-Granger cointegration test"
    )
    adfvalues = import_optional(
        "statsmodels.tsa.adfvalues", "The Engle-Granger cointegration test"
    )

    try:
        if len(dependent) < MINIMUM_TEST_OBSERVATIONS:
            raise ValueError("Too few observations for the test.")

        reason = get_degenerate_pair_reason(dependent, independent)
        if reason is not None:
            logger.warning("No Engle-Granger test: %s.", reason)
            raise ValueError(reason)

        maximum = max_lag if max_lag is not None else default_max_lag(len(dependent))

        # The steps of statsmodels' coint, with the lag search of the ADF test on the
        # residuals from one decomposition (see get_adf_regression), which gives the same
        # lag and statistic. Collinear series and the cases get_adf_regression leaves to
        # statsmodels go through coint itself.
        design = np.column_stack([independent, np.ones(len(independent))])
        coefficients = np.linalg.lstsq(design, dependent, rcond=None)[0]
        residuals = dependent - design @ coefficients
        deviations = dependent - dependent.mean()
        r_squared = 1 - (residuals @ residuals) / (deviations @ deviations)
        fast = (
            get_adf_regression(residuals, maximum, "n")
            if r_squared < COLLINEAR_R_SQUARED
            else None
        )

        if fast is not None:
            eg_statistic = fast[0]
            p_value = adfvalues.mackinnonp(eg_statistic, regression="c", N=2)
            # One observation fewer, as statsmodels (and Stata's egranger) does.
            critical_values = adfvalues.mackinnoncrit(
                N=2, regression="c", nobs=len(dependent) - 1
            )
        else:
            eg_statistic, p_value, critical_values = stattools.coint(
                dependent, independent, trend="c", maxlag=maximum, autolag="aic"
            )
    except (ValueError, np.linalg.LinAlgError):
        return pd.Series(
            {
                "Engle-Granger Statistic": np.nan,
                "P-Value": np.nan,
                "Critical Value 1%": np.nan,
                "Critical Value 5%": np.nan,
                "Critical Value 10%": np.nan,
                "Cointegrated (5%)": False,
            }
        )

    return pd.Series(
        {
            "Engle-Granger Statistic": eg_statistic,
            "P-Value": p_value,
            "Critical Value 1%": critical_values[0],
            "Critical Value 5%": critical_values[1],
            "Critical Value 10%": critical_values[2],
            "Cointegrated (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_johansen_cointegration(
    data: pd.DataFrame, det_order: int = 0, lags: int = 1
) -> pd.DataFrame:
    """
    Calculate the Johansen test: how many long-run equilibrium relationships (cointegrating
    relations) hold two or more series together.

    The test runs statsmodels' `coint_johansen`. The Engle-Granger test (see
    `cointegration_model.get_engle_granger_cointegration`) only handles two series and
    imposes an arbitrary normalization (which series is "dependent"). Johansen's test
    generalizes this to `N >= 2` series at once by testing the rank of the long-run
    coefficient matrix `Pi` in the Vector Error Correction Model (VECM) representation of a
    VAR(p):

    - Delta_Y_t = Pi * Y_(t-1) + SUM(Gamma_i * Delta_Y_(t-i)) + mu + e_t

    `Pi`'s rank `r` equals the number of independent cointegrating relationships among
    the `N` series: `r = 0` means no cointegration (each series wanders independently,
    or their differences do), `r = N` means the whole system is already stationary in
    levels, and `0 < r < N` means `r` stationary linear combinations exist among `N`
    individually non-stationary series.

    Two statistics are computed for every candidate rank `r = 0, ..., N-1`, each
    compared against its own Johansen-specific asymptotic critical values (a standard
    t/F table does not apply):

    - Trace statistic: tests H0: rank <= r against a general alternative.
    - Maximum-eigenvalue statistic: tests H0: rank = r against H1: rank = r + 1.

    Reading down either column and finding the first row that is NOT rejected gives
    the estimated cointegration rank.

    For more information about the method, see the following papers:

    - Johansen, S. (1988). "Statistical Analysis of Cointegration Vectors." Journal of
    Economic Dynamics and Control, 12(2-3), 231-254.
    - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors
    in Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.
    - MacKinnon, J.G., Haug, A.A., & Michelis, L. (1999). "Numerical Distribution
    Functions of Likelihood Ratio Tests for Cointegration." Journal of Applied
    Econometrics, 14(5), 563-577.

    Also known as: Johansen test, Johansen procedure, VECM rank test.

    Args:
        data (pd.DataFrame): A DataFrame with one column per series (e.g. price levels of
        several assets), at least 2 columns.
        det_order (int, optional): Which deterministic term to include: -1 (none,
        Johansen's case 1), 0 (an unrestricted constant, case 3: the levels may drift
        and the cointegrating relations have a nonzero mean) or 1 (a linear trend: the
        levels are linearly detrended before the test, evaluated against the case 5
        critical values of an unrestricted trend). The critical values are those of
        MacKinnon, Haug & Michelis (1999) that `statsmodels` returns. Defaults to 0.
        lags (int, optional): The number of lagged first differences to include as
        short-run dynamics (equivalent to fitting a levels-VAR of order `lags + 1`).
        Defaults to 1.

    Returns:
        pd.DataFrame: One row per candidate rank `r = 0, ..., N-1` (indexed `"r <= 0"`,
        `"r <= 1"`, ...), with the corresponding eigenvalue, trace statistic, max-eigenvalue
        statistic, their 90%/95%/99% critical values, and whether each is rejected at the 5%
        level.

    Raises:
        ValueError: If `data` has fewer than 2 columns, or if `lags` is negative.
    """
    if det_order not in (-1, 0, 1):
        raise InvalidArgumentError(
            "det_order must be one of -1 (none), 0 (constant) or 1 (constant and trend)."
        )

    if lags < 0:
        raise InvalidArgumentError("lags must be a non-negative integer.")

    aligned = data.dropna()
    number_of_series = aligned.shape[1]

    if number_of_series < JOHANSEN_MINIMUM_NUMBER_OF_SERIES:
        raise InvalidArgumentError(
            "data must have at least 2 columns (series) -- Johansen cointegration "
            "requires at least 2 series."
        )

    nan_row = {
        "Eigenvalue": np.nan,
        "Trace Statistic": np.nan,
        "Trace Critical Value 10%": np.nan,
        "Trace Critical Value 5%": np.nan,
        "Trace Critical Value 1%": np.nan,
        "Reject (Trace, 5%)": False,
        "Max-Eigenvalue Statistic": np.nan,
        "Max-Eigenvalue Critical Value 10%": np.nan,
        "Max-Eigenvalue Critical Value 5%": np.nan,
        "Max-Eigenvalue Critical Value 1%": np.nan,
        "Reject (Max-Eigenvalue, 5%)": False,
    }
    index = [f"r <= {rank}" for rank in range(number_of_series)]

    # The VECM estimates `lags` lagged differences of every series plus the deterministic
    # terms; with too few observations left over the eigenvalues reach 1 and every rank is
    # rejected, so shorter samples return NaN.
    minimum_observations = (
        number_of_series * (lags + 1) + number_of_series + MINIMUM_JOHANSEN_FREEDOM
    )
    vecm = import_optional(
        "statsmodels.tsa.vector_ar.vecm", "The Johansen cointegration test"
    )

    try:
        if len(aligned) < minimum_observations:
            raise ValueError("Too few observations for the test.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = vecm.coint_johansen(aligned.to_numpy(), det_order, lags)
    except (ValueError, np.linalg.LinAlgError):
        return pd.DataFrame([nan_row] * number_of_series, index=index)

    eigenvalues = np.real(result.eig)
    trace_statistics = np.real(result.lr1)
    max_eigenvalue_statistics = np.real(result.lr2)

    rows = []
    for rank in range(number_of_series):
        rows.append(
            {
                "Eigenvalue": eigenvalues[rank],
                "Trace Statistic": trace_statistics[rank],
                "Trace Critical Value 10%": result.cvt[rank, 0],
                "Trace Critical Value 5%": result.cvt[rank, 1],
                "Trace Critical Value 1%": result.cvt[rank, 2],
                "Reject (Trace, 5%)": bool(
                    trace_statistics[rank] > result.cvt[rank, 1]
                ),
                "Max-Eigenvalue Statistic": max_eigenvalue_statistics[rank],
                "Max-Eigenvalue Critical Value 10%": result.cvm[rank, 0],
                "Max-Eigenvalue Critical Value 5%": result.cvm[rank, 1],
                "Max-Eigenvalue Critical Value 1%": result.cvm[rank, 2],
                "Reject (Max-Eigenvalue, 5%)": bool(
                    max_eigenvalue_statistics[rank] > result.cvm[rank, 1]
                ),
            }
        )

    return pd.DataFrame(rows, index=index)


# Phillips and Ouliaris (1990), Appendix B, Tables Ib, IIIb and IVb: the asymptotic 1%, 5% and 10%
# critical values of Ẑα, P̂u and P̂z with one regressor and a constant (demeaned).
# Ẑα rejects below, P̂u and P̂z above their critical value.
PHILLIPS_OULIARIS_CRITICAL_VALUES = {
    "Za": (-28.3218, -20.4935, -17.0390),
    "Pu": (48.0021, 33.7130, 27.8536),
    "Pz": (71.9273, 55.2202, 47.5877),
}

# Gregory and Hansen (1996), Table 1: the asymptotic 1%, 5% and 10% critical values of ADF*
# and Zt* (shared) and of Zα* with one regressor, per break model: a level shift ("c"), a
# level shift with a trend ("ct") and a regime shift of the level and the slope ("cs").
GREGORY_HANSEN_CRITICAL_VALUES = {
    "c": {"ADF": (-5.13, -4.61, -4.34), "Za": (-50.07, -40.48, -36.19)},
    "ct": {"ADF": (-5.45, -4.99, -4.72), "Za": (-57.28, -47.96, -43.22)},
    "cs": {"ADF": (-5.47, -4.95, -4.68), "Za": (-57.17, -47.04, -41.85)},
}


def get_long_run_covariance(residuals: np.ndarray, lags: int) -> np.ndarray:
    """
    Calculate the Newey-West (1987) long-run covariance matrix of a set of residuals with
    Bartlett weights.

    The formula is as follows:

    - hat(Omega) = hat(Gamma_0) + sum(s=1..l, (1 - s / (l + 1)) * (hat(Gamma_s) + hat(Gamma_s)'))
    - hat(Gamma_s) = sum(t=s+1..n, xi_t * xi(t-s)') / n

    Args:
        residuals (np.ndarray): The residuals, shape `(n, k)`.
        lags (int): The truncation lag l.

    Returns:
        np.ndarray: The long-run covariance, shape `(k, k)`.
    """
    observations = len(residuals)
    covariance = residuals.T @ residuals / observations

    for lag in range(1, lags + 1):
        autocovariance = residuals[lag:].T @ residuals[:-lag] / observations
        covariance += (1 - lag / (lags + 1)) * (autocovariance + autocovariance.T)

    return covariance


def get_phillips_ouliaris_residual_statistics(
    residuals: np.ndarray, lags: int
) -> tuple[float, float]:
    """
    Calculate the Ẑα and Ẑt statistics of Phillips and Ouliaris (1990) on the residuals of a
    cointegrating regression: the Phillips-Perron corrections of the first-order
    autoregression of the residuals.

    The formula is as follows:

    - hat(u_t) = hat(rho) * hat(u(t-1)) + hat(k_t)
    - s_k^2 = sum(t=2..T, hat(k_t)^2) / T
    - s_l^2 = s_k^2 + 2 * sum(s=1..l, (1 - s / (l + 1)) * sum(t=s+2..T, hat(k_t) * hat(k(t-s)))) / T
    - Z_alpha = (T - 1) * (hat(rho) - 1) - 0.5 * (s_l^2 - s_k^2) / (U / T^2)
    - Z_t = (hat(rho) - 1) * sqrt(U) / s_l - 0.5 * (s_l^2 - s_k^2) / (s_l * sqrt(U / T^2))
    - U = sum(t=2..T, hat(u(t-1))^2)

    The autoregression is fitted by OLS without a constant on $$t = 2$$, ..., T, and $$s_l^2$$ is the
    Newey-West long-run variance of $$hat(k_t)$$ with Bartlett weights and truncation lag l. As in
    Phillips and Ouliaris (1990), the sample moments are divided by the number of residuals T,
    while $$Z_alpha$$ scales $$hat(rho) - 1$$ by the T - 1 observations of the autoregression.

    For more information about the method, see the following paper:

    - Phillips, P.C.B. and Ouliaris, S. (1990). "Asymptotic Properties of Residual Based
    Tests for Cointegration." Econometrica, 58(1), 165-193.

    Referenced against:
    - arch, phillips_ouliaris: https://github.com/bashtage/arch/blob/v8.0.0/arch/unitroot/_phillips_ouliaris.py#L90-L131

    Args:
        residuals (np.ndarray): The residuals of the cointegrating regression.
        lags (int): The truncation lag l of the long-run variance.

    Returns:
        tuple[float, float]: Ẑα and Ẑt.

    Notes:
        Ẑt equals arch's. arch scales $$hat(rho) - 1$$ in Ẑα by T where Phillips and Ouliaris
        (1990) use T - 1, so arch's Ẑα differs from this one by $$hat(rho) - 1$$ (lower, as
        $$hat(rho)$$ is below 1 in practice), which is small next to the critical values.
    """
    lagged = residuals[:-1]
    current = residuals[1:]
    observations = len(residuals)
    lagged_squares = float(lagged @ lagged)
    rho = float(lagged @ current) / lagged_squares
    innovations = current - rho * lagged
    # The Newey-West estimate divides by the T - 1 innovations; the paper divides by T.
    short_run = float(innovations @ innovations) / observations
    long_run = (
        newey_west_long_run_variance(innovations, lags)
        * len(innovations)
        / observations
    )
    correction = 0.5 * (long_run - short_run)
    scaled_squares = lagged_squares / observations**2

    z_alpha = (observations - 1) * (rho - 1) - correction / scaled_squares
    z_t = (rho - 1) * np.sqrt(lagged_squares) / np.sqrt(long_run) - correction / (
        np.sqrt(long_run) * np.sqrt(scaled_squares)
    )

    return float(z_alpha), float(z_t)


def get_phillips_ouliaris_cointegration(
    series_a: pd.Series, series_b: pd.Series, lags: int | None = None
) -> pd.Series:
    """
    Calculate the Phillips-Ouliaris tests: whether two series are cointegrated, with the
    serial correlation of the residuals corrected nonparametrically instead of with lagged
    differences as in the Engle-Granger test.

    The formula is as follows:

    - A_t = alpha + beta * B_t + hat(u_t)
    - z_t = c + Pi * z(t-1) + xi_t
    - P_u = n * omega_c / (sum(t=1..T, hat(u_t)^2) / T)
    - omega_c = hat(omega_{1,1}) - hat(omega_{1,2}) * hat(omega_{2,2})^(-1) * hat(omega_{2,1})
    - P_z = n * Tr(hat(Omega) * M^(-1))
    - M = sum(t=1..T, z_{d,t} * z_{d,t}') / T
    - n = T - 1

    The first line is the OLS regression of the dependent on the independent series. $$Z_alpha$$
    and $$Z_t$$ are the Phillips-Perron corrected statistics of the autoregression of $$hat(u_t)$$
    (see `get_phillips_ouliaris_residual_statistics`). The vector autoregression is of first
    order on the pair $$z_t$$ of $$A_t$$ and $$B_t$$, and $$hat(Omega)$$ is the Newey-West long-run covariance
    of its residuals $$hat(xi_t)$$, with elements $$hat(omega_{i,j})$$. M uses the demeaned pair
    $$z_{d,t}$$, which does not depend on which series is dependent, and Tr is the trace. The
    truncation lag l = `lags` defaults to the Schwert (1989) rule, capped for short samples as
    in `get_unit_root_test`.

    Ẑt has the same limit as the Engle-Granger statistic, so its p-value and critical values are
    MacKinnon's (1994, 2010) for two variables. Ẑα rejects below, P̂u and P̂z above the asymptotic
    critical values of Phillips and Ouliaris (1990).

    For more information about the method, see the following paper:

    - Phillips, P.C.B. and Ouliaris, S. (1990). "Asymptotic Properties of Residual Based
    Tests for Cointegration." Econometrica, 58(1), 165-193.

    Also known as: Phillips-Ouliaris test, PO test, Zt, Z-alpha, Pu, Pz.

    Referenced against:
    - arch, phillips_ouliaris: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.phillips_ouliaris.html

    Args:
        series_a (pd.Series): The dependent series.
        series_b (pd.Series): The independent series.
        lags (int | None, optional): The truncation lag of the long-run variances. Defaults
            to None, the Schwert (1989) rule capped for short samples.

    Returns:
        pd.Series: The Ẑt statistic with its p-value, 1%/5%/10% critical values and whether
        cointegration is found at the 5% level, followed by Ẑα, P̂u and P̂z with their 5%
        critical values.
    """
    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    observations = len(dependent)

    result = {
        "Phillips-Ouliaris Statistic": np.nan,
        "P-Value": np.nan,
        "Critical Value 1%": np.nan,
        "Critical Value 5%": np.nan,
        "Critical Value 10%": np.nan,
        "Cointegrated (5%)": False,
        "Z-Alpha Statistic": np.nan,
        "Z-Alpha Critical Value 5%": PHILLIPS_OULIARIS_CRITICAL_VALUES["Za"][1],
        "Pu Statistic": np.nan,
        "Pu Critical Value 5%": PHILLIPS_OULIARIS_CRITICAL_VALUES["Pu"][1],
        "Pz Statistic": np.nan,
        "Pz Critical Value 5%": PHILLIPS_OULIARIS_CRITICAL_VALUES["Pz"][1],
        "Lags Used": np.nan,
    }
    if observations < MINIMUM_TEST_OBSERVATIONS:
        return pd.Series(result)

    reason = get_degenerate_pair_reason(dependent, independent)
    if reason is not None:
        logger.warning("No Phillips-Ouliaris test: %s.", reason)
        return pd.Series(result)

    lags = lags if lags is not None else default_max_lag(observations)
    design = np.column_stack([np.ones(observations), independent])
    coefficients = np.linalg.lstsq(design, dependent, rcond=None)[0]
    residuals = dependent - design @ coefficients
    z_alpha, z_t = get_phillips_ouliaris_residual_statistics(residuals, lags)

    pair = np.column_stack([dependent, independent])
    lagged_pair = np.column_stack([np.ones(observations - 1), pair[:-1]])
    transition = np.linalg.lstsq(lagged_pair, pair[1:], rcond=None)[0]
    long_run = get_long_run_covariance(pair[1:] - lagged_pair @ transition, lags)
    demeaned = pair - pair.mean(axis=0)
    conditional = long_run[0, 0] - long_run[0, 1] ** 2 / long_run[1, 1]
    n = observations - 1
    p_u = n * conditional / (float(residuals @ residuals) / observations)
    moments = demeaned.T @ demeaned / observations
    p_z = n * float(np.trace(long_run @ np.linalg.inv(moments)))

    adfvalues = import_optional(
        "statsmodels.tsa.adfvalues", "The Phillips-Ouliaris cointegration test"
    )
    p_value = float(adfvalues.mackinnonp(z_t, regression="c", N=2))
    critical_values = adfvalues.mackinnoncrit(N=2, regression="c", nobs=n)

    result.update(
        {
            "Phillips-Ouliaris Statistic": z_t,
            "P-Value": p_value,
            "Critical Value 1%": critical_values[0],
            "Critical Value 5%": critical_values[1],
            "Critical Value 10%": critical_values[2],
            "Cointegrated (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
            "Z-Alpha Statistic": z_alpha,
            "Pu Statistic": p_u,
            "Pz Statistic": p_z,
            "Lags Used": lags,
        }
    )

    return pd.Series(result)


def get_gregory_hansen_cointegration(
    series_a: pd.Series,
    series_b: pd.Series,
    regression: str = "c",
    max_lag: int | None = None,
    lags: int | None = None,
    trim: float = 0.15,
) -> pd.Series:
    """
    Calculate the Gregory-Hansen test: whether two series are cointegrated with one shift in
    their long-run relation at an unknown date, which the Engle-Granger test would read as no
    cointegration.

    The formula is as follows:

    - phi_t(tau) = 1 if t >= floor(T * tau)
    - phi_t(tau) = 0 if t < floor(T * tau)
    - A_t = mu_1 + mu_2 * phi_t(tau) + alpha * B_t + e_t
    - A_t = mu_1 + mu_2 * phi_t(tau) + beta * t + alpha * B_t + e_t
    - A_t = mu_1 + mu_2 * phi_t(tau) + alpha_1 * B_t + alpha_2 * B_t * phi_t(tau) + e_t
    - ADF_star = min(ADF(tau))
    - Z_{t,star} = min(Z_t(tau))
    - Z_{alpha,star} = min(Z_alpha(tau))

    The three regressions are the level shift, the level shift with trend and the regime
    shift. $$ADF_star$$, $$Z_{t,star}$$ and $$Z_{alpha,star}$$ (ADF*, Zt* and Z alpha*) are the smallest
    Augmented Dickey-Fuller statistic (without deterministic terms) and Phillips-Ouliaris
    $$Z_t$$ and $$Z_alpha$$ (see `get_phillips_ouliaris_residual_statistics`, truncation lag `lags`)
    of the residuals over every break date with $$tau$$ from `trim` to 1 - `trim`. The ADF lags
    are the number that minimises the AIC up to `max_lag` on the residuals of the regression
    without a break (as in `get_engle_granger_cointegration`), used for every break date.

    All three reject no cointegration when they are below the asymptotic critical values of
    Gregory and Hansen (1996) for one regressor; the paper gives no p-values. The rejection
    flag follows ADF*.

    For more information about the method, see the following paper:

    - Gregory, A.W. and Hansen, B.E. (1996). "Residual-Based Tests for Cointegration in Models
    with Regime Shifts." Journal of Econometrics, 70(1), 99-126.

    Also known as: Gregory-Hansen test, cointegration with a structural break, regime shift
    cointegration.

    Args:
        series_a (pd.Series): The dependent series.
        series_b (pd.Series): The independent series.
        regression (str, optional): The break model. Options are: "c" (level shift), "ct"
            (level shift with trend), "cs" (regime shift of the level and the slope). Defaults
            to "c".
        max_lag (int | None, optional): The largest number of lagged differences of the ADF
            lag search. Defaults to the Schwert (1989) rule, capped for short samples.
        lags (int | None, optional): The truncation lag of the Zt* and Zα* long-run variance.
            Defaults to the Schwert (1989) rule, capped for short samples.
        trim (float, optional): The fraction of observations left out of the break date search
            at each end. Must be in (0, 0.5). Defaults to 0.15.

    Returns:
        pd.Series: ADF* with the date of its break, the lags used, its 1%/5%/10% critical
        values and whether cointegration is found at the 5% level, then Zt* and Zα* with
        their 5% critical values.
    """
    if regression not in GREGORY_HANSEN_CRITICAL_VALUES:
        raise InvalidArgumentError(
            "regression must be 'c' (level shift), 'ct' (level shift with trend) or 'cs' "
            "(regime shift)."
        )
    if not 0 < trim < 0.5:  # noqa: PLR2004
        raise InvalidArgumentError("trim must be between 0 and 0.5, such as 0.15.")

    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    observations = len(dependent)
    critical_values = GREGORY_HANSEN_CRITICAL_VALUES[regression]

    result = {
        "Gregory-Hansen ADF Statistic": np.nan,
        "Break Date": np.nan,
        "Lags Used": np.nan,
        "Critical Value 1%": critical_values["ADF"][0],
        "Critical Value 5%": critical_values["ADF"][1],
        "Critical Value 10%": critical_values["ADF"][2],
        "Cointegrated (5%)": False,
        "Gregory-Hansen Zt Statistic": np.nan,
        "Zt Critical Value 5%": critical_values["ADF"][1],
        "Gregory-Hansen Z-Alpha Statistic": np.nan,
        "Z-Alpha Critical Value 5%": critical_values["Za"][1],
    }
    if observations < MINIMUM_TEST_OBSERVATIONS:
        return pd.Series(result)

    reason = get_degenerate_pair_reason(dependent, independent)
    if reason is not None:
        logger.warning("No Gregory-Hansen test: %s.", reason)
        return pd.Series(result)

    maximum = max_lag if max_lag is not None else default_max_lag(observations)
    lags = lags if lags is not None else default_max_lag(observations)
    first = max(int(np.floor(trim * observations)), 1)
    last = min(int(np.floor((1 - trim) * observations)), observations - 2)

    # One AIC lag search on the residuals without a break, reused for every break date as the
    # Zivot-Andrews test does: a search per break date costs a decomposition per date and
    # lag, which takes seconds per pair on daily data.
    design = np.column_stack([np.ones(observations), independent])
    static = dependent - design @ np.linalg.lstsq(design, dependent, rcond=None)[0]
    search = get_adf_regression(static, maximum, "n")
    if search is None:
        return pd.Series(result)
    used_lag = search[1]

    best = {"ADF": (np.inf, None), "Zt": np.inf, "Za": np.inf}
    for brk in range(first, last + 1):
        shift = (np.arange(observations) >= brk).astype(float)
        columns = [np.ones(observations), shift, independent]
        if regression == "ct":
            columns.append(np.arange(1.0, observations + 1))
        elif regression == "cs":
            columns.append(independent * shift)
        design = np.column_stack(columns)
        coefficients = np.linalg.lstsq(design, dependent, rcond=None)[0]
        residuals = dependent - design @ coefficients

        adf = get_dickey_fuller_statistic(residuals, used_lag)
        if adf < best["ADF"][0]:
            best["ADF"] = (adf, brk)
        z_alpha, z_t = get_phillips_ouliaris_residual_statistics(residuals, lags)
        best["Zt"] = min(best["Zt"], z_t)
        best["Za"] = min(best["Za"], z_alpha)

    statistic, break_position = best["ADF"]
    if break_position is None:
        return pd.Series(result)

    result.update(
        {
            "Gregory-Hansen ADF Statistic": statistic,
            "Break Date": aligned.index[break_position],
            "Lags Used": used_lag,
            "Cointegrated (5%)": bool(statistic < critical_values["ADF"][1]),
            "Gregory-Hansen Zt Statistic": best["Zt"],
            "Gregory-Hansen Z-Alpha Statistic": best["Za"],
        }
    )

    return pd.Series(result)


def get_cointegrating_regression_result(
    coefficients: np.ndarray, covariance: np.ndarray, long_run_variance: float, **extra
) -> pd.Series:
    """
    Calculate the summary of a cointegrating regression of one series on another: the
    intercept and slope with their standard errors and the t-statistic and two-sided normal
    p-value of the slope.

    Args:
        coefficients (np.ndarray): The intercept and the slope.
        covariance (np.ndarray): Their covariance matrix.
        long_run_variance (float): The long-run variance of the regression errors.
        **extra: Further rows, such as the lags used.

    Returns:
        pd.Series: The coefficients, standard errors, t-statistic, p-value and long-run
        variance.
    """
    stats = import_optional("scipy.stats", "A cointegrating regression")
    standard_errors = np.sqrt(np.diag(covariance))
    t_statistic = coefficients[1] / standard_errors[1]

    return pd.Series(
        {
            "Intercept": coefficients[0],
            "Slope": coefficients[1],
            "Intercept Standard Error": standard_errors[0],
            "Slope Standard Error": standard_errors[1],
            "Slope t-Statistic": t_statistic,
            "Slope P-Value": float(2 * stats.norm.sf(abs(t_statistic))),
            "Long-Run Variance": long_run_variance,
            **extra,
        }
    )


def get_dynamic_ols_design(
    dependent: np.ndarray, independent: np.ndarray, leads_lags: int, start: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the design of the Dynamic OLS regression: a constant, the regressor and its
    differences from `leads_lags` periods ahead to `leads_lags` periods back.

    Args:
        dependent (np.ndarray): The dependent series.
        independent (np.ndarray): The independent series.
        leads_lags (int): The number of leads and of lags of the differences.
        start (int): The observations left out at each end beyond the first, so that fits
            with fewer leads and lags share the sample of the largest.

    Returns:
        tuple[np.ndarray, np.ndarray]: The regressors and the dependent values.
    """
    differences = np.diff(independent, prepend=np.nan)
    rows = np.arange(start + 1, len(dependent) - start)
    columns = [np.ones(len(rows)), independent[rows]]
    columns += [differences[rows - lag] for lag in range(-leads_lags, leads_lags + 1)]

    return np.column_stack(columns), dependent[rows]


def get_dynamic_ols(
    series_a: pd.Series,
    series_b: pd.Series,
    leads_lags: int | None = None,
    bandwidth: int | None = None,
) -> pd.Series:
    """
    Calculate the Dynamic OLS (DOLS) cointegrating regression of Stock and Watson (1993): the
    long-run slope of one series on another, made efficient by adding leads and lags of the
    differenced regressor, with standard errors that are valid in a cointegrated system.

    The formula is as follows:

    - A_t = alpha + beta * B_t + sum(j=-p..p, gamma_j * Delta B(t-j)) + e_t
    - cov(hat(alpha), hat(beta)) = hat(omega)^2 * (X' * X)^(-1)

    fitted by OLS on the observations that have every lead and lag, with p = `leads_lags`,
    or the p from 0 to $$floor(T^(1/3))$$ that minimises the BIC, every p fitted on the sample of
    the largest. The covariance covers the intercept and slope, with $$hat(omega)^2$$ the
    Newey-West long-run variance of the residuals (truncation lag `bandwidth`).

    For more information about the method, see the following paper:

    - Stock, J.H. and Watson, M.W. (1993). "A Simple Estimator of Cointegrating Vectors in
    Higher Order Integrated Systems." Econometrica, 61(4), 783-820.

    Also known as: DOLS, dynamic OLS, Stock-Watson estimator, leads and lags estimator.

    Referenced against:
    - arch, DynamicOLS: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.DynamicOLS.html

    Args:
        series_a (pd.Series): The dependent series.
        series_b (pd.Series): The independent series.
        leads_lags (int | None, optional): The number of leads and of lags of ΔB. Defaults to
            None, chosen by the BIC.
        bandwidth (int | None, optional): The truncation lag of the long-run variance.
            Defaults to None, the Schwert (1989) rule capped for short samples.

    Returns:
        pd.Series: The intercept and slope, their standard errors, the slope's t-statistic
        and p-value, the long-run variance and the leads and lags used.
    """
    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    observations = len(dependent)
    if observations < MINIMUM_TEST_OBSERVATIONS:
        raise ValueError("Too few observations for the regression.")

    if leads_lags is None:
        maximum = int(observations ** (1 / 3))
        criteria = []
        for leads in range(maximum + 1):
            exog, endog = get_dynamic_ols_design(dependent, independent, leads, maximum)
            residuals = endog - exog @ np.linalg.lstsq(exog, endog, rcond=None)[0]
            criteria.append(
                len(endog) * np.log(residuals @ residuals / len(endog))
                + exog.shape[1] * np.log(len(endog))
            )
        leads_lags = int(np.argmin(criteria))

    exog, endog = get_dynamic_ols_design(dependent, independent, leads_lags, leads_lags)
    coefficients = np.linalg.lstsq(exog, endog, rcond=None)[0]
    residuals = endog - exog @ coefficients
    bandwidth = bandwidth if bandwidth is not None else default_max_lag(len(endog))
    long_run_variance = newey_west_long_run_variance(residuals, bandwidth)
    covariance = long_run_variance * np.linalg.inv(exog.T @ exog)[:2, :2]

    return get_cointegrating_regression_result(
        coefficients[:2],
        covariance,
        long_run_variance,
        **{"Leads and Lags": leads_lags, "Bandwidth": bandwidth},
    )


def get_fully_modified_ols(
    series_a: pd.Series,
    series_b: pd.Series,
    method: str = "fully_modified_ols",
    bandwidth: int | None = None,
) -> pd.Series:
    """
    Calculate the Fully Modified OLS (FMOLS) of Phillips and Hansen (1990) or the Canonical
    Cointegrating Regression (CCR) of Park (1992): the long-run slope of one series on another,
    corrected for the correlation between the regression errors and the regressor's shocks.

    Both start from the static regression $$A_t = alpha + beta * B_t + u_t$$ and $$w_t$$, the pair of
    $$hat(u_t)$$ and $$Delta B_t$$ for t from 2 to T, with $$n = T - 1$$, and the Bartlett-weighted
    (truncation lag $$l = `bandwidth`$$) moments:

    - Σ̂ = Σwₜwₜ' / n, Λ̂ = Σ(s=1..l) (1 - s / (l + 1))·Σₜ wₜ₋ₛwₜ' / n
    - Ω̂ = Σ̂ + Λ̂ + Λ̂' (the long-run covariance) and Δ̂ = Σ̂ + Λ̂ (the one-sided one)
    - ω̂₁₁.₂ = ω̂₁₁ - ω̂₁₂² / ω̂₂₂, the long-run variance of uₜ given the regressor's shocks

    The formula for the Fully Modified OLS is as follows:

    - A_{plus,t} = A_t - (hat(omega_{1,2}) / hat(omega_{2,2})) * Delta B_t
    - hat(delta_plus) = hat(Delta_{2,1}) - hat(Delta_{2,2}) * hat(omega_{2,1}) / hat(omega_{2,2})
    - hat(theta) = (Z' * Z)^(-1) * (Z' * A_plus - n * e_2 * hat(delta_plus))
    - cov(hat(theta)) = omega_c * (Z' * Z)^(-1)
    - omega_c = hat(omega_{1,1}) - hat(omega_{1,2}) * hat(omega_{2,2})^(-1) * hat(omega_{2,1})

    with $$hat(theta)$$ the vector of $$hat(alpha)$$ and $$hat(beta)$$, $$Z_t$$ the row of 1 and $$B_t$$,
    $$e_2$$ the vector of 0 and 1, and $$hat(omega_{i,j})$$ and $$hat(Delta_{i,j})$$ the elements of the
    long-run and one-sided long-run covariances.

    The formula for the Canonical Cointegrating Regression is as follows:

    - B_{star,t} = B_t - G' * w_t
    - G = hat(Sigma)^(-1) * hat(Gamma_2)
    - A_{star,t} = A_t - H' * w_t
    - H = G * hat(beta_OLS) + e_2 * hat(omega_{1,2}) / hat(omega_{2,2})
    - hat(theta) = (Z_star' * Z_star)^(-1) * Z_star' * A_star
    - cov(hat(theta)) = omega_c * (Z_star' * Z_star)^(-1)

    with $$hat(Gamma_2)$$ the second column of $$hat(Delta)'$$, the vector of $$hat(Delta_{2,1})$$ and
    $$hat(Delta_{2,2})$$, $$e_2$$ the vector of 0 and 1, $$Z_{star,t}$$ the row of 1 and $$B_{star,t}$$, and
    $$hat(theta)$$ the vector of $$hat(alpha)$$ and $$hat(beta)$$, the OLS regression of $$A_star$$ on
    $$Z_star$$.

    For more information about the methods, see the following papers:

    - Phillips, P.C.B. and Hansen, B.E. (1990). "Statistical Inference in Instrumental
    Variables Regression with $$I(1)$$ Processes." Review of Economic Studies, 57(1), 99-125.
    - Park, J.Y. (1992). "Canonical Cointegrating Regressions." Econometrica, 60(1),
    119-143.

    Also known as: FMOLS, fully modified OLS, CCR, canonical cointegrating regression.

    Referenced against:
    - arch, FullyModifiedOLS: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.FullyModifiedOLS.html
    - arch, CanonicalCointegratingReg: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.cointegration.CanonicalCointegratingReg.html

    Args:
        series_a (pd.Series): The dependent series.
        series_b (pd.Series): The independent series.
        method (str, optional): The estimator. Options are: "fully_modified_ols" (Fully
            Modified OLS), "canonical_cointegrating_regression" (Canonical Cointegrating
            Regression). Defaults to "fully_modified_ols".
        bandwidth (int | None, optional): The truncation lag l. Defaults to None, the Schwert
            (1989) rule capped for short samples.

    Returns:
        pd.Series: The intercept and slope, their standard errors, the slope's t-statistic
        and p-value, the long-run variance ω̂₁₁.₂ and the bandwidth.
    """
    if method not in ("fully_modified_ols", "canonical_cointegrating_regression"):
        raise InvalidArgumentError(
            "method must be 'fully_modified_ols' or 'canonical_cointegrating_regression'."
        )

    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    observations = len(dependent)
    if observations < MINIMUM_TEST_OBSERVATIONS:
        raise ValueError("Too few observations for the regression.")

    bandwidth = bandwidth if bandwidth is not None else default_max_lag(observations)
    design = np.column_stack([np.ones(observations), independent])
    static = np.linalg.lstsq(design, dependent, rcond=None)[0]
    shocks = np.column_stack([(dependent - design @ static)[1:], np.diff(independent)])
    n = len(shocks)

    contemporaneous = shocks.T @ shocks / n
    one_sided = np.zeros((2, 2))
    for lag in range(1, bandwidth + 1):
        one_sided += (1 - lag / (bandwidth + 1)) * (shocks[:-lag].T @ shocks[lag:]) / n
    long_run = contemporaneous + one_sided + one_sided.T
    one_sided_total = contemporaneous + one_sided
    conditional = long_run[0, 0] - long_run[0, 1] ** 2 / long_run[1, 1]

    regressors = design[1:]
    if method == "fully_modified_ols":
        modified = dependent[1:] - long_run[0, 1] / long_run[1, 1] * shocks[:, 1]
        bias = (
            one_sided_total[1, 0]
            - one_sided_total[1, 1] * long_run[1, 0] / long_run[1, 1]
        )
        moments = regressors.T @ regressors
        coefficients = np.linalg.solve(
            moments, regressors.T @ modified - n * np.array([0.0, bias])
        )
    else:
        transform = np.linalg.solve(contemporaneous, one_sided_total[1, :])
        transformed_regressor = independent[1:] - shocks @ transform
        transformed_dependent = dependent[1:] - shocks @ (
            transform * static[1] + np.array([0.0, long_run[0, 1] / long_run[1, 1]])
        )
        regressors = np.column_stack([np.ones(n), transformed_regressor])
        moments = regressors.T @ regressors
        coefficients = np.linalg.solve(moments, regressors.T @ transformed_dependent)

    return get_cointegrating_regression_result(
        coefficients,
        conditional * np.linalg.inv(moments),
        conditional,
        **{"Bandwidth": bandwidth},
    )


# Pesaran, Shin and Smith (2001), Tables CI and CII: the asymptotic lower (all regressors I(0))
# and upper (all I(1)) bounds of the F- and t-statistics at 10%, 5% and 1% with one regressor
# (k = 1), for case III (unrestricted intercept, no trend, "c") and case V (unrestricted
# intercept and trend, "ct").
ARDL_BOUNDS = {
    "c": {
        "F": ((4.04, 4.78), (4.94, 5.73), (6.84, 7.84)),
        "t": ((-2.57, -2.91), (-2.86, -3.22), (-3.43, -3.82)),
    },
    "ct": {
        "F": ((5.59, 6.26), (6.56, 7.30), (8.74, 9.63)),
        "t": ((-3.13, -3.40), (-3.41, -3.69), (-3.96, -4.26)),
    },
}


def get_ardl_design(
    dependent: np.ndarray,
    independent: np.ndarray,
    lags: int,
    exogenous_lags: int,
    start: int,
    regression: str = "c",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the design of the conditional error correction form of an $$ARDL(p, q)$$ model:
    the deterministic terms, both lagged levels and the lagged differences.

    The columns are the constant, [the trend], yₜ₋₁, xₜ₋₁, Δyₜ₋₁..Δyₜ₋₍ₚ₋₁₎ and Δxₜ..Δxₜ₋₍q₋₁₎, for
    t = `start` + 1..T - 1 (0-indexed), so that fits with smaller orders share a sample.

    Args:
        dependent (np.ndarray): The dependent series y.
        independent (np.ndarray): The independent series x.
        lags (int): The order p of the dependent series, at least 1.
        exogenous_lags (int): The order q of the independent series, at least 1.
        start (int): The first observation, at least max(p, q).
        regression (str, optional): The deterministic terms. Options are: "c" (constant),
            "ct" (constant and trend). Defaults to "c".

    Returns:
        tuple[np.ndarray, np.ndarray]: The regressors and Δyₜ.
    """
    rows = np.arange(start, len(dependent))
    dependent_differences = np.diff(dependent, prepend=np.nan)
    independent_differences = np.diff(independent, prepend=np.nan)
    columns = [np.ones(len(rows))]
    if regression == "ct":
        columns.append(rows.astype(float))
    columns += [dependent[rows - 1], independent[rows - 1]]
    columns += [dependent_differences[rows - lag] for lag in range(1, lags)]
    columns += [independent_differences[rows - lag] for lag in range(exogenous_lags)]

    return np.column_stack(columns), dependent_differences[rows]


def get_ardl_bounds_test(
    series_a: pd.Series,
    series_b: pd.Series,
    regression: str = "c",
    lags: int | None = None,
    exogenous_lags: int | None = None,
    max_lag: int = 4,
) -> pd.Series:
    """
    Calculate the ARDL bounds test of Pesaran, Shin and Smith (2001): whether a long-run
    relation runs from one series to another, valid whether the regressor is stationary,
    integrated or mutually cointegrated.

    The formula is as follows:

    - Delta y_t = c_0 + c_1 * t + pi_y * y(t-1) + pi_x * x(t-1) + S_{y,t} + S_{x,t} + u_t
    - S_{y,t} = sum(i=1..p-1, phi_i * Delta y(t-i))
    - S_{x,t} = sum(j=0..q-1, psi_j * Delta x(t-j))
    - F = ((SSR_restricted - SSR) / 2) / (SSR / (n - k))
    - t = hat(pi_y) / SE(hat(pi_y))
    - theta = -hat(pi_x) / hat(pi_y)

    The first line is the conditional error correction form of an $$ARDL(p, q)$$, fitted by OLS,
    with the trend $$c_1 * t$$ only when one is included. p and q are `lags` and
    `exogenous_lags`, or the pair from 1 to `max_lag` that minimises the AIC, every pair
    fitted on the same sample. F is the Wald F-statistic of $$pi_y = 0$$ and $$pi_x = 0$$, with the
    restricted regression leaving out $$y(t-1)$$ and $$x(t-1)$$. theta is the long-run coefficient
    of x and $$hat(pi_y)$$ the speed of adjustment.

    The F-statistic is compared with the asymptotic bounds of Pesaran, Shin and Smith (2001)
    for one regressor: above the upper ($$I(1)$$) bound a long-run relation exists, below the lower
    ($$I(0)$$) bound it does not, and in between the test is inconclusive. The t-statistic of
    π̂_y has its own bounds, which guard against a degenerate relation (π_y = 0 while π_x ≠ 0).

    For more information about the method, see the following papers:

    - Pesaran, M.H., Shin, Y. and Smith, R.J. (2001). "Bounds Testing Approaches to the
    Analysis of Level Relationships." Journal of Applied Econometrics, 16(3), 289-326.
    - Pesaran, M.H. and Shin, Y. (1999). "An Autoregressive Distributed Lag Modelling
    Approach to Cointegration Analysis." In Strøm, S. (ed.), Econometrics and Economic
    Theory in the 20th Century, Cambridge University Press.

    Also known as: ARDL bounds test, PSS bounds test, ARDL cointegration, UECM, conditional
    error correction model.

    Referenced against:
    - statsmodels, UECMResults.bounds_test: https://www.statsmodels.org/stable/generated/statsmodels.tsa.ardl.UECMResults.bounds_test.html

    Args:
        series_a (pd.Series): The dependent series y.
        series_b (pd.Series): The independent series x.
        regression (str, optional): The deterministic terms. Options are: "c" (unrestricted
            constant, case III), "ct" (unrestricted constant and trend, case V). Defaults to
            "c".
        lags (int | None, optional): The order p of y. Defaults to None, chosen by the AIC.
        exogenous_lags (int | None, optional): The order q of x. Defaults to None, chosen by
            the AIC.
        max_lag (int, optional): The largest order the AIC search tries. Defaults to 4.

    Returns:
        pd.Series: The F-statistic with its 5% lower and upper bounds, the t-statistic with
        its 5% bounds, the bounds decision at 5% ("Cointegrated", "Not Cointegrated" or
        "Inconclusive"), the speed of adjustment π̂_y, the long-run coefficient θ and the
        orders p and q. The statistics, the decision and the orders are NaN, with a logged
        warning, when either series is constant or the two are exactly collinear.
    """
    if regression not in ARDL_BOUNDS:
        raise InvalidArgumentError(
            "regression must be 'c' (constant, case III) or 'ct' (constant and trend, case V)."
        )

    aligned = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
    dependent = aligned.iloc[:, 0].to_numpy(dtype=float)
    independent = aligned.iloc[:, 1].to_numpy(dtype=float)
    if len(dependent) < MINIMUM_TEST_OBSERVATIONS + max_lag:
        raise ValueError("Too few observations for the test.")

    bounds = ARDL_BOUNDS[regression]
    lower, upper = bounds["F"][1]
    t_lower, t_upper = bounds["t"][1]

    reason = get_degenerate_pair_reason(dependent, independent)
    if reason is not None:
        logger.warning("No ARDL bounds test: %s.", reason)
        return pd.Series(
            {
                "F Statistic": np.nan,
                "F Lower Bound 5%": lower,
                "F Upper Bound 5%": upper,
                "t Statistic": np.nan,
                "t Lower Bound 5%": t_lower,
                "t Upper Bound 5%": t_upper,
                "Bounds Decision (5%)": np.nan,
                "Speed of Adjustment": np.nan,
                "Long-Run Coefficient": np.nan,
                "Lags (Dependent)": np.nan,
                "Lags (Independent)": np.nan,
            }
        )

    if lags is None or exogenous_lags is None:
        candidates = [
            (p, q)
            for p in ([lags] if lags is not None else range(1, max_lag + 1))
            for q in (
                [exogenous_lags]
                if exogenous_lags is not None
                else range(1, max_lag + 1)
            )
        ]
        start = max(max(pair) for pair in candidates)
        criteria = []
        for p, q in candidates:
            exog, endog = get_ardl_design(
                dependent, independent, p, q, start, regression
            )
            residuals = endog - exog @ np.linalg.lstsq(exog, endog, rcond=None)[0]
            criteria.append(
                len(endog) * np.log(residuals @ residuals / len(endog))
                + 2 * exog.shape[1]
            )
        lags, exogenous_lags = candidates[int(np.argmin(criteria))]

    exog, endog = get_ardl_design(
        dependent,
        independent,
        lags,
        exogenous_lags,
        max(lags, exogenous_lags),
        regression,
    )
    observations, parameters = exog.shape
    coefficients = np.linalg.lstsq(exog, endog, rcond=None)[0]
    residuals = endog - exog @ coefficients
    residual_sum = float(residuals @ residuals)

    level = 2 if regression == "ct" else 1
    restricted = np.delete(exog, [level, level + 1], axis=1)
    restricted_residuals = (
        endog - restricted @ np.linalg.lstsq(restricted, endog, rcond=None)[0]
    )
    variance = residual_sum / (observations - parameters)
    f_statistic = (
        float(restricted_residuals @ restricted_residuals) - residual_sum
    ) / (2 * variance)
    standard_error = np.sqrt(variance * np.linalg.inv(exog.T @ exog)[level, level])
    adjustment = coefficients[level]
    t_statistic = adjustment / standard_error

    if f_statistic > upper and t_statistic < t_upper:
        decision = "Cointegrated"
    elif f_statistic < lower or t_statistic > t_lower:
        decision = "Not Cointegrated"
    else:
        decision = "Inconclusive"

    return pd.Series(
        {
            "F Statistic": f_statistic,
            "F Lower Bound 5%": lower,
            "F Upper Bound 5%": upper,
            "t Statistic": t_statistic,
            "t Lower Bound 5%": t_lower,
            "t Upper Bound 5%": t_upper,
            "Bounds Decision (5%)": decision,
            "Speed of Adjustment": adjustment,
            "Long-Run Coefficient": -coefficients[level + 1] / adjustment,
            "Lags (Dependent)": lags,
            "Lags (Independent)": exogenous_lags,
        }
    )


def get_johansen_moments(
    data: np.ndarray, det_order: int = 0, lags: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Calculate the product moment matrices of the Johansen reduced rank regression: the
    covariances of the differences and the lagged levels, both corrected for the lagged
    differences and the deterministic terms.

    The formula is as follows:

    - S_{i,j} = sum(t=1..T, R_{i,t} * R_{j,t}') / T

    with $$R_{0,t}$$ and $$R_{1,t}$$ the residuals of $$Delta Y_t$$ and $$Y(t-1)$$ on the lagged
    differences $$Delta Y(t-1)$$ to $$Delta Y(t-k)$$ and the deterministic terms (none, a constant or
    a constant and trend), $$k = `lags`$$, and T the observations of the regression.

    Args:
        data (np.ndarray): The levels, shape `(observations, series)`.
        det_order (int, optional): The deterministic terms. Options are: -1 (none), 0
            (constant), 1 (constant and trend). Defaults to 0.
        lags (int, optional): The number of lagged differences k. Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, int]: S₀₀, S₀₁, S₁₁ and T.
    """
    differences = np.diff(data, axis=0)
    observations = len(differences) - lags
    regressors = [
        differences[lags - lag : len(differences) - lag] for lag in range(1, lags + 1)
    ]
    if det_order >= 0:
        regressors.append(np.ones((observations, 1)))
    if det_order >= 1:
        regressors.append(np.arange(1.0, observations + 1)[:, None])

    current = differences[lags:]
    levels = data[lags : len(data) - 1]
    if regressors:
        design = np.column_stack(regressors)
        current = current - design @ np.linalg.lstsq(design, current, rcond=None)[0]
        levels = levels - design @ np.linalg.lstsq(design, levels, rcond=None)[0]

    return (
        current.T @ current / observations,
        current.T @ levels / observations,
        levels.T @ levels / observations,
        observations,
    )


def get_reduced_rank_eigenvalues(
    s00: np.ndarray, s01: np.ndarray, s11: np.ndarray
) -> np.ndarray:
    """
    Calculate the eigenvalues of the Johansen reduced rank regression, the squared canonical
    correlations between the corrected differences and lagged levels, from largest to
    smallest.

    The formula is as follows:

    - Det(lambda * S_{1,1} - S_{1,0} * S_{0,0}^(-1) * S_{0,1}) = 0

    with Det the determinant; the eigenvalues $$lambda$$ are its solutions.

    Args:
        s00 (np.ndarray): S₀₀.
        s01 (np.ndarray): S₀₁.
        s11 (np.ndarray): S₁₁.

    Returns:
        np.ndarray: The eigenvalues, largest first.
    """
    product = np.linalg.solve(s11, s01.T @ np.linalg.solve(s00, s01))

    return np.sort(np.real(np.linalg.eigvals(product)))[::-1]


def get_johansen_restriction_test(
    data: pd.DataFrame,
    rank: int | None = None,
    det_order: int = 0,
    lags: int = 1,
) -> pd.DataFrame:
    """
    Calculate the Johansen likelihood ratio tests of two restrictions per series, given the
    cointegration rank: whether the series can be left out of the long-run relations
    (exclusion) and whether it does not adjust to them (weak exogeneity).

    In the VECM $$Delta Y_t = alpha * beta' * Y(t-1) + sum(i=1..k, Gamma_i * Delta Y(t-i)) + mu + epsilon_t$$
    with rank r, $$beta$$ holds the long-run relations and $$alpha$$ the speed at which each series
    corrects deviations from them. A zero row of $$beta$$ means a series is not part of any
    relation; a zero row of $$alpha$$ means it does not adjust, so that the others do the
    correcting and it leads.

    The formula is as follows:

    - Det(lambda_U * S_{1,1} - S_{1,0} * S_{0,0}^(-1) * S_{0,1}) = 0
    - Det(lambda_R * H' * S_{1,1} * H - H' * S_{1,0} * S_{0,0}^(-1) * S_{0,1} * H) = 0
    - LR = T * sum(j=1..r, ln((1 - lambda_{R,j}) / (1 - lambda_{U,j})))

    with $$lambda_{U,1}$$ to $$lambda_{U,N}$$ the eigenvalues, in descending order, of the unrestricted
    reduced rank regression (see `get_reduced_rank_eigenvalues`), $$S_{0,0}$$, $$S_{0,1}$$ and $$S_{1,1}$$ from
    `get_johansen_moments` and Det the determinant. The second line is the exclusion of
    series i ($$beta = H * phi$$, H the identity without column i). For the weak exogeneity of
    series i ($$alpha = A * psi$$, A the identity without column i and its complement $$e_i$$), the
    restricted eigenvalues $$lambda_R$$ solve the first problem with $$S_{0,0}$$, $$S_{0,1}$$ and $$S_{1,1}$$
    replaced by $$A' * S_{0,0} * A$$, $$A' * S_{0,1}$$ and $$S_{1,1}$$, each corrected for the
    differences of series i. LR is chi-squared with r degrees of freedom under the
    restriction.

    For more information about the method, see the following papers:

    - Johansen, S. and Juselius, K. (1990). "Maximum Likelihood Estimation and Inference on
    Cointegration — With Applications to the Demand for Money." Oxford Bulletin of
    Economics and Statistics, 52(2), 169-210.
    - Johansen, S. (1991). "Estimation and Hypothesis Testing of Cointegration Vectors in
    Gaussian Vector Autoregressive Models." Econometrica, 59(6), 1551-1580.

    Also known as: weak exogeneity test, exclusion test, alpha restriction, beta restriction,
    Johansen restriction test, long-run exclusion.

    Args:
        data (pd.DataFrame): A DataFrame with one column per series (levels), at least 2
            columns.
        rank (int | None, optional): The cointegration rank r. Defaults to None, the rank of
            the Johansen trace test at 5%.
        det_order (int, optional): The deterministic terms. Options are: -1 (none), 0
            (unrestricted constant), 1 (constant and trend). Defaults to 0.
        lags (int, optional): The number of lagged differences k. Defaults to 1.

    Returns:
        pd.DataFrame: Per series, the rank, the exclusion and weak exogeneity LR statistics,
        their χ² p-values and whether each restriction is rejected at the 5% level.
    """
    if det_order not in (-1, 0, 1):
        raise InvalidArgumentError(
            "det_order must be one of -1 (none), 0 (constant) or 1 (constant and trend)."
        )

    aligned = data.dropna()
    number_of_series = aligned.shape[1]
    if number_of_series < JOHANSEN_MINIMUM_NUMBER_OF_SERIES:
        raise InvalidArgumentError(
            "data must have at least 2 columns (series) -- the Johansen tests need at "
            "least 2 series."
        )

    if rank is None:
        trace = get_johansen_cointegration(aligned, det_order=det_order, lags=lags)
        rejected = trace["Reject (Trace, 5%)"].to_numpy()
        rank = int(np.argmin(rejected)) if not rejected.all() else number_of_series

    if not 1 <= rank < number_of_series:
        raise InvalidArgumentError(
            f"The restriction tests need a cointegration rank between 1 and "
            f"{number_of_series - 1}, not {rank}: with rank 0 there is no long-run relation "
            "to restrict and with full rank every series is stationary."
        )

    s00, s01, s11, observations = get_johansen_moments(
        aligned.to_numpy(dtype=float), det_order, lags
    )
    unrestricted = get_reduced_rank_eigenvalues(s00, s01, s11)[:rank]
    stats = import_optional("scipy.stats", "The Johansen restriction tests")

    rows = {}
    for position, name in enumerate(aligned.columns):
        keep = np.delete(np.eye(number_of_series), position, axis=1)
        excluded = get_reduced_rank_eigenvalues(s00, s01 @ keep, keep.T @ s11 @ keep)[
            :rank
        ]

        # Weak exogeneity: condition on the differences of the series itself (A⊥ = eᵢ).
        own = slice(position, position + 1)
        weight = s00[:, own] / s00[own, own]
        conditioned_s00 = keep.T @ (s00 - weight @ s00[own, :]) @ keep
        conditioned_s01 = keep.T @ (s01 - weight @ s01[own, :])
        conditioned_s11 = s11 - s01[own, :].T @ s01[own, :] / s00[own, own]
        exogenous = get_reduced_rank_eigenvalues(
            conditioned_s00, conditioned_s01, conditioned_s11
        )[:rank]

        exclusion = observations * float(
            np.sum(np.log((1 - excluded) / (1 - unrestricted)))
        )
        exogeneity = observations * float(
            np.sum(np.log((1 - exogenous) / (1 - unrestricted)))
        )
        exclusion_p = float(stats.chi2.sf(exclusion, rank))
        exogeneity_p = float(stats.chi2.sf(exogeneity, rank))
        rows[name] = {
            "Rank": rank,
            "Exclusion Statistic": exclusion,
            "Exclusion P-Value": exclusion_p,
            "Reject Exclusion (5%)": bool(exclusion_p < SIGNIFICANCE_LEVEL),
            "Weak Exogeneity Statistic": exogeneity,
            "Weak Exogeneity P-Value": exogeneity_p,
            "Reject Weak Exogeneity (5%)": bool(exogeneity_p < SIGNIFICANCE_LEVEL),
        }

    return pd.DataFrame(rows).T.infer_objects()
