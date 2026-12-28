"""Unit Root Model"""

__docformat__ = "google"

import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd

from financetoolkit.econometrics.helpers import import_optional, is_singular_design
from financetoolkit.econometrics.least_squares_model import fit_least_squares
from financetoolkit.utilities.error_model import InvalidArgumentError
from financetoolkit.utilities.statistics_model import newey_west_long_run_variance

# The conventional 5% significance level used for the boolean "reject" flags.
SIGNIFICANCE_LEVEL = 0.05

# The fewest observations a unit root or cointegration test runs on. On a handful of points
# the test regression fits almost perfectly, so the statistic rejects or accepts at random
# (Engle-Granger on four yearly points reports cointegration at p = 0.0015). Shorter series
# return NaN.
MINIMUM_TEST_OBSERVATIONS = 10


def default_max_lag(observations: int) -> int:
    """
    Calculate the largest lag the automatic lag search of a unit root or cointegration test
    may try.

    statsmodels' default, $$12 * (n / 100)^(1 / 4)$$ (Schwert, 1989), leaves a short sample
    with more lagged differences than it can estimate: 16 quarterly observations allow 8
    lags, which leaves the test regression nearly without degrees of freedom and can return
    a statistic of 0 with a p-value near 1. The search is therefore capped at $$floor((n - 5) / 3)$$,
    which leaves 16 observations 3 lags; from about 35 observations on the cap no longer
    binds and statsmodels' default applies.

    Args:
        observations (int): The number of observations in the series.

    Returns:
        int: The maximum lag.
    """
    schwert = int(np.ceil(12 * (observations / 100) ** (1 / 4)))

    return max(0, min(schwert, (observations - 5) // 3))


def get_adf_regression(
    values: np.ndarray, max_lag: int, regression: str = "c"
) -> tuple[float, int, int, float] | None:
    """
    Calculate the statistic of the Augmented Dickey-Fuller test with the lag chosen by the
    Akaike Information Criterion, from one QR decomposition for the whole lag search.

    It gives the lag and statistic of statsmodels' adfuller with its AIC lag search.

    statsmodels fits a regression for every candidate lag 0 to `max_lag` on the common
    sample (the observations left after the largest lag), each through a pseudo-inverse.
    Those regressions use the first columns of one design, ordered as the deterministic
    terms, the lagged level and the lagged differences 1 to `max_lag`. With $$X = Q * R$$ for the K
    columns and $$z = Q' * Delta y$$, the residual sum of squares of the first p columns adds the
    squares of the remaining elements of z to the residual sum of squares $$RSS_K$$ of all of them:

    - RSS_p = RSS_K + sum(i=p+1..K, z_i^2)

    so one decomposition gives all of them, and with them the AIC of every lag:

    - AIC_p = n x (ln(2 x pi) + ln(RSS_p / n) + 1) + 2 x p

    The chosen lag (the smallest with the lowest AIC) is refitted on its own, longer
    sample, with the lagged level as the last column, where its t-statistic is
    $$z_last * sign(R_last) / sigma$$, with $$sigma^2 = RSS / (n - p)$$.

    Referenced against:
    - statsmodels, adfuller: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html

    Args:
        values (np.ndarray): The series, without missing values.
        max_lag (int): The largest lag the search tries.
        regression (str, optional): The deterministic terms. Options are: "n" (none), "c"
            (constant), "ct" (constant and trend). Defaults to "c".

    Returns:
        tuple[float, int, int, float] | None: The ADF statistic, the lag used, the number of
        observations of the test regression and the AIC of that lag. None when statsmodels
        would refuse the lag range, a column of the design is constant or the design is
        (nearly) singular, cases left to statsmodels.
    """
    values = np.asarray(values, dtype=float)
    observations = len(values)
    trends = 0 if regression == "n" else len(regression)

    if max_lag < 0 or max_lag > observations // 2 - trends - 1:
        return None

    differences = np.diff(values)

    def design(lags: int, level_last: bool) -> tuple[np.ndarray, np.ndarray]:
        rows = observations - 1 - lags
        deterministic = [np.ones(rows), np.arange(1.0, rows + 1)][:trends]
        level = [values[lags : observations - 1]]
        lagged = [
            differences[lags - lag : observations - 1 - lag]
            for lag in range(1, lags + 1)
        ]  # noqa: E501
        columns = (
            deterministic + lagged + level
            if level_last
            else deterministic + level + lagged
        )
        return np.column_stack(columns), differences[lags:]

    def decompose(exog: np.ndarray, endog: np.ndarray):
        # A constant level or lagged difference duplicates the constant, which statsmodels
        # skips when adding the trend; such series go to statsmodels.
        if np.any(np.ptp(exog[:, trends:], axis=0) == 0):
            return None
        q, r = np.linalg.qr(exog)
        if is_singular_design(r):
            return None
        projection = q.T @ endog
        residual = endog - q @ projection
        return r, projection, residual @ residual

    exog, endog = design(max_lag, level_last=False)
    decomposition = decompose(exog, endog)
    if decomposition is None:
        return None
    _, projection, base = decomposition

    rows = len(endog)
    columns = trends + 1 + np.arange(max_lag + 1)
    # The squares of z beyond the first p columns, for p = trends + 1 to trends + 1 + max_lag.
    tail = np.concatenate([np.cumsum((projection**2)[::-1])[::-1], [0.0]])
    residual_sums = base + tail[columns]
    criteria = (
        rows * (np.log(2 * np.pi) + np.log(residual_sums / rows) + 1) + 2 * columns
    )
    used_lag = int(np.argmin(criteria))

    exog, endog = design(used_lag, level_last=True)
    decomposition = decompose(exog, endog)
    if decomposition is None or len(endog) <= exog.shape[1]:
        return None
    r, projection, residual_sum = decomposition
    sigma = np.sqrt(residual_sum / (len(endog) - exog.shape[1]))
    statistic = projection[-1] * np.sign(r[-1, -1]) / sigma

    return float(statistic), used_lag, len(endog), float(criteria[used_lag])


def get_augmented_dickey_fuller(
    series: pd.Series, max_lag: int | None = None, regression: str = "c"
) -> pd.Series:
    """
    Calculate the Augmented Dickey-Fuller (ADF) test: whether a series has a unit root, so
    that it wanders like a random walk, or is stationary and reverts to its mean.

    The test gives the results of statsmodels' adfuller, with the lag search of
    `get_adf_regression` (the same lag and statistic from one decomposition) and statsmodels'
    MacKinnon p-values and critical values.

    The test regresses the first difference of the series on its own lagged level and
    `p` lags of its own first difference:

    - dy_t = gamma * y_(t-1) + SUM(delta_i * dy_(t-i)) + [constant] + [trend] + e_t

    The null hypothesis is that the series has a unit root (is a random walk, i.e. not
    mean-reverting); the alternative is that it is stationary. The test statistic is
    the t-statistic on `gamma`; unlike a regular t-statistic it does not follow a
    Student-T distribution, so it must be compared against Dickey-Fuller specific
    critical values rather than a standard significance table.

    The number of lags `p` is always chosen automatically by minimizing the Akaike
    Information Criterion (AIC) across candidate lag lengths; `max_lag` only caps the
    upper end of the range that search considers.

    For more information about the method, see the following paper:

    - Dickey, D.A. and Fuller, W.A. (1979). "Distribution of the Estimators for
    Autoregressive Time Series with a Unit Root." Journal of the American Statistical
    Association, 74(366a), 427-431.

    Also known as: ADF test, unit root test, stationarity test.

    Referenced against:
    - statsmodels, adfuller: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        max_lag (int, optional): The maximum number of lagged differences to consider. Defaults to the
        Schwert (1989) rule of thumb, ceil(12 * (n / 100) ** 0.25), capped at (n - 5) // 3 so that
        short samples keep enough degrees of freedom.
        regression (str, optional): Which deterministic terms to include. Options are: "n"
        (none), "c" (constant), "ct" (constant and trend). Defaults to "c".

    Returns:
        pd.Series: The ADF statistic, its p-value, the number of lags used, the number of
        observations used, the 1%/5%/10% critical values, and whether the unit root is rejected
        at the 5% level.

    Raises:
        ValueError: If `regression` is not one of "n", "c" or "ct".
    """
    if regression not in ["n", "c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'n' (no constant), 'c' (constant), or 'ct' (constant and trend)."
        )

    values = series.dropna().to_numpy()
    stattools = import_optional(
        "statsmodels.tsa.stattools", "The Augmented Dickey-Fuller test"
    )
    adfvalues = import_optional(
        "statsmodels.tsa.adfvalues", "The Augmented Dickey-Fuller test"
    )

    try:
        if len(values) < MINIMUM_TEST_OBSERVATIONS:
            raise ValueError("Too few observations for the test.")

        maximum = max_lag if max_lag is not None else default_max_lag(len(values))
        # The lag search of statsmodels fits a regression per lag; the same search from one
        # decomposition gives the same lag and statistic (see get_adf_regression).
        fast = get_adf_regression(values, maximum, regression)

        if fast is not None:
            adf_statistic, used_lag, n_observations, _ = fast
            p_value = adfvalues.mackinnonp(adf_statistic, regression=regression, N=1)
            critical = adfvalues.mackinnoncrit(
                N=1, regression=regression, nobs=n_observations
            )
            critical_values = {
                "1%": critical[0],
                "5%": critical[1],
                "10%": critical[2],
            }
        else:
            # statsmodels 0.15 announces a switch to a result object in 0.16; the tuple layout used here is still returned until then and passing result_object would fail on 0.14.  # noqa: E501
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="adfuller currently returns",
                    category=FutureWarning,
                )
                adf_statistic, p_value, used_lag, n_observations, critical_values, _ = (
                    stattools.adfuller(
                        values, maxlag=maximum, regression=regression, autolag="AIC"
                    )
                )
    except (ValueError, np.linalg.LinAlgError):
        return pd.Series(
            {
                "ADF Statistic": np.nan,
                "P-Value": np.nan,
                "Lags Used": np.nan,
                "Observations": np.nan,
                "Critical Value 1%": np.nan,
                "Critical Value 5%": np.nan,
                "Critical Value 10%": np.nan,
                "Reject Unit Root (5%)": False,
            }
        )

    return pd.Series(
        {
            "ADF Statistic": adf_statistic,
            "P-Value": p_value,
            "Lags Used": used_lag,
            "Observations": n_observations,
            "Critical Value 1%": critical_values["1%"],
            "Critical Value 5%": critical_values["5%"],
            "Critical Value 10%": critical_values["10%"],
            "Reject Unit Root (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_kpss_test(
    series: pd.Series, regression: str = "c", lags: int | None = None
) -> pd.Series:
    """
    Calculate the Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test: whether a series is
    stationary, around a constant or a trend, rather than having a unit root.

    The test runs statsmodels' kpss. KPSS is the natural complement to the Augmented Dickey-Fuller test: where the ADF
    null hypothesis is that the series HAS a unit root, the KPSS null hypothesis is
    that the series IS stationary (around a constant, or around a deterministic trend
    in the trend version), with a unit root as the alternative. Running both tests
    together is standard practice to triangulate a confident conclusion:

    - ADF rejects a unit root AND KPSS fails to reject stationarity -> confident the
    series is stationary.
    - ADF fails to reject a unit root AND KPSS rejects stationarity -> confident the
    series has a unit root.
    - The two tests disagree -> an ambiguous case (common in practice with borderline
    persistence, e.g. a near-unit-root AR(1)), which the literature treats as
    inconclusive rather than resolvable by either test alone.

    The test regresses the series on a constant (or constant plus a linear trend) and
    computes the partial sums of the regression residuals `e_t`:

    - S_t = SUM_{i=1}^{t} e_i
    - KPSS = (1 / n^2) * SUM_t(S_t^2) / lambda^2

    where `lambda^2` is a heteroskedasticity-and-autocorrelation-consistent (HAC)
    long-run variance estimate of the residuals.

    For more information about the method, see the following paper:

    - Kwiatkowski, D., Phillips, P.C.B., Schmidt, P., & Shin, Y. (1992). "Testing the
    Null Hypothesis of Stationarity against the Alternative of a Unit Root." Journal
    of Econometrics, 54(1-3), 159-178.

    Also known as: KPSS test, stationarity test.

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        regression (str, optional): Which deterministic term to remove before testing. Options
        are: "c" (constant, tests level-stationarity around a mean), "ct" (constant and trend,
        tests trend-stationarity). Defaults to "c".
        lags (int, optional): The truncation lag for the long-run variance estimate. Defaults
        to `statsmodels`' automatic (Hobijn, Franses & Ooms, 2004) bandwidth selection.

    Returns:
        pd.Series: The KPSS statistic, its p-value, the truncation lag used, the number of
        observations used, the 1%/2.5%/5%/10% critical values, and whether stationarity is
        rejected at the 5% level.

    Notes:
        The p-value is interpolated in the table of critical values of Kwiatkowski et al.
        (1992), which runs from the 10% to the 1% level, so it is capped at 0.01 and 0.10: a
        reported 0.01 means 0.01 or lower and a reported 0.10 means 0.10 or higher.

    Raises:
        ValueError: If `regression` is not one of "c" or "ct".
    """
    if regression not in ["c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (constant, level stationarity) or 'ct' (constant "
            "and trend, trend stationarity)."
        )

    values = series.dropna().to_numpy()
    n = len(values)
    stattools = import_optional("statsmodels.tsa.stattools", "The KPSS test")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if n < MINIMUM_TEST_OBSERVATIONS:
                raise ValueError("Too few observations for the test.")

            kpss_statistic, p_value, used_lags, critical_values = stattools.kpss(
                values,
                regression=regression,
                nlags=lags if lags is not None else "auto",
            )
        except (ValueError, np.linalg.LinAlgError):
            return pd.Series(
                {
                    "KPSS Statistic": np.nan,
                    "P-Value": np.nan,
                    "Lags Used": lags if lags is not None else np.nan,
                    "Observations": n,
                    "Critical Value 1%": np.nan,
                    "Critical Value 2.5%": np.nan,
                    "Critical Value 5%": np.nan,
                    "Critical Value 10%": np.nan,
                    "Reject Stationarity (5%)": False,
                }
            )

    return pd.Series(
        {
            "KPSS Statistic": kpss_statistic,
            "P-Value": p_value,
            "Lags Used": used_lags,
            "Observations": n,
            "Critical Value 1%": critical_values["1%"],
            "Critical Value 2.5%": critical_values["2.5%"],
            "Critical Value 5%": critical_values["5%"],
            "Critical Value 10%": critical_values["10%"],
            "Reject Stationarity (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_phillips_perron_test(
    series: pd.Series, regression: str = "c", lags: int | None = None
) -> pd.Series:
    """
    Calculate the Phillips-Perron (PP) test: whether a series has a unit root, with a
    nonparametric correction for autocorrelated and heteroskedastic errors.

    Phillips-Perron tests the same null hypothesis as the Augmented Dickey-Fuller
    test (a unit root, i.e. non-stationarity), but corrects for heteroskedasticity
    and serial correlation in the errors nonparametrically via a Newey-West long-run
    variance estimate, rather than by adding lagged-difference terms to the
    regression as ADF does. This makes it a useful cross-check: PP and ADF should
    broadly agree on the same series since they test the same null with different
    correction methods, and disagreement can flag that the ADF lag choice or the PP
    truncation lag is sensitive to the specific series at hand.

    The Dickey-Fuller auxiliary regression is fit by `least_squares_model.fit_least_squares`.

    The test runs the simple (non-augmented) Dickey-Fuller regression:

    - y_t = alpha + rho * y_(t-1) + [trend] + u_t

    And computes the "$$Z_t$$" statistic, which adjusts the usual t-statistic on `rho` for
    the long-run-vs-short-run variance ratio of the (possibly autocorrelated,
    heteroskedastic) residuals `u_t`:

    - t_rho = (rho_hat - 1) / se(rho_hat)
    - gamma_0 = (1/n) * SUM(u_hat_t^2)      (short-run residual variance)
    - s = sqrt(SUM(u_hat_t^2) / (n - k))    (degrees-of-freedom corrected residual
      standard error, with `k` the number of estimated coefficients)
    - lambda^2 = Newey-West long-run variance of u_hat_t, `lags` truncation lag
    - Z_t = sqrt(gamma_0 / lambda^2) * t_rho -
      (lambda^2 - gamma_0) / (2 * sqrt(lambda^2) * s) * (n * se(rho_hat))

    This "$$Z_t$$" variant (as opposed to the "$$Z_rho$$" variant, which corrects
    `n * (rho_hat - 1)` directly rather than the t-statistic) is implemented here because it
    is asymptotically pivotal to the same Dickey-Fuller tau distribution as the ADF
    t-statistic, so the same MacKinnon response surfaces apply: the finite-sample
    critical values for `n` observations of MacKinnon (2010) and the approximate p-value
    of MacKinnon (1994), via `statsmodels.tsa.adfvalues.mackinnoncrit` and `mackinnonp`.

    The test is available with a constant and with a constant and trend; the version without
    a constant does not match the reference (arch) to reasonable precision, so it is left out
    rather than offered unverified.

    For more information about the method, see the following paper:

    - Phillips, P.C.B., & Perron, P. (1988). "Testing for a Unit Root in Time Series
    Regression." Biometrika, 75(2), 335-346.
    - MacKinnon, J.G. (1994). "Approximate Asymptotic Distribution Functions for Unit-Root
    and Cointegration Tests." Journal of Business & Economic Statistics, 12(2), 167-176.
    - MacKinnon, J.G. (2010). "Critical Values for Cointegration Tests." Queen's Economics
    Department Working Paper No. 1227.

    Also known as: PP test, $$Z_t$$ test.

    Referenced against:
    - arch, PhillipsPerron: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.PhillipsPerron.html

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        regression (str, optional): Which deterministic term to include. Options are: "c"
        (constant), "ct" (constant and trend). Defaults to "c". "n" (no constant) is not
        supported, see above.
        lags (int, optional): The truncation lag for the Newey-West long-run variance estimate.
        Defaults to None, meaning the Schwert (1989) rule ceil(12 * (n / 100) ** 0.25) with `n`
        the length of the series, capped for short samples exactly as the ADF lag search is
        (see `default_max_lag`).

    Returns:
        pd.Series: The Phillips-Perron Z_t statistic, its MacKinnon p-value, the truncation lag
        used, the number of observations used, the finite-sample 1%/5%/10% critical values, and
        whether the unit root is rejected at the 5% level (a p-value below 0.05). NaN for
        fewer than 10 observations, a constant series, a regression whose lagged level
        duplicates the deterministic terms and a regression that fits exactly.

    Raises:
        ValueError: If `regression` is not one of "c" or "ct".
    """
    if regression not in ["c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (constant) or 'ct' (constant and trend). 'n' (no "
            "constant) is not supported -- see the function docstring Notes."
        )

    values = series.dropna().to_numpy()
    y = values[1:]
    y_lag = values[:-1]
    n = len(y)

    if lags is None:
        # The same rule as the ADF lag search, so both tests use the same window by default.
        lags = default_max_lag(len(values))

    number_of_parameters = 3 if regression == "ct" else 2
    minimum_usable = lags + number_of_parameters + 3

    empty = pd.Series(
        {
            "Phillips-Perron Statistic": np.nan,
            "P-Value": np.nan,
            "Lags Used": lags,
            "Observations": n,
            "Critical Value 1%": np.nan,
            "Critical Value 5%": np.nan,
            "Critical Value 10%": np.nan,
            "Reject Unit Root (5%)": False,
        }
    )

    # A constant series has no unit root to test: its residuals are zero, so the statistic
    # would be a ratio of rounding errors (about -2e15 with p = 0 for a series of ones).
    if (
        len(values) < MINIMUM_TEST_OBSERVATIONS
        or n <= minimum_usable
        or np.ptp(values) == 0
    ):
        return empty

    regressors = [np.ones(n), y_lag]
    if regression == "ct":
        regressors.append(np.arange(n, dtype=float))
    x = np.column_stack(regressors)

    # A lagged level that is constant or a straight line duplicates the deterministic terms,
    # which leaves rho unidentified; the ADF lag search returns no statistic for such a design.
    if is_singular_design(np.linalg.qr(x, mode="r")):
        return empty

    fit = fit_least_squares(y, x)
    rho_hat = fit["coefficients"][1]
    residuals = fit["residuals"]
    residual_sum_of_squares = float(np.sum(residuals**2))

    # An exact fit (a straight line with a constant only) leaves residuals of rounding errors,
    # whose long-run variance makes the statistic arbitrary.
    deviations = y - y.mean()
    if residual_sum_of_squares <= np.finfo(float).eps * float(deviations @ deviations):
        return empty
    standard_error_rho = float(fit["standard_errors"][1])
    t_rho = (rho_hat - 1) / standard_error_rho

    sigma_squared = residual_sum_of_squares / (n - number_of_parameters)
    gamma_0 = residual_sum_of_squares / n
    long_run_variance = newey_west_long_run_variance(residuals, lags)

    z_t_statistic = np.sqrt(gamma_0 / long_run_variance) * t_rho - (
        long_run_variance - gamma_0
    ) / (2 * np.sqrt(long_run_variance) * np.sqrt(sigma_squared)) * (
        n * standard_error_rho
    )

    # Finite-sample critical values for the n regression observations, as arch reports them.
    adfvalues = import_optional("statsmodels.tsa.adfvalues", "The Phillips-Perron test")
    critical_value_1, critical_value_5, critical_value_10 = adfvalues.mackinnoncrit(
        N=1, regression=regression, nobs=n
    )
    p_value = float(adfvalues.mackinnonp(z_t_statistic, regression=regression, N=1))

    return pd.Series(
        {
            "Phillips-Perron Statistic": z_t_statistic,
            "P-Value": p_value,
            "Lags Used": lags,
            "Observations": n,
            "Critical Value 1%": critical_value_1,
            "Critical Value 5%": critical_value_5,
            "Critical Value 10%": critical_value_10,
            # From the p-value, as the ADF, KPSS and Zivot-Andrews tests decide: the
            # asymptotic p-value and the finite-sample 5% critical value can disagree for a
            # statistic right at the boundary, and the flag should match the reported p-value.
            "Reject Unit Root (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_zivot_andrews_test(
    series: pd.Series,
    max_lag: int | None = None,
    regression: str = "c",
    trim: float = 0.15,
) -> pd.Series:
    """
    Calculate the Zivot-Andrews test: whether a series has a unit root, allowing for a single
    structural break at an unknown (endogenously estimated) date.

    The test runs statsmodels' `zivot_andrews`. The (A)DF test above assumes the deterministic component of the series
    (its constant and/or trend) is stable throughout the sample. If a series instead has a single one-time break -- e.g. a
    permanent level shift or a change in trend slope -- the ordinary ADF test is biased towards not rejecting the unit
    root even for a genuinely (trend-)stationary series with a break, since the break inflates the estimated persistence
    of the series (Perron, 1989). The Zivot-Andrews test addresses this by adding a break dummy to the ADF regression and,
    rather than assuming a known break date, choosing the break date that is most favorable to the stationary alternative
    -- the test statistic is the minimum (most negative) t-statistic on the lagged-level coefficient across all candidate
    break dates within the trimmed range.

    For more information about the method, see the following papers:

    - Zivot, E., & Andrews, D.W.K. (1992). "Further Evidence on the Great Crash, the
    Oil-Price Shock, and the Unit-Root Hypothesis." Journal of Business & Economic
    Statistics, 10(3), 251-270.
    - Perron, P. (1989). "The Great Crash, the Oil Price Shock, and the Unit Root
    Hypothesis." Econometrica, 57(6), 1361-1401.

    Also known as: ZA test, structural break unit root test.

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        max_lag (int, optional): The maximum number of lagged differences to consider. Defaults
        to the Schwert (1989) rule of thumb, capped at (n - 5) // 3 for short samples.
        regression (str, optional): Which break to allow for. Options are: "c" (a break in the
        level/intercept), "t" (a break in the trend slope), "ct" (both). Defaults to "c".
        trim (float, optional): The fraction of observations excluded from the candidate break
        date search at the start and end of the sample, since a break too close to either end
        cannot be reliably distinguished from a unit root. Must be in [0, 1/3). Defaults to 0.15.

    Returns:
        pd.Series: The Zivot-Andrews statistic, its p-value, the (0-indexed) position of the
        selected break date, the number of lags and observations used, the 1%/5%/10% critical
        values, and whether the unit root is rejected at the 5% level.

    Raises:
        TypeError: If `series` is not a pd.Series.
        ValueError: If `regression` is not one of "c", "t" or "ct", or if `trim` is not in
        [0, 1/3).
    """
    if not isinstance(series, pd.Series):
        raise TypeError("Expects pd.Series, no other value.")
    if regression not in ["c", "t", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (level break), 't' (trend break), or 'ct' "
            "(both)."
        )
    if trim < 0 or trim >= 1 / 3:
        raise InvalidArgumentError("trim must be in the range [0, 1/3).")

    values = series.dropna().to_numpy()
    stattools = import_optional("statsmodels.tsa.stattools", "The Zivot-Andrews test")

    try:
        if len(values) < MINIMUM_TEST_OBSERVATIONS:
            raise ValueError("Too few observations for the test.")

        za_statistic, p_value, critical_values, used_lag, break_index = (
            stattools.zivot_andrews(
                values,
                trim=trim,
                maxlag=max_lag if max_lag is not None else default_max_lag(len(values)),
                regression=regression,
                autolag="AIC",
            )
        )
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return pd.Series(
            {
                "Zivot-Andrews Statistic": np.nan,
                "P-Value": np.nan,
                "Break Index": np.nan,
                "Lags Used": np.nan,
                "Observations": len(values),
                "Critical Value 1%": np.nan,
                "Critical Value 5%": np.nan,
                "Critical Value 10%": np.nan,
                "Reject Unit Root (5%)": False,
            }
        )

    return pd.Series(
        {
            "Zivot-Andrews Statistic": za_statistic,
            "P-Value": p_value,
            "Break Index": float(break_index),
            "Observations": len(values),
            "Lags Used": used_lag,
            "Critical Value 1%": critical_values["1%"],
            "Critical Value 5%": critical_values["5%"],
            "Critical Value 10%": critical_values["10%"],
            "Reject Unit Root (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


# The local-to-unity parameter c̄ of the GLS detrending of Elliott, Rothenberg and Stock (1996):
# the alternative ᾱ = 1 + c̄ / T at which the point-optimal test has 50% power.
GLS_LOCAL_TO_UNITY = {"c": -7.0, "ct": -13.5}

# Elliott, Rothenberg and Stock (1996), Table I: the 1%, 5% and 10% critical values per sample
# size (T = 50, 100, 200, 500 and infinity; the 500 row is in the NBER working paper version) of
# the point-optimal P_T test (constant and trend) and of the DF-GLS test with a trend. Between
# sample sizes they are interpolated linearly in 1 / T.
ERS_SAMPLE_SIZES = np.array([50.0, 100.0, 200.0, 500.0, np.inf])
ERS_CRITICAL_VALUES = {
    ("point_optimal", "c"): np.array(
        [
            [1.87, 2.97, 3.91],
            [1.95, 3.11, 4.17],
            [1.91, 3.17, 4.33],
            [1.95, 3.22, 4.38],
            [1.99, 3.26, 4.48],
        ]
    ),
    ("point_optimal", "ct"): np.array(
        [
            [4.22, 5.72, 6.77],
            [4.26, 5.64, 6.79],
            [4.05, 5.66, 6.86],
            [4.05, 5.62, 6.93],
            [3.96, 5.62, 6.89],
        ]
    ),
    ("dfgls", "ct"): np.array(
        [
            [-3.77, -3.19, -2.89],
            [-3.58, -3.03, -2.74],
            [-3.46, -2.93, -2.64],
            [-3.47, -2.89, -2.59],
            [-3.48, -2.89, -2.57],
        ]
    ),
}

# Ng and Perron (2001), Table 1: the asymptotic 1%, 5% and 10% critical values of MZα, MZt,
# MSB and MPT with a constant (c̄ = -7) and with a constant and trend (c̄ = -13.5). Every
# statistic rejects the unit root when it is below its critical value.
NG_PERRON_CRITICAL_VALUES = {
    "c": {
        "MZa": (-13.8, -8.1, -5.7),
        "MZt": (-2.58, -1.98, -1.62),
        "MSB": (0.174, 0.233, 0.275),
        "MPT": (1.78, 3.17, 4.45),
    },
    "ct": {
        "MZa": (-23.8, -17.3, -14.2),
        "MZt": (-3.42, -2.91, -2.62),
        "MSB": (0.143, 0.168, 0.185),
        "MPT": (4.03, 5.48, 6.67),
    },
}


def get_ers_critical_values(
    observations: int, regression: str, statistic: str
) -> np.ndarray:
    """
    Calculate the 1%, 5% and 10% critical values of the point-optimal or DF-GLS unit root test
    of Elliott, Rothenberg and Stock (1996) for a sample size.

    Table I of the paper gives them for 50, 100, 200 and 500 observations and asymptotically; for
    other sample sizes they are interpolated linearly in $$1 / T$$, and below 50 observations the
    values for 50 apply.

    Args:
        observations (int): The number of observations T.
        regression (str): The deterministic terms. Options are: "c" (constant), "ct"
            (constant and trend).
        statistic (str): The statistic. Options are: "point_optimal" (P_T), "dfgls" (DF-GLS,
            trend case only).

    Returns:
        np.ndarray: The 1%, 5% and 10% critical values.
    """
    table = ERS_CRITICAL_VALUES[(statistic, regression)]
    inverse_sizes = 1 / ERS_SAMPLE_SIZES
    inverse = min(1 / max(observations, 1), inverse_sizes[0])

    # np.interp needs increasing x values; 1 / T decreases with T.
    return np.array(
        [
            np.interp(inverse, inverse_sizes[::-1], table[::-1, column])
            for column in range(table.shape[1])
        ]
    )


def get_gls_detrended(
    values: np.ndarray, regression: str = "c"
) -> tuple[np.ndarray, float, float, float]:
    """
    Calculate the GLS-detrended series of Elliott, Rothenberg and Stock (1996): the series
    minus its deterministic terms, estimated on quasi-differences at the local alternative
    ᾱ = 1 + c̄ / T.

    The formula is as follows:

    - bar(alpha) = 1 + bar(c) / T
    - y_{alpha,1} = y_1
    - y_{alpha,t} = y_t - bar(alpha) * y(t-1)
    - hat(delta) = (Z_alpha' * Z_alpha)^(-1) * Z_alpha' * Y_alpha
    - S(bar(alpha)) = U' * U
    - U = Y_alpha - Z_alpha * hat(delta)
    - y_{d,t} = y_t - z_t' * hat(delta)

    with $$z_t = 1$$ (constant) or $$z_t$$ holding 1 and t (constant and trend), t from 1 to T, and
    $$bar(c) = -7$$ (constant) or -13.5 (constant and trend). $$Y_alpha$$ stacks the quasi-differences
    $$y_{alpha,t}$$ for t from 1 to T, and $$Z_alpha$$ the quasi-differences of $$z_t$$ alike. $$S(bar(alpha))$$
    is the residual sum of squares, $$y_{d,t}$$ the detrended series and $$S(1)$$ the residual sum of
    squares of the same regression at $$bar(alpha) = 1$$.

    For more information about the method, see the following paper:

    - Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). "Efficient Tests for an
    Autoregressive Unit Root." Econometrica, 64(4), 813-836.

    Args:
        values (np.ndarray): The series, without missing values.
        regression (str, optional): The deterministic terms. Options are: "c" (constant),
            "ct" (constant and trend). Defaults to "c".

    Returns:
        tuple[np.ndarray, float, float, float]: The detrended series ỹ, S(ᾱ), S(1) and ᾱ.
    """
    observations = len(values)
    alpha = 1 + GLS_LOCAL_TO_UNITY[regression] / observations
    deterministic = (
        np.ones((observations, 1))
        if regression == "c"
        else np.column_stack([np.ones(observations), np.arange(1.0, observations + 1)])
    )

    residual_sums = []
    for quasi in (alpha, 1.0):
        quasi_values = np.concatenate([values[:1], values[1:] - quasi * values[:-1]])
        quasi_deterministic = np.vstack(
            [deterministic[:1], deterministic[1:] - quasi * deterministic[:-1]]
        )
        coefficients = np.linalg.lstsq(quasi_deterministic, quasi_values, rcond=None)[0]
        residuals = quasi_values - quasi_deterministic @ coefficients
        residual_sums.append(float(residuals @ residuals))
        if quasi == alpha:
            detrended = values - deterministic @ coefficients

    return detrended, residual_sums[0], residual_sums[1], alpha


def get_autoregressive_fit(
    values: np.ndarray, lags: int, regression: str = "n", start: int | None = None
) -> tuple[float, float, float, float, int]:
    """
    Calculate the Augmented Dickey-Fuller regression of a series with a fixed number of lags:
    the coefficient on the lagged level, its t-statistic, the residual variance and the sum
    of the coefficients on the lagged differences.

    The formula is as follows:

    - Delta y_t = c + beta * t + b_0 * y(t-1) + sum(j=1..k, b_j * Delta y(t-j)) + e_t
    - hat(sigma)^2 = sum(hat(e_t)^2) / (n - m)

    for t = `start` + 1, ..., T, with the constant c and the trend $$beta * t$$ only when the
    `regression` includes them, k = `lags` and `start` = k by default (the first observation
    with every lag), n the observations and m the coefficients.

    Args:
        values (np.ndarray): The series, without missing values.
        lags (int): The number of lagged differences k.
        regression (str, optional): The deterministic terms. Options are: "n" (none), "c"
            (constant), "ct" (constant and trend). Defaults to "n".
        start (int | None, optional): The number of differences left out at the start, so that
            fits with different lags share a sample. Defaults to None, which is `lags`.

    Returns:
        tuple[float, float, float, float, int]: b̂₀, its t-statistic, σ̂², Σ(j=1..k) b̂ⱼ and the
        number of observations n.
    """
    start = lags if start is None else start
    differences = np.diff(values)
    rows = len(differences) - start
    columns = [values[start : len(values) - 1]]
    columns += [
        differences[start - lag : len(differences) - lag] for lag in range(1, lags + 1)
    ]
    if regression != "n":
        columns.append(np.ones(rows))
    if regression == "ct":
        columns.append(np.arange(1.0, rows + 1))
    design = np.column_stack(columns)
    fit = fit_least_squares(differences[start:], design)
    coefficients = fit["coefficients"]
    residuals = fit["residuals"]
    variance = float(residuals @ residuals) / (rows - design.shape[1])

    return (
        float(coefficients[0]),
        float(coefficients[0] / fit["standard_errors"][0]),
        variance,
        float(np.sum(coefficients[1 : lags + 1])),
        rows,
    )


def get_dickey_fuller_statistic(values: np.ndarray, lags: int) -> float:
    """
    Calculate the Augmented Dickey-Fuller t-statistic without deterministic terms for a fixed
    number of lags, from the normal equations, for searches that run the test many times.

    The formula is as follows:

    - Delta y_t = gamma * y(t-1) + sum(i=1..p, delta_i * Delta y(t-i)) + epsilon_t
    - ADF = hat(gamma) / SE(hat(gamma))
    - SE(hat(gamma))^2 = hat(sigma)^2 * V_{1,1}
    - hat(sigma)^2 = sum(hat(epsilon_t)^2) / (n - p - 1)

    fitted by OLS for $$t = p + 2$$, ..., T, with X the matrix of the regressors $$y(t-1)$$ and
    Delta y(t-i), $$V_{1,1}$$ the first diagonal element of $$(X' * X)^(-1)$$ and n the number of
    observations of the regression.

    Args:
        values (np.ndarray): The series, without missing values.
        lags (int): The number of lagged differences p.

    Returns:
        float: The t-statistic of γ̂.
    """
    differences = np.diff(values)
    columns = [values[lags:-1]]
    columns += [
        differences[lags - lag : len(differences) - lag] for lag in range(1, lags + 1)
    ]
    design = np.column_stack(columns)
    target = differences[lags:]
    inverse = np.linalg.inv(design.T @ design)
    coefficients = inverse @ (design.T @ target)
    residuals = target - design @ coefficients
    variance = float(residuals @ residuals) / (len(target) - design.shape[1])

    return float(coefficients[0] / np.sqrt(variance * inverse[0, 0]))


# The probabilities at which the DF-GLS statistic with a constant is simulated, and their normal scores.
DFGLS_CONSTANT_PROBABILITIES = np.array(
    [
        0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
        0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995,
    ]
)  # fmt: skip
DFGLS_CONSTANT_NORMAL_SCORES = np.array(
    [NormalDist().inv_cdf(p) for p in DFGLS_CONSTANT_PROBABILITIES]
)

# Response surface of the DF-GLS statistic with a constant and no lagged differences, fitted to our own
# Monte Carlo: 1,000,000 Gaussian random walks at each number of observations from 10 to 2,000, GLS
# detrended at bar(c) = -7. Row i holds the coefficients of the quantile at DFGLS_CONSTANT_PROBABILITIES[i]
# in 1, 1 / T, 1 / T^2 and 1 / T^3, with T the number of observations. The fit is within 0.03 of every
# simulated quantile, and within 0.012 of the quantiles at held-out sample sizes of 150 to 1,700
# observations at the 1%, 5% and 10% levels.
DFGLS_CONSTANT_COEFFICIENTS = np.array(
    [
        [-2.801116, -18.351944, 96.086781, -699.120886],
        [-2.569970, -17.924678, 108.828704, -703.850462],
        [-2.235142, -17.721913, 121.590815, -668.840610],
        [-1.950374, -18.177654, 135.459822, -655.276237],
        [-1.627496, -19.540147, 162.348636, -707.792597],
        [-1.413396, -20.971608, 187.627634, -786.242785],
        [-1.245795, -22.328037, 210.188183, -859.005460],
        [-0.975544, -25.244638, 261.460391, -1069.285405],
        [-0.743191, -28.574197, 322.933814, -1360.576716],
        [-0.513329, -32.842130, 404.615990, -1782.835040],
        [-0.254135, -38.289460, 505.124223, -2310.888578],
        [0.043322, -42.875597, 574.797325, -2635.003183],
        [0.398414, -46.778020, 623.967392, -2830.860209],
        [0.615859, -48.651612, 642.264452, -2884.206344],
        [0.889121, -50.754535, 659.503673, -2924.647260],
        [1.291494, -53.276189, 667.523826, -2879.014942],
        [1.637120, -55.092688, 662.911046, -2774.921895],
        [2.035812, -56.829608, 644.744248, -2575.568261],
        [2.306492, -58.024233, 630.536263, -2433.982763],
    ]
)


def _get_dfgls_constant_quantiles(observations: int) -> np.ndarray:
    """
    Calculate the quantiles of the DF-GLS statistic with a constant and no lagged differences at
    the probabilities of the simulated distribution, for a number of observations.

    The quantile at probability p is a cubic in 1 / T, with T the number of observations, fitted
    to our own Monte Carlo of the statistic (see `_get_dfgls_constant_critical_values`).

    Args:
        observations (int): The number of observations T of the regression.

    Returns:
        np.ndarray: The quantiles, one for each probability in the simulated grid, from 0.5% to 99.5%.
    """
    inverse = 1 / observations
    basis = np.array([1.0, inverse, inverse**2, inverse**3])
    return DFGLS_CONSTANT_COEFFICIENTS @ basis


def _get_dfgls_constant_critical_values(observations: int) -> np.ndarray:
    """
    Calculate the 1%, 5% and 10% critical values of the DF-GLS test with a constant, for a number
    of observations.

    The DF-GLS statistic with a constant does not follow the Dickey-Fuller distribution without
    deterministic terms that the Augmented Dickey-Fuller test uses: its quantiles lie lower
    (about -2.04 instead of -1.94 at 5% for 200 observations). The distribution is
    simulated by us (random walks with no lagged differences, GLS detrended at $$bar(c) = -7$$) and
    fitted with a cubic in 1 / T for each probability, the same form as MacKinnon (1994) uses for
    the Dickey-Fuller tables, so the critical values and `_get_dfgls_constant_p_value` agree.

    Args:
        observations (int): The number of observations T of the regression.

    Returns:
        np.ndarray: The 1%, 5% and 10% critical values.
    """
    quantiles = _get_dfgls_constant_quantiles(observations)
    return np.interp([0.01, 0.05, 0.10], DFGLS_CONSTANT_PROBABILITIES, quantiles)


def _get_dfgls_constant_p_value(statistic: float, observations: int) -> float:
    """
    Calculate the p-value of the DF-GLS statistic with a constant, from the simulated distribution
    used for `_get_dfgls_constant_critical_values`.

    The probability of the statistic is interpolated linearly between the normal scores of the
    simulated probabilities, and extrapolated linearly beyond the 0.5% and 99.5% quantiles.

    Args:
        statistic (float): The DF-GLS statistic.
        observations (int): The number of observations T of the regression.

    Returns:
        float: The probability of a statistic at or below this value.
    """
    quantiles = _get_dfgls_constant_quantiles(observations)
    if statistic < quantiles[0]:
        slope = (DFGLS_CONSTANT_NORMAL_SCORES[1] - DFGLS_CONSTANT_NORMAL_SCORES[0]) / (
            quantiles[1] - quantiles[0]
        )
        score = DFGLS_CONSTANT_NORMAL_SCORES[0] + slope * (statistic - quantiles[0])
    elif statistic > quantiles[-1]:
        slope = (
            DFGLS_CONSTANT_NORMAL_SCORES[-1] - DFGLS_CONSTANT_NORMAL_SCORES[-2]
        ) / (quantiles[-1] - quantiles[-2])
        score = DFGLS_CONSTANT_NORMAL_SCORES[-1] + slope * (statistic - quantiles[-1])
    else:
        score = np.interp(statistic, quantiles, DFGLS_CONSTANT_NORMAL_SCORES)
    return float(NormalDist().cdf(score))


def get_dfgls_test(
    series: pd.Series,
    regression: str = "c",
    max_lag: int | None = None,
    lags: int | None = None,
) -> pd.Series:
    """
    Calculate the DF-GLS unit root test of Elliott, Rothenberg and Stock (1996): the Augmented
    Dickey-Fuller test on the GLS-detrended series, which has more power against a stationary
    alternative close to a unit root.

    The formula is as follows:

    - bar(alpha) = 1 + bar(c) / T
    - Delta y_{d,t} = gamma * y_d(t-1) + sum(i=1..p, delta_i * Delta y_d(t-i)) + epsilon_t
    - DF GLS = hat(gamma) / SE(hat(gamma))

    with $$y_d$$ the GLS-detrended series at $$bar(alpha)$$ (see `get_gls_detrended`),
    $$bar(c) = -7$$ (constant) or -13.5 (constant and trend), the regression without
    deterministic terms and p = `lags`, or the number of lags that minimises the AIC up to
    `max_lag`, as in the Augmented Dickey-Fuller test.

    With a constant the statistic does not follow the Dickey-Fuller distribution without
    deterministic terms, so its p-value and critical values come from a simulated distribution
    fitted in $$1 / T$$ (see `_get_dfgls_constant_critical_values`); with a trend the critical
    values are those of Table I of Elliott, Rothenberg and Stock (1996), interpolated in
    $$1 / T$$, and no p-value is given.

    For more information about the method, see the following paper:

    - Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). "Efficient Tests for an
    Autoregressive Unit Root." Econometrica, 64(4), 813-836.

    Also known as: ERS test, GLS-detrended Dickey-Fuller test, DF-GLS test.

    Referenced against:
    - arch, DFGLS: https://bashtage.github.io/arch/unitroot/generated/arch.unitroot.DFGLS.html

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        regression (str, optional): The deterministic terms. Options are: "c" (constant), "ct"
            (constant and trend). Defaults to "c".
        max_lag (int | None, optional): The largest number of lagged differences the AIC search
            tries. Defaults to the Schwert (1989) rule of thumb, capped at (n - 5) // 3 for short
            samples.
        lags (int | None, optional): A fixed number of lagged differences instead of the AIC
            search. Defaults to None.

    Returns:
        pd.Series: The DF-GLS statistic, its p-value (with a constant only), the lags and
        observations used, the 1%/5%/10% critical values, and whether the unit root is
        rejected at the 5% level.
    """
    if regression not in ["c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (constant) or 'ct' (constant and trend)."
        )

    values = series.dropna().to_numpy(dtype=float)
    result = {
        "DF-GLS Statistic": np.nan,
        "P-Value": np.nan,
        "Lags Used": np.nan,
        "Observations": np.nan,
        "Critical Value 1%": np.nan,
        "Critical Value 5%": np.nan,
        "Critical Value 10%": np.nan,
        "Reject Unit Root (5%)": False,
    }
    if len(values) < MINIMUM_TEST_OBSERVATIONS:
        return pd.Series(result)

    detrended = get_gls_detrended(values, regression)[0]

    if lags is None:
        maximum = max_lag if max_lag is not None else default_max_lag(len(values))
        search = get_adf_regression(detrended, maximum, "n")
        if search is None:
            return pd.Series(result)
        lags = search[1]

    _, statistic, _, _, observations = get_autoregressive_fit(detrended, lags)

    if regression == "c":
        critical_values = _get_dfgls_constant_critical_values(observations)
        p_value = _get_dfgls_constant_p_value(statistic, observations)
    else:
        critical_values = get_ers_critical_values(observations, "ct", "dfgls")
        p_value = np.nan

    result.update(
        {
            "DF-GLS Statistic": statistic,
            "P-Value": p_value,
            "Lags Used": lags,
            "Observations": observations,
            "Critical Value 1%": critical_values[0],
            "Critical Value 5%": critical_values[1],
            "Critical Value 10%": critical_values[2],
            # With a trend there is no p-value, so both cases decide on the 5% critical value.
            "Reject Unit Root (5%)": bool(statistic < critical_values[1]),
        }
    )

    return pd.Series(result)


def get_ers_point_optimal_test(
    series: pd.Series,
    regression: str = "c",
    max_lag: int | None = None,
    lags: int | None = None,
) -> pd.Series:
    """
    Calculate the point-optimal unit root test of Elliott, Rothenberg and Stock (1996): how
    much better the series is described by a stationary process close to a unit root than by
    a random walk, the test with the highest power at that alternative.

    The formula is as follows:

    - bar(alpha) = 1 + bar(c) / T
    - Delta y_t = mu + beta * t + b_0 * y(t-1) + sum(j=1..k, b_j * Delta y(t-j)) + e_t
    - hat(omega)^2 = hat(sigma)^2 / (1 - sum(j=1..k, hat(b_j)))^2
    - hat(sigma)^2 = sum(hat(e_t)^2) / (n - m)
    - P_T = (S(bar(alpha)) - bar(alpha) * S(1)) / hat(omega)^2

    with $$S(bar(alpha))$$ and $$S(1)$$ the residual sums of squares of the quasi-differenced series
    on its quasi-differenced deterministic terms at $$bar(alpha)$$ and at 1, $$bar(c) = -7$$
    (constant) or -13.5 (constant and trend), see `get_gls_detrended`. The autoregression is
    fitted by OLS, with the trend $$beta * t$$ only with a trend and k = `lags` or the number of
    lags that minimises the AIC up to `max_lag`. $$hat(omega)^2$$ is the autoregressive estimate
    of the spectral density at frequency zero.

    Small values reject the unit root. The critical values are those of Table I of Elliott,
    Rothenberg and Stock (1996), interpolated in $$1 / T$$; the paper gives no p-values.

    For more information about the method, see the following paper:

    - Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). "Efficient Tests for an
    Autoregressive Unit Root." Econometrica, 64(4), 813-836.

    Also known as: ERS point-optimal test, $$P_T$$ test, feasible point-optimal test.

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        regression (str, optional): The deterministic terms. Options are: "c" (constant), "ct"
            (constant and trend). Defaults to "c".
        max_lag (int | None, optional): The largest number of lagged differences the AIC search
            tries. Defaults to the Schwert (1989) rule of thumb, capped at (n - 5) // 3 for short
            samples.
        lags (int | None, optional): A fixed number of lagged differences instead of the AIC
            search. Defaults to None.

    Returns:
        pd.Series: The point-optimal statistic, the lags used, the observations, the 1%/5%/10%
        critical values, and whether the unit root is rejected at the 5% level.
    """
    if regression not in ["c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (constant) or 'ct' (constant and trend)."
        )

    values = series.dropna().to_numpy(dtype=float)
    result = {
        "Point-Optimal Statistic": np.nan,
        "Lags Used": np.nan,
        "Observations": np.nan,
        "Critical Value 1%": np.nan,
        "Critical Value 5%": np.nan,
        "Critical Value 10%": np.nan,
        "Reject Unit Root (5%)": False,
    }
    if len(values) < MINIMUM_TEST_OBSERVATIONS:
        return pd.Series(result)

    if lags is None:
        maximum = max_lag if max_lag is not None else default_max_lag(len(values))
        search = get_adf_regression(values, maximum, regression)
        if search is None:
            return pd.Series(result)
        lags = search[1]

    _, _, variance, lag_sum, _ = get_autoregressive_fit(values, lags, regression)
    spectral_density = variance / (1 - lag_sum) ** 2
    _, residual_sum_alpha, residual_sum_one, alpha = get_gls_detrended(
        values, regression
    )
    statistic = (residual_sum_alpha - alpha * residual_sum_one) / spectral_density
    critical_values = get_ers_critical_values(len(values), regression, "point_optimal")

    result.update(
        {
            "Point-Optimal Statistic": statistic,
            "Lags Used": lags,
            "Observations": len(values),
            "Critical Value 1%": critical_values[0],
            "Critical Value 5%": critical_values[1],
            "Critical Value 10%": critical_values[2],
            "Reject Unit Root (5%)": bool(statistic < critical_values[1]),
        }
    )

    return pd.Series(result)


def get_ng_perron_test(
    series: pd.Series, regression: str = "c", max_lag: int | None = None
) -> pd.Series:
    """
    Calculate the Ng-Perron unit root tests: modified Phillips-Perron statistics on the
    GLS-detrended series that keep their size when the errors are strongly autocorrelated.

    The formula is as follows:

    - bar(alpha) = 1 + bar(c) / T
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
    - hat(sigma_k)^2 = sum(hat(e_t)^2) / (T - k_max)

    with $$y_d$$ the GLS-detrended series at $$bar(alpha)$$ (see `get_gls_detrended`) and $$bar(c) = -7$$
    (constant) or -13.5 (constant and trend). The first $$MP_T$$ is with a constant, the second
    with a trend. k minimises the modified AIC, every k from 0 to $$k_max = `max_lag`$$ fitted on
    the same sample (the observations after $$k_max$$).

    All four statistics reject the unit root when they are below their critical value; the
    critical values are the asymptotic ones of Table 1 of Ng and Perron (2001), which gives no
    p-values. The rejection flag follows MZt.

    For more information about the method, see the following papers:

    - Ng, S. and Perron, P. (2001). "Lag Length Selection and the Construction of Unit Root
    Tests with Good Size and Power." Econometrica, 69(6), 1519-1554.
    - Perron, P. and Ng, S. (1996). "Useful Modifications to Some Unit Root Tests with
    Dependent Errors and their Local Asymptotic Properties." Review of Economic Studies,
    63(3), 435-463.

    Also known as: Ng-Perron test, MZa, MZt, MSB, MPT, modified unit root tests, MAIC.

    Args:
        series (pd.Series): A Series of values (e.g. prices, or a spread between two prices).
        regression (str, optional): The deterministic terms. Options are: "c" (constant), "ct"
            (constant and trend). Defaults to "c".
        max_lag (int | None, optional): The largest number of lagged differences k_max the MAIC
            search tries. Defaults to the Schwert (1989) rule of thumb, capped at (n - 5) // 3
            for short samples.

    Returns:
        pd.Series: The MZα, MZt, MSB and MPT statistics, their 5% critical values, the lags and
        observations used, and whether MZt rejects the unit root at the 5% level.
    """
    if regression not in ["c", "ct"]:
        raise InvalidArgumentError(
            "regression must be 'c' (constant) or 'ct' (constant and trend)."
        )

    values = series.dropna().to_numpy(dtype=float)
    critical_values = NG_PERRON_CRITICAL_VALUES[regression]
    result = {
        "MZa Statistic": np.nan,
        "MZt Statistic": np.nan,
        "MSB Statistic": np.nan,
        "MPT Statistic": np.nan,
        "MZa Critical Value 5%": critical_values["MZa"][1],
        "MZt Critical Value 5%": critical_values["MZt"][1],
        "MSB Critical Value 5%": critical_values["MSB"][1],
        "MPT Critical Value 5%": critical_values["MPT"][1],
        "Lags Used": np.nan,
        "Observations": np.nan,
        "Reject Unit Root (5%)": False,
    }
    observations = len(values)
    # A constant series has a GLS-detrended series of zeros, which leaves the spectral density
    # estimate at zero and every statistic undefined.
    if observations < MINIMUM_TEST_OBSERVATIONS or np.ptp(values) == 0:
        return pd.Series(result)

    detrended = get_gls_detrended(values, regression)[0]
    maximum = max_lag if max_lag is not None else default_max_lag(observations)
    common = observations - 1 - maximum
    lagged_squares = float(
        detrended[maximum : observations - 1] @ detrended[maximum:-1]
    )

    criteria = []
    for lag in range(maximum + 1):
        level, _, variance, _, rows = get_autoregressive_fit(
            detrended, lag, start=maximum
        )
        # σ̂ₖ² on the common sample divided by its length, as Ng and Perron define it.
        variance = variance * (rows - lag - 1) / common
        tau = level**2 * lagged_squares / variance
        criteria.append(np.log(variance) + 2 * (tau + lag) / common)
    lags = int(np.argmin(criteria))

    _, _, variance, lag_sum, _ = get_autoregressive_fit(detrended, lags)
    spectral_density = variance / (1 - lag_sum) ** 2

    c_bar = GLS_LOCAL_TO_UNITY[regression]
    kappa = float(detrended[:-1] @ detrended[:-1]) / observations**2
    last = detrended[-1] ** 2 / observations
    mz_alpha = (last - spectral_density) / (2 * kappa)
    msb = np.sqrt(kappa / spectral_density)
    mpt = (
        (c_bar**2 * kappa - c_bar * last) / spectral_density
        if regression == "c"
        else (c_bar**2 * kappa + (1 - c_bar) * last) / spectral_density
    )

    result.update(
        {
            "MZa Statistic": mz_alpha,
            "MZt Statistic": mz_alpha * msb,
            "MSB Statistic": msb,
            "MPT Statistic": mpt,
            "Lags Used": lags,
            "Observations": observations,
            "Reject Unit Root (5%)": bool(mz_alpha * msb < critical_values["MZt"][1]),
        }
    )

    return pd.Series(result)
