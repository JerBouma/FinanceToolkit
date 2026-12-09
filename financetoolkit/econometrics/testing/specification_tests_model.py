"""Specification Tests Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

from financetoolkit.econometrics.least_squares_model import (
    fit_least_squares,
    get_wald_statistic,
)
from financetoolkit.econometrics.regression import regression_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# The conventional 5% level for the boolean 'reject' flags in this module.
SIGNIFICANCE_LEVEL = 0.05

# Rule-of-thumb bands around 2; Durbin-Watson has no closed-form p-value.
DURBIN_WATSON_LOWER_BAND = 1.5
DURBIN_WATSON_UPPER_BAND = 2.5

# The nested F-test needs at least one added power term beyond the linear fit.
MINIMUM_RESET_POWER = 2

# The cluster labels and the HAC lag are not part of a regression result, so a RESET refit cannot reproduce those two estimators -- see `get_ramsey_reset_test`'s Notes.  # noqa: E501
UNSUPPORTED_RESET_COV_TYPES = ("cluster", "HAC")

# A heteroskedasticity test needs a constant and at least one other regressor.
MINIMUM_HETEROSKEDASTICITY_REGRESSORS = 2

# A sum of squared residuals at most this share of the dependent variable's is rounding noise.
PERFECT_FIT_TOLERANCE = 1e-20


def _with_constant(design: np.ndarray) -> np.ndarray:
    """
    Prepends a column of ones to `design` unless one of its columns already is a nonzero
    constant, so an auxiliary regression always has an intercept. The check is on a
    nonzero constant column only, as statsmodels' `add_constant(has_constant="skip")`.
    """
    column_maximum = design.max(axis=0)
    if np.any((column_maximum == design.min(axis=0)) & (column_maximum != 0)):
        return design
    return np.column_stack([np.ones(design.shape[0]), design])


def _is_perfect_fit(result: dict) -> bool:
    """
    Whether the regression fits its dependent variable exactly: residuals that are only
    rounding noise (relative to the dependent variable) carry no information about their
    variance or autocorrelation, so the tests on them are not defined.
    """
    residuals = np.asarray(result["residuals"], dtype=float)
    dependent = residuals + np.asarray(result["fitted_values"], dtype=float)
    return bool(np.sum(residuals**2) <= PERFECT_FIT_TOLERANCE * np.sum(dependent**2))


def _get_heteroskedasticity_lm(
    residuals: np.ndarray,
    auxiliary_design: np.ndarray,
    test_name: str,
    perfect_fit: bool = False,
) -> tuple[float, float]:
    """
    The LM statistic n * R² of the regression of the squared residuals on
    `auxiliary_design` (which holds a constant) and its chi-squared p-value, with the
    degrees of freedom the rank of the design minus the constant, so a duplicated
    column (the square of a 0/1 dummy) is not counted twice.
    """
    if auxiliary_design.shape[1] < MINIMUM_HETEROSKEDASTICITY_REGRESSORS:
        raise InvalidArgumentError(
            f"The {test_name} test requires exog to have at least two columns where "
            "one is a constant."
        )

    if perfect_fit:
        return np.nan, np.nan

    auxiliary = fit_least_squares(residuals**2, auxiliary_design)
    lm_statistic = len(residuals) * auxiliary["r_squared"]
    p_value = stats.chi2.sf(lm_statistic, auxiliary["rank"] - 1)

    return float(lm_statistic), float(p_value)


def get_breusch_pagan_test(result: dict) -> pd.Series:
    """
    Calculate the Breusch-Pagan test: whether the residual variance of a fitted OLS
    regression changes with its regressors (heteroskedasticity).

    Also known as: BP test, Breusch-Pagan-Godfrey test.

    The test regresses the *squared* residuals of the original model on the
    original regressors (`result["design_matrix"]`) and tests whether the
    resulting R-squared of that auxiliary regression is significantly
    different from zero:

    - e_t^2 = a_0 + SUM_i(a_i * x_it) + v_t
    - LM = n * R^2_auxiliary

    This is the studentized form of Koenker (1981), which is also statsmodels' default:
    unlike the original Breusch-Pagan statistic (half the explained
    sum of squares of the auxiliary regression on the scaled squared residuals), it
    does not assume normally distributed errors, which matters for fat-tailed returns.
    It is asymptotically chi-squared distributed with `k - 1` degrees of
    freedom under the null hypothesis of homoskedasticity (constant residual
    variance), where `k` is the number of parameters in the auxiliary
    regression.

    A significant result (low p-value) indicates that the residual variance is
    related to the level of the regressors -- e.g. errors grow (or shrink)
    systematically as a regressor increases -- which means the OLS standard
    errors, t-statistics and p-values (which assume constant residual
    variance) are no longer reliable, even though the coefficient estimates
    themselves remain unbiased. `get_white_test` is a more general (but less
    powerful, given many regressors) alternative that also catches non-linear
    forms of heteroskedasticity that Breusch-Pagan can miss; `regression_model.get_wls`
    is a remedy once heteroskedasticity is detected.

    For more information about the method, see the following paper:

    - Breusch, T.S., & Pagan, A.R. (1979). "A Simple Test for Heteroscedasticity
    and Random Coefficient Variation." Econometrica, 47(5), 1287-1294.
    - Koenker, R. (1981). "A Note on Studentizing a Test for Heteroscedasticity."
    Journal of Econometrics, 17(1), 107-112.

    Referenced against:
    - statsmodels, het_breuschpagan: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_breuschpagan.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.

    Returns:
        pd.Series: The (studentized) Breusch-Pagan LM statistic, its p-value, and whether
        homoskedasticity is rejected at the 5% level.

    Raises:
        ValueError: If the design has no regressor besides the constant.

    Notes:
    - Uses `result["design_matrix"]` (the design matrix actually used to fit `result`) as
    the regressors of the auxiliary regression, exactly as specified in the original
    Breusch-Pagan (1979) formulation.
    - The auxiliary regression always includes a constant, also when `result` was fitted
    without one: the LM statistic is built on the centered R-squared and its `k - 1`
    degrees of freedom count the non-constant regressors.
    """
    lm_statistic, p_value = _get_heteroskedasticity_lm(
        result["residuals"],
        _with_constant(result["design_matrix"]),
        "Breusch-Pagan",
        _is_perfect_fit(result),
    )

    return pd.Series(
        {
            "Breusch-Pagan Statistic": lm_statistic,
            "P-Value": p_value,
            "Reject Homoskedasticity (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_white_test(result: dict) -> pd.Series:
    """
    Calculate White's test: whether the residual variance of a fitted OLS regression changes
    with its regressors, their squares or their cross-products (heteroskedasticity of any form).

    Also known as: White's general test.

    A more general version of `get_breusch_pagan_test`: rather than regressing
    the squared residuals on only the original regressors, the auxiliary
    regression uses the full second-order polynomial expansion of the original
    (non-constant) regressors -- each regressor, its square, and every pairwise
    cross-product:

    - e_t^2 = a_0 + SUM_i(a_i * x_it) + SUM_i(b_i * x_it^2) + SUM_{i<j}(c_ij * x_it * x_jt) + v_t

    - LM = n * R^2_auxiliary

    Same construction as Breusch-Pagan, chi-squared distributed with degrees of
    freedom equal to the number of terms in the polynomial expansion (the rank of the
    auxiliary design minus the constant, so a term that duplicates another, such as
    the square of a 0/1 dummy, is counted once).

    Because it also picks up non-linear and cross-regressor heteroskedasticity
    patterns that Breusch-Pagan cannot (which only allows a linear relationship
    between the regressors and the residual variance), White's test is more
    robust to the *form* of heteroskedasticity. That generality comes at the
    cost of power with many regressors, since the auxiliary regression's size
    grows quadratically in the number of regressors while the sample size does
    not.

    For more information about the method, see the following paper:

    - White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix
    Estimator and a Direct Test for Heteroskedasticity." Econometrica, 48(4),
    817-838.

    Referenced against:
    - statsmodels, het_white: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_white.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.

    Returns:
        pd.Series: White's LM statistic, its p-value, and whether homoskedasticity is
        rejected at the 5% level.

    Raises:
        ValueError: If the design has no regressor besides the constant.

    Notes:
    - The auxiliary regression always includes a constant and the regressors' levels,
    also when `result` was fitted without a constant: the products of every pair of columns
    of the design with a constant include the constant itself and each level.
    """
    design = _with_constant(result["design_matrix"])
    first, second = np.triu_indices(design.shape[1])
    lm_statistic, p_value = _get_heteroskedasticity_lm(
        result["residuals"],
        design[:, first] * design[:, second],
        "White's",
        _is_perfect_fit(result),
    )

    return pd.Series(
        {
            "White Statistic": lm_statistic,
            "P-Value": p_value,
            "Reject Homoskedasticity (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_durbin_watson_test(result: dict) -> pd.Series:
    """
    Calculate the Durbin-Watson statistic: whether consecutive residuals of a fitted OLS
    regression are correlated (first-order autocorrelation).

    Also known as: DW statistic.

    The formula is as follows:

    - DW = sum(t=2..n, (e_t - e_{t-1})^2) / sum(t=1..n, e_t^2)

    The statistic ranges from 0 to 4. A value near 2 indicates no first-order
    autocorrelation; values below 2 indicate positive autocorrelation
    (consecutive residuals tend to have the same sign -- common in time series
    with an omitted trend or lagged effect); values above 2 indicate negative
    autocorrelation (consecutive residuals tend to alternate in sign). Detecting
    autocorrelated residuals matters because, like heteroskedasticity, it leaves
    OLS coefficients unbiased but invalidates the reported standard errors --
    GLS with an AR(1) error covariance (`regression_model.get_gls`) is a standard remedy.

    For more information about the method, see the following paper:

    - Durbin, J., & Watson, G.S. (1950). "Testing for Serial Correlation in
    Least Squares Regression I." Biometrika, 37(3/4), 409-428.

    Referenced against:
    - statsmodels, durbin_watson: https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.durbin_watson.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.

    Returns:
        pd.Series: The Durbin-Watson statistic and an approximate interpretation flag.

    Notes:
    - Unlike the other tests in this module, Durbin-Watson does not have a simple
    closed-form p-value at a stated significance level -- the classical Durbin-Watson
    tables give upper (`d_U`) and lower (`d_L`) critical bounds (which depend on `n`,
    `k`, and a chosen significance level, and leave an inconclusive region between
    them) rather than an exact distribution. The "Interpretation" returned here is
    therefore only an approximate rule of thumb (`DW < 1.5` -> "Positive Autocorrelation
    Likely", `DW > 2.5` -> "Negative Autocorrelation Likely", otherwise -> "No Strong
    Evidence"), not a formal hypothesis test at a stated significance level.
    """
    residuals = result["residuals"]
    durbin_watson_statistic = (
        np.nan
        if _is_perfect_fit(result)
        else float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals**2))
    )

    if np.isnan(durbin_watson_statistic):
        interpretation = "Not Defined (Perfect Fit)"
    elif durbin_watson_statistic < DURBIN_WATSON_LOWER_BAND:
        interpretation = "Positive Autocorrelation Likely"
    elif durbin_watson_statistic > DURBIN_WATSON_UPPER_BAND:
        interpretation = "Negative Autocorrelation Likely"
    else:
        interpretation = "No Strong Evidence"

    return pd.Series(
        {
            "Durbin-Watson Statistic": durbin_watson_statistic,
            "Interpretation": interpretation,
        }
    )


def get_vif(x: pd.DataFrame) -> pd.Series:
    """
    Calculate the Variance Inflation Factor (VIF) of each regressor: how much its correlation
    with the other regressors (multicollinearity) inflates the variance of its coefficient.

    Also known as: VIF.

    Multicollinearity -- one regressor being (near) linearly predictable from
    the others -- does not bias OLS coefficients but inflates their standard
    errors, making individual coefficients look statistically insignificant
    even when the regressors jointly explain the dependent variable well. VIF
    quantifies this per regressor by regressing it on all *other* regressors:

    - VIF_i = 1 / (1 - R^2_i)

    Where `R^2_i` is the (centered) R-squared of regressing regressor `i` on a
    constant and all other regressors in `x`. A VIF of 1 means no correlation with the other
    regressors; a VIF of `V` means that regressor's coefficient variance is `V`
    times larger than it would be under no multicollinearity.

    Unlike the other functions in this module, VIF takes the raw regressor
    matrix directly rather than a fitted regression result dict -- multicollinearity
    is a property of the regressors alone, independent of any particular
    dependent variable or fitted model.

    For more information about the method, see the following paper:

    - Marquardt, D.W. (1970). "Generalized Inverses, Ridge Regression, Biased Linear
    Estimation, and Nonlinear Estimation." Technometrics, 12(3), 591-612.

    Referenced against:
    - statsmodels, variance_inflation_factor: https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html

    Args:
        x (pd.DataFrame): The regressor matrix, one column per regressor. A column
        named "Intercept" (e.g. from a regression result dict's `design_matrix` key,
        reassembled into a DataFrame), if present, is excluded automatically -- a
        constant is by definition uncorrelated with everything else and its VIF is
        not meaningful.

    Returns:
        pd.Series: The VIF of each regressor, indexed by column name.

    Raises:
        TypeError: If `x` is not a `pd.DataFrame`.

    Notes:
    - `VIF > 10` is the conventional rule-of-thumb threshold for concerning
    multicollinearity (`VIF > 5` is sometimes used as a stricter cutoff); `VIF < 1`
    is not possible by construction.
    - The auxiliary constant is always added, also when `x` already contains a
    constant column under some other name (an always-1 dummy, or a column with no
    variation over the sample), so every regressor is regressed on the same constant
    and the others. Such a constant column itself reports NaN: a regressor with no
    variance has no variance to inflate, so its VIF is undefined -- drop such a column
    before reading the result. A regressor that is an exact linear combination of the
    others has `R^2_i = 1` and a VIF of infinity.
    - Equals statsmodels' `variance_inflation_factor` on the design with a constant
    prepended.
    """
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"x must be a pd.DataFrame, received {type(x).__name__}.")

    regressor_names = [column for column in x.columns if column != "Intercept"]
    values = x[regressor_names].to_numpy(dtype=float)
    ones = np.ones((len(values), 1))

    vif_values = {}
    for index, regressor in enumerate(regressor_names):
        others = np.column_stack([ones, np.delete(values, index, axis=1)])
        r_squared = np.float64(fit_least_squares(values[:, index], others)["r_squared"])
        # A NumPy division, so an exact collinearity (R² = 1) gives inf rather than an error.  # noqa: E501
        with np.errstate(divide="ignore"):
            vif_values[regressor] = float(np.float64(1.0) / (1.0 - r_squared))

    return pd.Series(vif_values, name="VIF")


def get_ramsey_reset_test(result: dict, power: int = 3) -> pd.Series:
    """
    Calculate Ramsey's Regression Equation Specification Error Test (RESET): whether the
    linear functional form of a fitted OLS regression misses a non-linear term.

    Also known as: RESET test, Ramsey RESET.

    If the true relationship between `y` and `x` is non-linear (or a relevant
    non-linear transformation/omitted variable is missing), the fitted values
    of a linear model still carry information about that missing non-linearity.
    RESET tests for this indirectly: it augments the original regressors with
    powers of the fitted values (`fitted^2`, ..., `fitted^power`) and tests
    whether those added terms are jointly significant via a standard nested F-test
    comparing the restricted (original) and unrestricted (augmented) model:

    - y_t = x_t'beta + SUM_{j=2}^{power}(g_j * yhat_t^j) + u_t
    - F = W / q, with W the Wald statistic of g_2 = ... = g_power = 0
    - F = ((RSS_r - RSS_u) / q) / (RSS_u / (n - k_u)) for the classical covariance

    Where `RSS_r`/`RSS_u` are the restricted/unrestricted residual sums of
    squares, `q` is the number of added power terms (`power - 1`), `n` is the
    number of observations and `k_u` is the number of parameters in the
    unrestricted model. Under the null hypothesis that the linear form is
    correctly specified, `F` is $$F(q, n - k_u)$$ distributed.

    A significant result (low p-value) suggests the linear functional form is
    misspecified -- e.g. a squared or interaction term, or a transformation
    (log, etc.) of a regressor, is missing from the model. RESET flags *that*
    something is likely missing without saying *what*; it is not, by itself, a
    prescription for which term to add.

    For more information about the method, see the following paper:

    - Ramsey, J.B. (1969). "Tests for Specification Errors in Classical Linear
    Least-Squares Regression Analysis." Journal of the Royal Statistical
    Society, Series B, 31(2), 350-371.

    Referenced against:
    - statsmodels, linear_reset: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_reset.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.
        power (int, optional): The highest power of the fitted values to add,
        i.e. `fitted^2` through `fitted^power` are added. Defaults to 3.

    Returns:
        pd.Series: The RESET F-statistic, its p-value, and whether correct
        specification is rejected at the 5% level.

    Raises:
        ValueError: If `power` is less than 2, `result` was fit with a "cluster" or
        "HAC" covariance estimator (see Notes), or the augmented design is
        rank-deficient or has too few observations relative to its parameters.

    Notes:
    - The Wald test on the added power terms uses the SAME covariance estimator
    `result` itself was fit with, so a RESET on a heteroskedasticity-robust fit is
    itself heteroskedasticity-robust. Reporting the classical statistic for a robust
    fit would understate it (or overstate it) by whatever the robust correction is
    worth -- exactly the reason the fit requested a robust covariance in the first
    place.
    - Cluster-robust and HAC fits are rejected rather than silently downgraded to the
    classical statistic: a regression result does not keep the cluster labels or the
    HAC lag, so the augmented refit cannot reproduce those two estimators. Refit with an
    HC0 to HC3 covariance to run RESET on it.
    - The augmented model is always refit by ordinary least squares on the design
    matrix and the powers of the OLS fitted values, so for a `get_wls`/`get_gls` fit
    this is the RESET test of the OLS fit of the same `y` on the same `X`, not of a
    weighted one.
    - Equals statsmodels' `linear_reset` on the powers of the fitted values, in its F form.
    """
    if power < MINIMUM_RESET_POWER:
        raise InvalidArgumentError(
            f"power must be at least {MINIMUM_RESET_POWER}, received {power}."
        )

    cov_type = result.get("cov_type", "nonrobust")
    if cov_type in UNSUPPORTED_RESET_COV_TYPES:
        raise InvalidArgumentError(
            f"get_ramsey_reset_test cannot honour a {cov_type!r} covariance "
            "estimator -- the regression result does not keep the "
            "clusters/lags it needs. Refit with an 'HC0'..'HC3' covariance (or "
            "'nonrobust') to run RESET on it."
        )

    # y is recoverable as fitted_values + residuals, by construction.
    target = result["fitted_values"] + result["residuals"]

    design = result["design_matrix"]
    fitted = fit_least_squares(target, design)["fitted_values"]
    augmented = np.column_stack(
        [design, *[fitted**exponent for exponent in range(2, power + 1)]]
    )

    try:
        regression_model._validate_design(augmented, target)
    except ValueError as error:
        raise type(error)(
            "Could not fit the RESET-augmented regression -- the augmented design "
            "may be rank-deficient or have too few observations relative to its "
            "parameters."
        ) from error

    augmented_fit = fit_least_squares(target, augmented, cov_type=cov_type)
    added_terms = power - 1
    restriction_matrix = np.eye(added_terms, augmented.shape[1], k=design.shape[1])
    wald_statistic, restrictions = get_wald_statistic(
        augmented_fit["coefficients"],
        augmented_fit["covariance_matrix"],
        restriction_matrix,
    )

    f_statistic = wald_statistic / restrictions
    p_value = float(
        stats.f.sf(f_statistic, restrictions, augmented_fit["degrees_of_freedom"])
    )

    return pd.Series(
        {
            "RESET F-Statistic": f_statistic,
            "P-Value": p_value,
            "Reject Correct Specification (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_chow_test(
    result_full: dict,
    x: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    break_index: int,
    add_constant: bool = True,
) -> pd.Series:
    """
    Calculate the Chow test: whether the coefficients of a regression differ before and
    after a known break point (a structural break).

    Also known as: Chow breakpoint test.

    Splits the sample into a "before" and "after" sub-sample at `break_index`,
    fits OLS separately on each (via `regression_model.get_ols`), and F-tests whether allowing the coefficients to
    differ across the two sub-samples significantly reduces the combined
    residual sum of squares relative to the single pooled regression
    (`result_full`, fit on the entire, unsplit sample):

    - F = ((RSS_pooled - (RSS_1 + RSS_2)) / k) / ((RSS_1 + RSS_2) / (n - 2k))

    Where `RSS_pooled` is `result_full`'s residual sum of squares, `RSS_1`/`RSS_2`
    are the residual sums of squares of the "before"/"after" sub-sample
    regressions, `k` is the number of parameters (assumed identical across the
    pooled and both sub-sample models) and `n` is the total number of
    observations. Under the null hypothesis of no structural break (the same
    coefficients apply throughout), `F` is F(k, n - 2k) distributed.

    A significant result (low p-value) indicates that the regression
    relationship differs meaningfully before versus after `break_index` --
    e.g. a regime change, a policy shift, or a structural event -- meaning a
    single pooled model is misspecified across the full sample.

    For more information about the method, see the following paper:

    - Chow, G.C. (1960). "Tests of Equality Between Sets of Coefficients in Two
    Linear Regressions." Econometrica, 28(3), 591-605.

    Args:
        result_full (dict): The OLS regression fit on the entire (unsplit)
        sample, from `regression_model.get_ols`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s),
        matching the same sample (and row order) that produced `result_full`, excluding any
        constant column -- pass the same `x` originally given to `get_ols`, not
        `result_full["design_matrix"]`.
        y (pd.Series | np.ndarray): The dependent variable, matching `x`.
        break_index (int): The positional index (0-based) at which to split the sample --
        rows `[0, break_index)` form the "before" sub-sample, rows `[break_index, n)` form
        the "after" sub-sample.
        add_constant (bool, optional): Whether to include an intercept in both sub-sample
        regressions (should match how `result_full` itself was fit). Defaults to True.

    Returns:
        pd.Series: The Chow F-statistic, its p-value, and whether no structural break is
        rejected at the 5% level.

    Raises:
        TypeError: If `x` or `y` is not one of the accepted types.
        ValueError: If `break_index` does not leave at least one observation on each side,
        or either sub-sample has too few observations to estimate its `k` parameters.
    """
    x_values, _ = regression_model._to_design_matrix(x, add_constant=False)
    y_values = regression_model._to_target_vector(y)

    n_observations = x_values.shape[0]

    if not 0 < break_index < n_observations:
        raise InvalidArgumentError(
            f"break_index must leave at least one observation on each side of the "
            f"split -- received break_index={break_index} for {n_observations} "
            f"observations."
        )

    k_parameters = x_values.shape[1] + (1 if add_constant else 0)
    n_before = break_index
    n_after = n_observations - break_index

    if n_before <= k_parameters:
        raise ValueError(
            f"Not enough observations before break_index ({n_before}) to estimate "
            f"{k_parameters} parameters -- need strictly more observations than "
            f"parameters in the 'before' sub-sample."
        )
    if n_after <= k_parameters:
        raise ValueError(
            f"Not enough observations after break_index ({n_after}) to estimate "
            f"{k_parameters} parameters -- need strictly more observations than "
            f"parameters in the 'after' sub-sample."
        )

    result_before = regression_model.get_ols(
        y_values[:break_index], x_values[:break_index], add_constant=add_constant
    )
    result_after = regression_model.get_ols(
        y_values[break_index:], x_values[break_index:], add_constant=add_constant
    )

    residual_sum_of_squares_pooled = float(np.sum(result_full["residuals"] ** 2))
    residual_sum_of_squares_before = float(np.sum(result_before["residuals"] ** 2))
    residual_sum_of_squares_after = float(np.sum(result_after["residuals"] ** 2))
    residual_sum_of_squares_split = (
        residual_sum_of_squares_before + residual_sum_of_squares_after
    )

    denominator_degrees_of_freedom = n_observations - 2 * k_parameters

    f_statistic = (
        (residual_sum_of_squares_pooled - residual_sum_of_squares_split) / k_parameters
    ) / (residual_sum_of_squares_split / denominator_degrees_of_freedom)
    p_value = stats.f.sf(f_statistic, k_parameters, denominator_degrees_of_freedom)

    return pd.Series(
        {
            "Chow F-Statistic": f_statistic,
            "P-Value": p_value,
            "Reject No Structural Break (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_breusch_godfrey_test(result: dict, lags: int = 1) -> pd.Series:
    """
    Calculate the Breusch-Godfrey test: whether the residuals of a fitted OLS regression are
    correlated with their own past values up to a number of lags, which stays valid when the
    regressors include lagged dependent values (where the Durbin-Watson statistic does not).

    The formula is as follows:

    - e_t = x_t' * a + sum(j=1..p, rho_j * e(t-j)) + v_t
    - LM = n * R^2
    - R^2 = 1 - SSR / sum((e_t - bar(e))^2)
    - F = ((SSR_0 - SSR) / p) / (SSR / (n - k - p))

    The first line is the auxiliary regression of the OLS residuals on the regressors and
    p = `lags` lagged residuals, with the residuals before the sample set to 0; $$R^2$$ is that
    of the auxiliary regression (with a constant) and LM is chi-squared with p degrees of
    freedom. $$SSR_0$$ is the fit without the lags (the sum of $$e_t^2$$ when the regression has a
    constant) and k the number of regressors; F is $$F(p, n - k - p)$$ distributed.

    For more information about the method, see the following papers:

    - Breusch, T.S. (1978). "Testing for Autocorrelation in Dynamic Linear Models."
    Australian Economic Papers, 17(31), 334-355.
    - Godfrey, L.G. (1978). "Testing Against General Autoregressive and Moving Average Error
    Models when the Regressors Include Lagged Dependent Variables." Econometrica, 46(6),
    1293-1301.

    Also known as: Breusch-Godfrey test, BG test, serial correlation LM test, Godfrey test.

    Referenced against:
    - statsmodels, acorr_breusch_godfrey: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_breusch_godfrey.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.
        lags (int, optional): The number of lagged residuals p. Defaults to 1.

    Returns:
        pd.Series: The LM statistic and its p-value, the F-statistic and its p-value, and
        whether no serial correlation is rejected at the 5% level (by the LM test).
    """
    if lags < 1:
        raise InvalidArgumentError(f"lags must be at least 1, received {lags}.")

    residuals = np.asarray(result["residuals"], dtype=float)
    design = np.asarray(result["design_matrix"], dtype=float)
    observations = len(residuals)
    lagged = np.column_stack(
        [
            np.concatenate([np.zeros(lag), residuals[:-lag]])
            for lag in range(1, lags + 1)
        ]
    )
    auxiliary = fit_least_squares(
        residuals, _with_constant(np.column_stack([design, lagged]))
    )
    residual_sum = float(auxiliary["sum_of_squared_residuals"])
    # The R² of the auxiliary regression is centred, and the F-test compares it with the fit
    # without the lags; both equal the plain e'e versions when the regression has a constant.
    centred = residuals - residuals.mean()
    restricted = float(
        fit_least_squares(residuals, _with_constant(design))["sum_of_squared_residuals"]
    )

    lm_statistic = observations * (1 - residual_sum / float(centred @ centred))
    freedom = observations - auxiliary["rank"]
    f_statistic = ((restricted - residual_sum) / lags) / (residual_sum / freedom)
    lm_p_value = float(stats.chi2.sf(lm_statistic, lags))

    return pd.Series(
        {
            "Breusch-Godfrey LM Statistic": lm_statistic,
            "LM P-Value": lm_p_value,
            "F-Statistic": f_statistic,
            "F P-Value": float(stats.f.sf(f_statistic, lags, freedom)),
            "Reject No Serial Correlation (5%)": bool(lm_p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_goldfeld_quandt_test(result: dict) -> pd.Series:
    """
    Calculate the Goldfeld-Quandt test: whether the residual variance of a regression differs
    between the first and the second half of the sample.

    The formula is as follows:

    - n_1 = floor(n / 2)
    - n_2 = n - n_1
    - F = (SSR_2 / (n_2 - k)) / (SSR_1 / (n_1 - k))

    The regression is fitted again on the first $$n_1$$ and on the last $$n_2$$ observations, in
    time order. F is F-distributed with $$n_2 - k$$ and $$n_1 - k$$ degrees of freedom. The p-value is
    two-sided: twice the smaller tail probability, as a variance can rise or fall.

    For more information about the method, see the following paper:

    - Goldfeld, S.M. and Quandt, R.E. (1965). "Some Tests for Homoscedasticity." Journal of
    the American Statistical Association, 60(310), 539-547.

    Also known as: Goldfeld-Quandt test, GQ test, variance break test.

    Referenced against:
    - statsmodels, het_goldfeldquandt: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_goldfeldquandt.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.

    Returns:
        pd.Series: The F-statistic, its two-sided p-value and whether homoskedasticity is
        rejected at the 5% level.
    """
    design = np.asarray(result["design_matrix"], dtype=float)
    target = np.asarray(result["fitted_values"] + result["residuals"], dtype=float)
    observations, parameters = design.shape
    split = observations // 2
    if split <= parameters or observations - split <= parameters:
        raise ValueError(
            "The Goldfeld-Quandt test needs more observations than parameters in each half."
        )

    first = fit_least_squares(target[:split], design[:split])
    second = fit_least_squares(target[split:], design[split:])
    first_freedom = split - first["rank"]
    second_freedom = observations - split - second["rank"]
    f_statistic = (second["sum_of_squared_residuals"] / second_freedom) / (
        first["sum_of_squared_residuals"] / first_freedom
    )
    p_value = float(
        2
        * min(
            stats.f.sf(f_statistic, second_freedom, first_freedom),
            stats.f.cdf(f_statistic, second_freedom, first_freedom),
        )
    )

    return pd.Series(
        {
            "Goldfeld-Quandt F-Statistic": float(f_statistic),
            "P-Value": p_value,
            "Reject Homoskedasticity (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_rainbow_test(result: dict, fraction: float = 0.5) -> pd.Series:
    """
    Calculate the Rainbow test of Utts (1982): whether a regression fitted on the central part
    of the sample fits the whole sample as well, which fails when the relation is not linear
    or changes over the sample.

    The formula is as follows:

    - Start = ceil(n * (1 - `fraction`) / 2)
    - n_c = floor(n * `fraction`)
    - F = ((SSR - SSR_c) / (n - n_c)) / (SSR_c / (n_c - k))

    with the central subsample the $$n_c$$ observations from Start on, in time order, and $$SSR_c$$
    the residual sum of squares of the central fit. F is F-distributed with $$n - n_c$$ and
    $$n_c - k$$ degrees of freedom.

    For more information about the method, see the following paper:

    - Utts, J.M. (1982). "The Rainbow Test for Lack of Fit in Regression." Communications in
    Statistics - Theory and Methods, 11(24), 2801-2815.

    Also known as: Rainbow test, Utts test, linearity test.

    Referenced against:
    - statsmodels, linear_rainbow: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_rainbow.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.
        fraction (float, optional): The share of the observations in the central fit.
            Defaults to 0.5.

    Returns:
        pd.Series: The F-statistic, its p-value and whether linearity is rejected at the 5%
        level.
    """
    design = np.asarray(result["design_matrix"], dtype=float)
    target = np.asarray(result["fitted_values"] + result["residuals"], dtype=float)
    observations = len(target)
    first = int(np.ceil(0.5 * (1 - fraction) * observations))
    last = int(np.floor(first + fraction * observations))
    central = fit_least_squares(target[first:last], design[first:last])
    central_observations = last - first
    numerator_freedom = observations - central_observations
    denominator_freedom = central_observations - central["rank"]
    f_statistic = (
        (
            float(result["sum_of_squared_residuals"])
            - central["sum_of_squared_residuals"]
        )
        / numerator_freedom
    ) / (central["sum_of_squared_residuals"] / denominator_freedom)
    p_value = float(stats.f.sf(f_statistic, numerator_freedom, denominator_freedom))

    return pd.Series(
        {
            "Rainbow F-Statistic": float(f_statistic),
            "P-Value": p_value,
            "Reject Correct Specification (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_recursive_residuals(target: np.ndarray, design: np.ndarray) -> np.ndarray:
    """
    Calculate the recursive residuals of a regression: the standardized one-step-ahead
    forecast errors of the regression fitted on the observations before each one.

    The formula is as follows:

    - w_t = (y_t - x_t' * hat(b(t-1))) / sqrt(1 + x_t' * (X(t-1)' * X(t-1))^(-1) * x_t)

    for $$t = k + 1$$, ..., n, with $$hat(b(t-1))$$ the OLS fit on the first $$t - 1$$ observations $$X(t-1)$$.

    Args:
        target (np.ndarray): The dependent variable, shape `(n,)`.
        design (np.ndarray): The regressors, shape `(n, k)`.

    Returns:
        np.ndarray: The n - k recursive residuals.
    """
    parameters = design.shape[1]
    residuals = []
    for position in range(parameters, len(target)):
        earlier = design[:position]
        inverse = np.linalg.pinv(earlier.T @ earlier)
        coefficients = inverse @ (earlier.T @ target[:position])
        row = design[position]
        residuals.append(
            (target[position] - row @ coefficients) / np.sqrt(1 + row @ inverse @ row)
        )

    return np.array(residuals)


def get_harvey_collier_test(result: dict) -> pd.Series:
    """
    Calculate the Harvey-Collier test: whether the recursive residuals of a regression have a
    mean of zero, which fails when the relation is not linear in the order of the sample.

    The formula is as follows:

    - t = sqrt(m) * bar(w) / s_w
    - m = n - k

    with $$w_t$$ the m recursive residuals (see `get_recursive_residuals`) and $$s_w$$ their standard
    deviation (with $$n - 1$$ in the denominator); t is Student-t with $$m - 1$$ degrees of freedom.

    For more information about the method, see the following paper:

    - Harvey, A.C. and Collier, P. (1977). "Testing for Functional Misspecification in
    Regression Analysis." Journal of Econometrics, 6(1), 103-119.

    Also known as: Harvey-Collier test, $$psi$$ test, recursive residual linearity test.

    Referenced against:
    - statsmodels, linear_harvey_collier: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_harvey_collier.html

    Args:
        result (dict): A fitted OLS regression, from `regression_model.get_ols`.

    Returns:
        pd.Series: The t-statistic, its two-sided p-value and whether linearity is rejected
        at the 5% level.
    """
    design = np.asarray(result["design_matrix"], dtype=float)
    target = np.asarray(result["fitted_values"] + result["residuals"], dtype=float)
    recursive = get_recursive_residuals(target, design)
    count = len(recursive)
    t_statistic = np.sqrt(count) * recursive.mean() / recursive.std(ddof=1)
    p_value = float(2 * stats.t.sf(abs(t_statistic), count - 1))

    return pd.Series(
        {
            "Harvey-Collier t-Statistic": float(t_statistic),
            "P-Value": p_value,
            "Reject Correct Specification (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_quandt_andrews_p_value(
    statistic: float, parameters: int, trim: float = 0.15
) -> float:
    """
    Calculate the asymptotic p-value of the Quandt-Andrews sup-Wald statistic: the tail
    probability of the supremum of a squared Bessel process of order `parameters` over the
    trimmed break fractions [π₀, 1 - π₀].

    The formula is as follows:

    - lambda = (1 - pi_0)^2 / pi_0^2
    - P Value = min(1, c^(k / 2) * exp(-c / 2) / (2^(k / 2) * Gamma(k / 2)) * ((1 - k / c) * ln(lambda) + 2 / c))

    with c the statistic, k = `parameters` and Gamma the gamma function; the p-value is an
    approximation.

    The approximation is accurate in the upper tail that matters for the test (it gives 5.1%
    at Andrews' 5% critical value 8.68 for one parameter and 15% trimming) and overstates
    large p-values.

    Args:
        statistic (float): The sup-Wald statistic c.
        parameters (int): The number of coefficients allowed to break k.
        trim (float, optional): The trimming π₀. Defaults to 0.15.

    Returns:
        float: The p-value.
    """
    ratio = (1 - trim) ** 2 / trim**2
    half = parameters / 2
    density = np.exp(
        half * np.log(statistic) - statistic / 2 - half * np.log(2) - gammaln(half)
    )
    tail = density * ((1 - parameters / statistic) * np.log(ratio) + 2 / statistic)

    return float(min(max(tail, 0.0), 1.0))


def get_quandt_andrews_test(
    target: np.ndarray, design: np.ndarray, trim: float = 0.15
) -> pd.Series:
    """
    Calculate the Quandt-Andrews test: whether the coefficients of a regression break at some
    unknown date, with the largest Chow statistic over all candidate dates.

    The formula is as follows:

    - Sup F = max(F(tau))
    - c = k * Sup F

    with $$F(tau)$$ the Chow F-statistic with the break at $$tau$$ (see `get_chow_test`), for every $$tau$$
    with $$tau / n$$ from `trim` to 1 - `trim`, and the date of the maximum the estimated break. The
    p-value is the asymptotic one of the sup-Wald statistic c (Andrews, 1993), see
    `get_quandt_andrews_p_value`, with k the number of coefficients.

    For more information about the method, see the following papers:

    - Quandt, R.E. (1960). "Tests of the Hypothesis that a Linear Regression System Obeys
    Two Separate Regimes." Journal of the American Statistical Association, 55(290),
    324-330.
    - Andrews, D.W.K. (1993). "Tests for Parameter Instability and Structural Change with
    Unknown Change Point." Econometrica, 61(4), 821-856.

    Also known as: Quandt-Andrews test, sup-F test, Quandt likelihood ratio test, QLR test,
    unknown break date test.

    Args:
        target (np.ndarray): The dependent variable, shape `(n,)`.
        design (np.ndarray): The regressors with the constant, shape `(n, k)`.
        trim (float, optional): The share of observations left out of the break search at each
            end. Defaults to 0.15.

    Returns:
        pd.Series: The Sup-F statistic, its p-value, the position of the break (the first
        observation after it) and whether no structural break is rejected at the 5% level.
    """
    if not 0 < trim < 0.5:  # noqa: PLR2004
        raise InvalidArgumentError("trim must be between 0 and 0.5, such as 0.15.")

    observations, parameters = design.shape
    pooled = fit_least_squares(target, design)["sum_of_squared_residuals"]
    first = max(int(np.floor(trim * observations)), parameters + 1)
    last = min(int(np.ceil((1 - trim) * observations)), observations - parameters - 1)
    if first > last:
        raise ValueError("Too few observations for the break search.")

    statistics = []
    for position in range(first, last + 1):
        split = (
            fit_least_squares(target[:position], design[:position])[
                "sum_of_squared_residuals"
            ]
            + fit_least_squares(target[position:], design[position:])[
                "sum_of_squared_residuals"
            ]
        )
        statistics.append(
            ((pooled - split) / parameters) / (split / (observations - 2 * parameters))
        )

    best = int(np.argmax(statistics))
    statistic = float(statistics[best])
    p_value = get_quandt_andrews_p_value(parameters * statistic, parameters, trim)

    return pd.Series(
        {
            "Sup-F Statistic": statistic,
            "P-Value": p_value,
            "Break Index": float(first + best),
            "Reject No Structural Break (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_non_nested_test(
    target: np.ndarray,
    design_a: np.ndarray,
    design_b: np.ndarray,
    method: str = "j_test",
) -> pd.Series:
    """
    Calculate a test between two non-nested regressions of the same dependent variable:
    whether model A holds up against the information in model B.

    The formula for the J test is as follows:

    - y = X_A * a + delta * hat(y_B) + u
    - t = hat(delta) / SE(hat(delta))

    fitted by OLS, with $$hat(y_B)$$ the fitted values of model B; model A is rejected when
    $$hat(y_B)$$ adds to it.

    The formula for the encompassing test is as follows:

    - y = X_A * a + Z_B * b + u
    - F = ((SSR_A - SSR) / q) / (SSR / (n - k))

    fitted by OLS, with $$Z_B$$ the columns of model B not in model A and q the columns of $$Z_B$$;
    model A is rejected when model B's own regressors add to it.

    The formula for the Cox test is as follows:

    - hat(sigma_A)^2 = SSR_A / n
    - hat(sigma_B)^2 = SSR_B / n
    - M_B = I - X_B * (X_B' * X_B)^(-1) * X_B'
    - hat(sigma_BA)^2 = hat(sigma_A)^2 + hat(beta_A)' * X_A' * M_B * X_A * hat(beta_A) / n
    - c = (n / 2) * ln(hat(sigma_B)^2 / hat(sigma_BA)^2)
    - v = (hat(sigma_A)^2 / hat(sigma_BA)^4) * hat(beta_A)' * X_A' * M_B * M_A * M_B * X_A * hat(beta_A)
    - q = c / sqrt(v)

    with q standard normal; model A is rejected when q is far from zero.

    For more information about the methods, see the following papers:

    - Davidson, R. and MacKinnon, J.G. (1981). "Several Tests for Model Specification in the
    Presence of Alternative Hypotheses." Econometrica, 49(3), 781-793.
    - Cox, D.R. (1961). "Tests of Separate Families of Hypotheses." Proceedings of the
    Fourth Berkeley Symposium on Mathematical Statistics and Probability, 1, 105-123.
    - Pesaran, M.H. (1974). "On the General Problem of Model Selection." Review of Economic
    Studies, 41(2), 153-171.
    - Mizon, G.E. and Richard, J.-F. (1986). "The Encompassing Principle and its Application
    to Testing Non-Nested Hypotheses." Econometrica, 54(3), 657-678.

    Also known as: J test, Davidson-MacKinnon J test, Cox test, Cox-Pesaran test,
    encompassing test, non-nested model test.

    Referenced against:
    - statsmodels, compare_j: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_j.html
    - statsmodels, compare_encompassing: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_encompassing.html
    - statsmodels, compare_cox: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_cox.html

    Args:
        target (np.ndarray): The dependent variable, shape `(n,)`.
        design_a (np.ndarray): The regressors of model A, with the constant.
        design_b (np.ndarray): The regressors of model B, with the constant.
        method (str, optional): The test. Options are: "j_test" (J test), "encompassing"
            (encompassing test), "cox" (Cox test). Defaults to "j_test".

    Returns:
        pd.Series: The statistic, its p-value and whether model A is rejected at the 5% level.
    """
    if method not in ("j_test", "encompassing", "cox"):
        raise InvalidArgumentError("method must be 'j_test', 'encompassing' or 'cox'.")

    observations = len(target)
    fit_a = fit_least_squares(target, design_a)
    fit_b = fit_least_squares(target, design_b)

    if method == "j_test":
        augmented = fit_least_squares(
            target, np.column_stack([design_a, fit_b["fitted_values"]])
        )
        statistic = float(augmented["t_statistics"][-1])
        p_value = float(2 * stats.t.sf(abs(statistic), augmented["degrees_of_freedom"]))
        name = "J t-Statistic"
    elif method == "encompassing":
        # Model B's columns that model A already spans add nothing and are left out.
        extra = [
            column
            for column in design_b.T
            if fit_least_squares(column, design_a)["sum_of_squared_residuals"]
            > 1e-12 * float(column @ column)
        ]
        combined = fit_least_squares(target, np.column_stack([design_a, *extra]))
        restrictions = len(extra)
        freedom = combined["degrees_of_freedom"]
        statistic = float(
            (
                (
                    fit_a["sum_of_squared_residuals"]
                    - combined["sum_of_squared_residuals"]
                )
                / restrictions
            )
            / (combined["sum_of_squared_residuals"] / freedom)
        )
        p_value = float(stats.f.sf(statistic, restrictions, freedom))
        name = "Encompassing F-Statistic"
    else:
        variance_a = fit_a["sum_of_squared_residuals"] / observations
        variance_b = fit_b["sum_of_squared_residuals"] / observations
        fitted_a = fit_a["fitted_values"]
        # M_B·X_A·β̂_A: the part of model A's fit that model B does not explain.
        unexplained = fitted_a - fit_least_squares(fitted_a, design_b)["fitted_values"]
        cross_variance = variance_a + float(unexplained @ unexplained) / observations
        statistic_c = observations / 2 * np.log(variance_b / cross_variance)
        projected = (
            unexplained - fit_least_squares(unexplained, design_a)["fitted_values"]
        )
        variance = variance_a / cross_variance**2 * float(projected @ projected)
        statistic = float(statistic_c / np.sqrt(variance))
        p_value = float(2 * stats.norm.sf(abs(statistic)))
        name = "Cox Statistic"

    return pd.Series(
        {
            name: statistic,
            "P-Value": p_value,
            "Reject Model A (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )
