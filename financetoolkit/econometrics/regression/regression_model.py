"""Regression Model"""

__docformat__ = "google"

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.econometrics.helpers import import_optional
from financetoolkit.econometrics.least_squares_model import (
    COVARIANCE_TYPES,
    fit_least_squares,
)
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()

TWO_DIMENSIONAL = 2

# Cluster-robust standard errors require at least 2 distinct clusters.
MINIMUM_CLUSTERS = 2

# Duplicated rows in a resample need more iterations than statsmodels' default 1000.
BOOTSTRAP_MAX_ITERATIONS = 10_000

# A standard deviation across bootstrap replicates needs more than one of them.
MINIMUM_CONVERGED_REPLICATES = 2


def _to_design_matrix(
    x: pd.DataFrame | pd.Series | np.ndarray, add_constant: bool
) -> tuple[np.ndarray, list[str]]:
    """
    Normalizes `x` into a 2D numpy design matrix plus a list of human-readable
    column names, optionally prepending a constant ("Intercept") column of ones.
    Shared by every regression function in this module so all of them accept the
    same flexible input types (a single `pd.Series`, a `pd.DataFrame` of multiple
    regressors, or a raw `np.ndarray`) and label their output consistently before
    fitting.
    """
    if isinstance(x, pd.DataFrame):
        feature_names = [str(column) for column in x.columns]
        values = x.to_numpy(dtype=float)
    elif isinstance(x, pd.Series):
        feature_names = [str(x.name) if x.name is not None else "X1"]
        values = x.to_numpy(dtype=float).reshape(-1, 1)
    elif isinstance(x, np.ndarray):
        values = x if x.ndim == TWO_DIMENSIONAL else x.reshape(-1, 1)
        feature_names = [f"X{i + 1}" for i in range(values.shape[1])]
    else:
        raise TypeError(
            f"x must be a pd.DataFrame, pd.Series or np.ndarray, received {type(x).__name__}."
        )

    if add_constant:
        values = np.column_stack([np.ones(values.shape[0]), values])
        feature_names = ["Intercept", *feature_names]

    return values, feature_names


def _to_target_vector(y: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(y, pd.Series):
        return y.to_numpy(dtype=float)
    if isinstance(y, np.ndarray):
        return y.astype(float)
    raise TypeError(
        f"y must be a pd.Series or np.ndarray, received {type(y).__name__}."
    )


def _validate_design(x: np.ndarray, y: np.ndarray) -> None:
    n, k = x.shape
    if n <= k:
        raise ValueError(
            f"Not enough observations ({n}) to estimate {k} parameters -- need "
            f"strictly more observations than parameters."
        )
    if np.linalg.matrix_rank(x) < k:
        raise ValueError(
            "The design matrix is rank-deficient (perfectly collinear regressors) -- "
            "OLS coefficients are not uniquely identified."
        )
    if len(y) != n:
        raise InvalidArgumentError(
            f"y and x must have the same number of observations, received {len(y)} "
            f"and {n} respectively."
        )


def default_hac_maxlags(observations: int) -> int:
    """
    Calculate the HAC truncation lag with the Newey & West (1994) rule of thumb for Bartlett
    weights.

    The rule is $$floor(4 * (n / 100)^(2/9))$$, e.g. 4 lags for 100 observations and 5 for 250.

    Args:
        observations (int): The number of observations in the regression.

    Returns:
        int: The maximum lag.
    """
    return int(np.floor(4 * (observations / 100) ** (2 / 9)))


def _validate_cov_type(
    cov_type: str,
    clusters: np.ndarray | None,
    lags: int | None = None,
    observations: int | None = None,
) -> int | None:
    """
    Validates the covariance options and returns the HAC truncation lag (None for the other
    estimators), the Newey & West (1994) rule of thumb when `lags` is not given.
    """
    check_option("cov_type", cov_type, COVARIANCE_TYPES)

    if cov_type == "HAC":
        if lags is None:
            if observations is None:
                raise InvalidArgumentError("lags must be provided when cov_type='HAC'.")
            lags = default_hac_maxlags(observations)
        if lags < 0:
            raise InvalidArgumentError(f"lags must be non-negative, received {lags}.")
        return lags

    if cov_type != "cluster":
        return None

    if clusters is None:
        raise InvalidArgumentError("clusters must be provided when cov_type='cluster'.")

    unique_clusters = np.unique(clusters)
    if len(unique_clusters) < MINIMUM_CLUSTERS:
        raise ValueError(
            "cluster-robust standard errors require at least 2 distinct clusters."
        )

    return None


def regression_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the coefficient table of a least squares fit: the Coefficient, Standard Error,
    t-Statistic and P-Value of every regressor.

    The table takes a `get_ols`, `get_wls` or `get_gls` result dict and is indexed by its
    feature names.

    Args:
        result (dict): A fitted regression result dict, as returned by `get_ols`,
        `get_wls` or `get_gls`.

    Returns:
        pd.DataFrame: The coefficient table.
    """
    return pd.DataFrame(
        {
            "Coefficient": result["coefficients"],
            "Standard Error": result["standard_errors"],
            "t-Statistic": result["t_statistics"],
            "P-Value": result["p_values"],
        },
        index=result["feature_names"],
    )


def _to_regression_result(
    fit: dict, feature_names: list[str], design_matrix: np.ndarray, cov_type: str
) -> dict:
    """
    Builds the shared regression result dict returned by `get_ols`/`get_wls`/`get_gls`
    from a `least_squares_model.fit_least_squares` fit -- one shared, reusable shape
    since every OLS-family estimator produces the same set of quantities (coefficients,
    their standard errors, residuals, fit statistics), just via a different weighting
    of the observations before the normal equations are solved. This is deliberately
    NOT the final, user-facing return value in most cases -- controller methods extract
    the specific piece(s) a caller needs (e.g. just the coefficient table, via
    `regression_summary_table`) into a plain `pd.DataFrame`/`pd.Series`, matching the
    rest of this codebase's convention -- but is the shared internal contract that
    `panel_data_model`, `specification_tests_model`, `hypothesis_testing_model` and
    `causal_inference_model` build their diagnostics and tests on top of, so that a
    Breusch-Pagan test, a VIF, or a Wald test all operate on an identical notion of "a
    fitted linear regression" regardless of which of the three estimators produced it.

    Keys:
        coefficients (np.ndarray): The estimated coefficients, shape `(k,)`.
        standard_errors (np.ndarray): The standard errors of the coefficients, shape `(k,)`.
        t_statistics (np.ndarray): The coefficients divided by their standard errors.
        p_values (np.ndarray): Two-sided p-values for those ratios. `cov_type="nonrobust"`
        reads them off the Student-T(n - k) distribution; every robust estimator
        ("HC0".."HC3", "cluster", "HAC") is an asymptotic result, so they come from
        the standard normal for those and `t_statistics` are then Wald
        z-statistics rather than exact finite-sample t-statistics.
        residuals (np.ndarray): The residuals `y - X @ coefficients`, in `y`'s
        original (unweighted) scale for every estimator including WLS/GLS -- the
        whitened residuals the normal equations are solved with are NOT what is stored
        here. Shape `(n,)`.
        fitted_values (np.ndarray): The fitted values `X @ coefficients`, shape `(n,)`.
        covariance_matrix (np.ndarray): The estimated covariance matrix of the
        coefficients, shape `(k, k)`.
        r_squared (float): The coefficient of determination. NaN when there is no
        variation in the outcome for the model to explain, which leaves it undefined.
        adjusted_r_squared (float): R-squared adjusted for the number of regressors.
        NaN under the same condition, and also once the residual degrees of freedom
        are exhausted (`n == k`), which leaves the adjustment itself undefined.
        residual_variance (float): The estimated residual variance,
        `sigma^2 = SSR / (n - k)` for OLS -- for WLS/GLS this is the WEIGHTED
        residual sum of squares divided by `(n - k)`, consistent with
        `standard_errors`/`covariance_matrix` also being computed on the weighted scale.
        sum_of_squared_residuals (float): The residual sum of squares on the whitened
        (weighted) scale, which the nested F-test compares.
        log_likelihood (float): The Gaussian log-likelihood, which the likelihood ratio
        test compares (see `least_squares_model.fit_least_squares` for its formula).
        degrees_of_freedom (int): `n - k`, the residual degrees of freedom.
        inference_degrees_of_freedom (int): The denominator degrees of freedom of a Wald
        F-test, `n - k`, or the number of clusters minus one for a "cluster" fit.
        n_observations (int): The number of observations used, `n`.
        n_parameters (int): The number of estimated parameters (including the
        intercept, if any), `k`.
        feature_names (list[str]): The name of each coefficient, in order.
        design_matrix (np.ndarray): The design matrix actually used in estimation
        (post constant-augmentation, pre any WLS/GLS whitening), shape `(n, k)`.
        cov_type (str): Which covariance estimator was used to compute
        `standard_errors`/`t_statistics`/`p_values`/`covariance_matrix` -- one of
        "nonrobust" (classical, assumes homoskedastic errors), "HC0"/"HC1"/"HC2"/"HC3"
        (heteroskedasticity-robust), "cluster" (cluster-robust) or "HAC" (Newey-West).
        See `get_ols`'s `cov_type` argument.
    """
    return {
        "coefficients": fit["coefficients"],
        "standard_errors": fit["standard_errors"],
        "t_statistics": fit["t_statistics"],
        "p_values": fit["p_values"],
        "residuals": fit["residuals"],
        "fitted_values": fit["fitted_values"],
        "covariance_matrix": fit["covariance_matrix"],
        "r_squared": fit["r_squared"],
        "adjusted_r_squared": fit["adjusted_r_squared"],
        "residual_variance": fit["residual_variance"],
        "sum_of_squared_residuals": fit["sum_of_squared_residuals"],
        "log_likelihood": fit["log_likelihood"],
        "degrees_of_freedom": fit["degrees_of_freedom"],
        "inference_degrees_of_freedom": fit["inference_degrees_of_freedom"],
        "n_observations": fit["n_observations"],
        "n_parameters": len(feature_names),
        "feature_names": feature_names,
        "design_matrix": design_matrix,
        "cov_type": cov_type,
    }


def get_ols(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
    cov_type: str = "nonrobust",
    clusters: pd.Series | np.ndarray | None = None,
    lags: int | None = None,
) -> dict:
    """
    Fit an Ordinary Least Squares (OLS) regression: how a series moves with one or more
    regressors, by minimizing the squared residuals.

    The fit uses `least_squares_model.fit_least_squares`.

    Also known as: linear regression, least squares regression.

    OLS estimates the coefficients `beta` that minimize the sum of squared
    residuals:

    - beta_hat = (X'X)^-1 X'y

    Under the classical assumptions (linearity, no perfect multicollinearity,
    homoskedastic and uncorrelated errors), this is the Best Linear Unbiased
    Estimator (BLUE, the Gauss-Markov theorem). The coefficients themselves stay
    unbiased even when errors are heteroskedastic -- what breaks is the classical
    (non-robust) standard errors, which is why a robust covariance can be chosen: use
    `specification_tests_model.get_breusch_pagan_test`/`get_white_test` to check for
    heteroskedasticity first, then refit with an HC1 covariance (or HC3 for small or
    moderate samples) if it's present, rather than switching estimator entirely.

    Referenced against:
    - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        A `pd.DataFrame` with one column per regressor, a single `pd.Series`, or a raw
        `(n,)`/`(n, k)` array are all accepted.
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.
        cov_type (str, optional): Which covariance estimator to use for the standard
        errors/t-statistics/p-values, one of:

        - "nonrobust": the classical `sigma^2 * (X'X)^-1` estimator, valid under
          homoskedastic errors. Defaults to this.
        - "HC0"/"HC1"/"HC2"/"HC3": heteroskedasticity-consistent ("robust"/"sandwich")
          estimators. HC1 matches the common `robust` option in other statistical
          software; HC3 is the more conservative, recommended choice for small/
          moderate samples.
        - "cluster": cluster-robust standard errors, valid under arbitrary
          within-cluster correlation (but requires independence ACROSS clusters).
          Requires `clusters`.
        - "HAC": Newey-West heteroskedasticity-and-autocorrelation-consistent
          standard errors -- valid under both heteroskedastic AND
          serially-correlated errors, the standard choice for time-series
          regressions in finance (HC-robust alone corrects for heteroskedasticity
          but assumes no autocorrelation). Uses `lags`, with Bartlett weights and
          without a small-sample degrees-of-freedom correction (statsmodels' default,
          which the values are referenced against).

        The p-values come from the Student-T(n - k) distribution for "nonrobust" and
        from the standard normal distribution for every robust estimator, which are
        asymptotic results (the t-statistics are then z-statistics).

        clusters (pd.Series | np.ndarray | None, optional): The cluster label for each
        observation, required (and only used) when `cov_type="cluster"`. Defaults to
        None.
        lags (int | None, optional): The maximum lag to include when estimating the
        HAC (Newey-West) covariance matrix, only used when `cov_type="HAC"`. Defaults
        to None, meaning the Newey & West (1994) rule of thumb
        `floor(4 * (n / 100)^(2/9))` with `n` the number of observations.

    Returns:
        dict: The fitted coefficients, their standard errors/t-statistics/
        p-values, residuals, fitted values, R-squared and related fit statistics -- see
        `_to_regression_result` for the full key list. Call `regression_summary_table`
        for a coefficient table.

    Raises:
        TypeError: If `y` or `x` is not one of the accepted types.
        ValueError: If there are not more observations than parameters, `x` is
        rank-deficient (perfectly collinear regressors), `cov_type` is not a
        recognized value, `cov_type="cluster"` without `clusters` (or with fewer
        than 2 distinct clusters), or HAC standard errors with a negative `lags`.

    Notes:
        Reference: Newey, W.K. & West, K.D. (1987). "A Simple, Positive
        Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance
        Matrix." Econometrica, 55(3), 703-708.
        Reference: Newey, W.K. & West, K.D. (1994). "Automatic Lag Selection in
        Covariance Matrix Estimation." Review of Economic Studies, 61(4), 631-653.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.regression import regression_model

    rng = np.random.default_rng(42)
    x = pd.Series(rng.standard_normal(100), name="Market Return")
    y = 0.02 + 1.2 * x + rng.standard_normal(100) * 0.05

    result = regression_model.get_ols(y, x)
    regression_model.regression_summary_table(result).round(4)
    ```

    Which returns:

    |               |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
    |:--------------|--------------:|-------------:|--------------:|----------:|
    | Intercept     |        0.0198 |       0.0049 |        4.0254 |    0.0001 |
    | Market Return |        1.206  |       0.0063 |      190.175  |    0      |
    """
    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)
    cluster_values = (
        clusters.to_numpy() if isinstance(clusters, pd.Series) else clusters
    )

    _validate_design(x_values, y_values)
    hac_maxlags = _validate_cov_type(
        cov_type, cluster_values, lags, observations=len(y_values)
    )

    fit = fit_least_squares(
        y_values,
        x_values,
        cov_type=cov_type,
        clusters=cluster_values,
        lags=hac_maxlags,
    )

    return _to_regression_result(fit, feature_names, x_values, cov_type)


def get_rolling_ols(
    y: pd.Series,
    x: pd.DataFrame,
    window: int = 252,
    expanding: bool = False,
) -> pd.DataFrame:
    """
    Fit an OLS regression with a constant on a moving (or growing) window of observations:
    how the coefficients change over time.

    The formula is as follows, for every date t from the `window`-th observation on, with the
    observations s in the window (t - window + 1..t, or 1..t when expanding):

    - hat(beta_t) = sum(x_s * x_s')^(-1) * sum(x_s * y_s)
    - SE(hat(beta_t)) = sqrt(Diag(hat(sigma_t)^2 * sum(x_s * x_s')^(-1)))
    - hat(sigma_t)^2 = sum((y_s - x_s' * hat(beta_t))^2) / (m - k)

    with $$x_s$$ the regressors and a constant, the sums over the observations s in the window,
    Diag the diagonal of a matrix, m the observations in the window and k the coefficients.

    Every estimate only uses the observations up to its date.

    For more information, see the following book:

    - Zivot, E. and Wang, J. (2006). "Modeling Financial Time Series with S-PLUS." Springer,
    2nd edition, chapter 9.

    Referenced against:
    - statsmodels, RollingOLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.rolling.RollingOLS.html

    Args:
        y (pd.Series): The dependent variable.
        x (pd.DataFrame): The regressors, without a constant.
        window (int, optional): The observations in every window, or the first window when
            expanding. Defaults to 252.
        expanding (bool, optional): Whether the window grows from the first observation instead
            of moving. Defaults to False.

    Returns:
        pd.DataFrame: Per date the coefficients ("Intercept" and one per regressor) and their
        standard errors (with " Standard Error" appended), NaN before the first full window.
    """
    data = pd.concat([y, x], axis=1).dropna()
    target = data.iloc[:, 0].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(data)), data.iloc[:, 1:].to_numpy(dtype=float)]
    )
    observations, parameters = design.shape
    names = ["Intercept", *[str(column) for column in x.columns]]

    if window <= parameters or observations < window:
        raise ValueError(
            f"The window ({window}) needs more observations than coefficients ({parameters}) "
            f"and at most the {observations} observations there are."
        )

    # Running sums of the cross products, so that every window costs a difference of two sums.
    cross = np.concatenate(
        [
            np.zeros((1, parameters, parameters)),
            np.cumsum(design[:, :, None] * design[:, None, :], axis=0),
        ]
    )
    moments = np.concatenate(
        [np.zeros((1, parameters)), np.cumsum(design * target[:, None], axis=0)]
    )
    squares = np.concatenate([[0.0], np.cumsum(target**2)])

    ends = np.arange(window, observations + 1)
    starts = np.zeros_like(ends) if expanding else ends - window
    sizes = ends - starts

    window_cross = cross[ends] - cross[starts]
    window_moments = moments[ends] - moments[starts]
    coefficients = np.linalg.solve(window_cross, window_moments[:, :, None])[:, :, 0]
    residual_squares = (squares[ends] - squares[starts]) - np.sum(
        coefficients * window_moments, axis=1
    )
    variance = np.maximum(residual_squares, 0.0) / (sizes - parameters)
    standard_errors = np.sqrt(
        variance[:, None] * np.diagonal(np.linalg.inv(window_cross), axis1=1, axis2=2)
    )

    result = pd.DataFrame(
        np.nan,
        index=data.index,
        columns=[*names, *[f"{name} Standard Error" for name in names]],
    )
    result.iloc[window - 1 :] = np.column_stack([coefficients, standard_errors])

    return result


# The tuning constants of the robust regressions, 95% efficient at normal errors.
ROBUST_TUNING = {"huber": 1.345, "bisquare": 4.685}
ROBUST_MAX_ITERATIONS = 100
ROBUST_TOLERANCE = 1e-8
# The median absolute deviation of a standard normal variable, which makes the MAD a
# consistent estimate of the standard deviation.
NORMAL_MAD = 0.6744897501960817


def get_robust_weights(
    scaled: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the weights ψ(u) / u, the influence ψ(u) and its derivative ψ'(u) of a robust
    regression at the scaled residuals u.

    - Huber: ψ(u) = u for |u| ≤ c and c·sign(u) otherwise, c = 1.345
    - Tukey bisquare: ψ(u) = u·(1 - (u / c)²)² for |u| ≤ c and 0 otherwise, c = 4.685

    Args:
        scaled (np.ndarray): The residuals divided by their scale.
        method (str): The influence function. Options are: "huber" (Huber), "bisquare" (Tukey
            bisquare).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The weights, ψ(u) and ψ'(u).
    """
    tuning = ROBUST_TUNING[method]
    inside = np.abs(scaled) <= tuning

    if method == "huber":
        influence = np.clip(scaled, -tuning, tuning)
        derivative = inside.astype(float)
        weights = np.where(inside, 1.0, tuning / np.maximum(np.abs(scaled), tuning))
    else:
        share = (scaled / tuning) ** 2
        weights = np.where(inside, (1 - share) ** 2, 0.0)
        influence = scaled * weights
        derivative = np.where(inside, (1 - share) * (1 - 5 * share), 0.0)

    return weights, influence, derivative


def get_robust_loss(scaled: np.ndarray, method: str) -> np.ndarray:
    """
    Calculate the loss ρ(u) of a robust regression at the scaled residuals u.

    - Huber: ρ(u) = u² / 2 for |u| ≤ c and c·|u| - c² / 2 otherwise
    - Tukey bisquare: ρ(u) = c² / 6·(1 - (1 - (u / c)²)³) for |u| ≤ c and c² / 6 otherwise

    Args:
        scaled (np.ndarray): The residuals divided by their scale.
        method (str): The loss. Options are: "huber" (Huber), "bisquare" (Tukey bisquare).

    Returns:
        np.ndarray: The loss per residual.
    """
    tuning = ROBUST_TUNING[method]
    inside = np.abs(scaled) <= tuning

    if method == "huber":
        return np.where(inside, scaled**2 / 2, tuning * np.abs(scaled) - tuning**2 / 2)

    return np.where(
        inside,
        tuning**2 / 6 * (1 - (1 - (scaled / tuning) ** 2) ** 3),
        tuning**2 / 6,
    )


def get_robust_regression(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
    method: str = "huber",
) -> dict:
    """
    Fit a robust (M-estimation) regression: the coefficients of a linear regression that
    large outliers, such as the returns of a crash, do not dominate.

    OLS squares every residual, so a few extreme observations can move the coefficients far.
    An M-estimator weights each observation down once its residual is large relative to the
    scale of the residuals: Huber's weights fall off gradually and never reach zero, Tukey's
    bisquare ignores the observations beyond about 4.7 standard deviations entirely.

    The formula is as follows, by iteratively reweighted least squares from the OLS fit:

    - s = Median(abs(e_t)) / 0.6745
    - w_t = psi(e_t / s) / (e_t / s)
    - hat(beta) = (X' * W * X)^(-1) * X' * W * y
    - cov(hat(beta)) = K^2 * s^2 * (sum(t=1..n, psi(u_t)^2) / (n - k)) / (sum(t=1..n, psi_d(u_t)) / n)^2 * (X' * X)^(-1)
    - u_t = e_t / s
    - K = 1 + (k / n) * var(psi_d(u)) / mean(psi_d(u))^2
    - z = hat(beta_j) / SE(hat(beta_j))

    with s the median absolute residual scaled to a standard deviation, updated every
    iteration, $$psi$$ of Huber ($$c = 1.345$$) or Tukey's bisquare ($$c = 4.685$$) and $$psi_d$$ its
    derivative. The weighted fit repeats until the sum of $$rho(e_t / s)$$ stops changing (by
    less than 1e-8). The covariance is Huber's (1981) first covariance, and z has p-values
    from the standard normal distribution.

    For more information, see the following papers:

    - Huber, P.J. (1964). "Robust Estimation of a Location Parameter." Annals of
    Mathematical Statistics, 35(1), 73-101.
    - Beaton, A.E. and Tukey, J.W. (1974). "The Fitting of Power Series, Meaning Polynomials,
    Illustrated on Band-Spectroscopic Data." Technometrics, 16(2), 147-185.
    - Huber, P.J. (1981). "Robust Statistics." Wiley, section 7.6.

    Referenced against:
    - statsmodels, RLM: https://www.statsmodels.org/stable/generated/statsmodels.robust.robust_linear_model.RLM.html

    Args:
        y (pd.Series | np.ndarray): The dependent variable.
        x (pd.DataFrame | pd.Series | np.ndarray): The regressors.
        add_constant (bool, optional): Whether to add an intercept. Defaults to True.
        method (str, optional): The influence function. Options are: "huber" (Huber),
            "bisquare" (Tukey bisquare). Defaults to "huber".

    Returns:
        dict: The coefficients, standard errors, z-statistics (as "t_statistics"), p-values,
        feature names, the scale, the final weights and the number of iterations.
    """
    check_option("method", method, tuple(ROBUST_TUNING))

    design, feature_names = _to_design_matrix(x, add_constant)
    target = _to_target_vector(y)
    _validate_design(design, target)
    observations, parameters = design.shape

    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    previous = np.inf
    for iteration in range(1, ROBUST_MAX_ITERATIONS + 1):
        residuals = target - design @ coefficients
        scale = np.median(np.abs(residuals)) / NORMAL_MAD
        if scale <= 0:
            raise ValueError(
                "The residuals have no spread (half or more of them are equal), so a robust "
                "regression has no scale."
            )
        weights = get_robust_weights(residuals / scale, method)[0]
        root = np.sqrt(weights)
        coefficients = np.linalg.lstsq(
            design * root[:, None], target * root, rcond=None
        )[0]

        residuals = target - design @ coefficients
        deviance = float(np.sum(get_robust_loss(residuals / scale, method)))
        if abs(deviance - previous) <= ROBUST_TOLERANCE:
            break
        previous = deviance

    residuals = target - design @ coefficients
    scale = np.median(np.abs(residuals)) / NORMAL_MAD
    weights, influence, derivative = get_robust_weights(residuals / scale, method)
    mean_derivative = derivative.mean()
    correction = 1 + parameters / observations * derivative.var() / mean_derivative**2
    covariance = (
        correction**2
        * scale**2
        * (np.sum(influence**2) / (observations - parameters))
        / mean_derivative**2
        * np.linalg.inv(design.T @ design)
    )
    standard_errors = np.sqrt(np.diag(covariance))
    statistics = coefficients / standard_errors

    return {
        "coefficients": coefficients,
        "standard_errors": standard_errors,
        "t_statistics": statistics,
        "p_values": 2 * stats.norm.sf(np.abs(statistics)),
        "feature_names": feature_names,
        "scale": float(scale),
        "weights": weights,
        "iterations": iteration,
    }


def get_wls(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    weights: pd.Series | np.ndarray,
    add_constant: bool = True,
    cov_type: str = "nonrobust",
    clusters: pd.Series | np.ndarray | None = None,
    lags: int | None = None,
) -> dict:
    """
    Fit a Weighted Least Squares (WLS) regression: OLS that gives noisier observations less
    weight.

    The fit uses `least_squares_model.fit_least_squares`.

    Also known as: weighted regression.

    When errors are heteroskedastic with a known (or estimable) variance structure
    `Var(e_i) = sigma^2 / w_i`, OLS remains unbiased but is no longer efficient (BLUE) --
    WLS restores efficiency by minimizing the weighted sum of squared residuals, giving
    less weight to noisier observations:

    - beta_hat = (X'WX)^-1 X'Wy,  W = diag(weights)

    Referenced against:
    - statsmodels, WLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.WLS.html

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        weights (pd.Series | np.ndarray): The (positive) weight of each observation,
        shape `(n,)`. Larger weights pull the fit more towards that observation --
        e.g. `1 / variance` if each observation's error variance is known or estimated.
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.
        cov_type (str, optional): Which covariance estimator to use -- see `get_ols`'s
        `cov_type` for the full list of options, the p-value distribution of each and
        the HAC estimator without a small-sample correction. Defaults to "nonrobust".
        clusters (pd.Series | np.ndarray | None, optional): The cluster label for each
        observation, required when `cov_type="cluster"`. Defaults to None.
        lags (int | None, optional): The maximum lag to include when estimating the
        HAC (Newey-West) covariance matrix, only used when `cov_type="HAC"`. Defaults
        to None, meaning the Newey & West (1994) rule of thumb (see `get_ols`).

    Returns:
        dict: The fitted coefficients, their standard errors/t-statistics/
        p-values, residuals, fitted values, R-squared and related fit statistics -- see
        `_to_regression_result` for the full key list. Call `regression_summary_table`
        for a coefficient table.

    Raises:
        TypeError: If `y`, `x` or `weights` is not one of the accepted types.
        ValueError: If any weight is not strictly positive, there are not more
        observations than parameters, or `cov_type` is invalid.
    """
    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)
    weight_values = (
        weights.to_numpy(dtype=float)
        if isinstance(weights, pd.Series)
        else np.asarray(weights, dtype=float)
    )
    cluster_values = (
        clusters.to_numpy() if isinstance(clusters, pd.Series) else clusters
    )

    if np.any(weight_values <= 0):
        raise InvalidArgumentError("All weights must be strictly positive.")

    _validate_design(x_values, y_values)
    hac_maxlags = _validate_cov_type(
        cov_type, cluster_values, lags, observations=len(y_values)
    )

    fit = fit_least_squares(
        y_values,
        x_values,
        weights=weight_values,
        cov_type=cov_type,
        clusters=cluster_values,
        lags=hac_maxlags,
    )

    return _to_regression_result(fit, feature_names, x_values, cov_type)


def get_feasible_weights(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
) -> np.ndarray:
    """
    Estimate the Weighted Least Squares weights of a regression from its own residuals: the
    inverse of every observation's estimated error variance.

    The weights follow the feasible GLS procedure for heteroskedasticity of Wooldridge (2016):

    - ûₜ = the OLS residuals of `y` on `x`
    - ĝₜ = the fitted values of the OLS regression of log(ûₜ²) on `x` and a constant
    - wₜ = 1 / exp(ĝₜ), the inverse of the estimated error variance

    The exponential keeps every estimated variance, and so every weight, positive.

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        add_constant (bool, optional): Whether the regression of `y` on `x` has an intercept.
            The variance regression always has one. Defaults to True.

    Returns:
        np.ndarray: The (positive) weight of each observation, shape `(n,)`.

    Notes:
        Reference: Wooldridge, J.M. (2016). "Introductory Econometrics: A Modern Approach",
        6th edition, Section 8.4, "A Feasible GLS Procedure to Correct for
        Heteroskedasticity."
    """
    y_values = _to_target_vector(y)
    x_values, _ = _to_design_matrix(x, add_constant)
    _validate_design(x_values, y_values)

    squared_residuals = fit_least_squares(y_values, x_values)["residuals"] ** 2
    # An exact zero residual has no logarithm; the smallest positive one stands in for it.
    squared_residuals = np.maximum(
        squared_residuals, squared_residuals[squared_residuals > 0].min()
    )
    variance_design, _ = _to_design_matrix(x, add_constant=True)
    fitted = fit_least_squares(np.log(squared_residuals), variance_design)[
        "fitted_values"
    ]

    return 1 / np.exp(fitted)


def get_ar1_covariance(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
) -> np.ndarray:
    """
    Estimate the error covariance structure of a regression with first-order autocorrelated
    (AR(1)) errors, eₜ = ρ·eₜ₋₁ + uₜ: how strongly the errors of every pair of observations
    are correlated.

    The structure follows from the regression's own residuals:

    - ρ̂ = Σ ûₜ·ûₜ₋₁ / Σ ûₜ₋₁², the slope of the OLS residuals on their own lag
    - Ωᵢⱼ = ρ̂^|i - j|, the correlation of the errors of observations i and j

    GLS with this Ω is the Prais-Winsten estimator, which unlike Cochrane-Orcutt keeps the
    first observation. The scale σᵤ² / (1 - ρ̂²) of the covariance is left to GLS.

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        add_constant (bool, optional): Whether to prepend an intercept column of ones
            to `x`. Defaults to True.

    Returns:
        np.ndarray: The error correlation matrix Ω, shape `(n, n)`.

    Raises:
        ValueError: If the estimated ρ is not between -1 and 1, so the errors are not a
            stationary AR(1) process and Ω is not positive definite.

    Notes:
        References: Cochrane, D. and Orcutt, G.H. (1949). "Application of Least Squares
        Regression to Relationships Containing Auto-Correlated Error Terms." Journal of the
        American Statistical Association, 44(245), 32-61. Prais, S.J. and Winsten, C.B.
        (1954). "Trend Estimators and Serial Correlation." Cowles Commission Discussion
        Paper No. 383.
    """
    y_values = _to_target_vector(y)
    x_values, _ = _to_design_matrix(x, add_constant)
    _validate_design(x_values, y_values)

    residuals = fit_least_squares(y_values, x_values)["residuals"]
    rho = float(residuals[1:] @ residuals[:-1] / (residuals[:-1] @ residuals[:-1]))

    if not -1 < rho < 1:
        raise ValueError(
            f"The residuals' first-order autocorrelation is {rho:.4f}, outside (-1, 1), "
            "so the errors are not a stationary AR(1) process."
        )

    positions = np.arange(len(residuals))
    return rho ** np.abs(positions[:, None] - positions[None, :])


def get_gls(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    omega: np.ndarray,
    add_constant: bool = True,
) -> dict:
    """
    Fit a Generalized Least Squares (GLS) regression: least squares that accounts for errors
    that are heteroskedastic or correlated with each other, given their covariance structure.

    The fit uses `least_squares_model.fit_least_squares`.

    Also known as: GLS.

    GLS generalizes WLS to an arbitrary (not necessarily diagonal) error covariance
    matrix `Var(e) = sigma^2 * Omega`, which also corrects for autocorrelated errors
    (a non-diagonal `Omega`), not just heteroskedastic ones:

    - beta_hat = (X' Omega^-1 X)^-1 X' Omega^-1 y

    Note that `Omega` must be supplied (e.g. an AR(1) error structure from
    `get_ar1_covariance` or a known covariance model) -- this implements the GLS
    estimation step itself, not the (separate, model-specific) problem of estimating
    `Omega` in the first place (Feasible GLS).

    Referenced against:
    - statsmodels, GLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.GLS.html

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        omega (np.ndarray): The (symmetric, positive-definite) error covariance
        structure, up to the scalar `sigma^2`, shape `(n, n)`.
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.

    Returns:
        dict: The fitted coefficients, their standard errors/t-statistics/
        p-values, residuals, fitted values, R-squared and related fit statistics -- see
        `_to_regression_result` for the full key list. Call `regression_summary_table`
        for a coefficient table.

    Raises:
        TypeError: If `y` or `x` is not one of the accepted types.
        ValueError: If `omega` is not a square `(n, n)` matrix, is not positive
        definite, or there are not more observations than parameters.

    Notes:
        Reference: Aitken, A.C. (1935). "On Least Squares and Linear Combinations of
        Observations." Proceedings of the Royal Society of Edinburgh, 55, 42-48.
    """
    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)

    n = len(y_values)
    if omega.shape != (n, n):
        raise InvalidArgumentError(
            f"omega must be a square ({n}, {n}) matrix matching the number of "
            f"observations, received shape {omega.shape}."
        )

    try:
        np.linalg.cholesky(omega)
    except np.linalg.LinAlgError as error:
        raise InvalidArgumentError("omega must be positive definite.") from error

    _validate_design(x_values, y_values)

    fit = fit_least_squares(y_values, x_values, omega=omega)

    return _to_regression_result(fit, feature_names, x_values, "nonrobust")


def binary_regression_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the coefficient table of a binary choice fit: the Coefficient, Standard Error,
    z-Statistic and P-Value of every regressor.

    The table takes a `get_logistic_regression` or `get_probit_regression` result dict and
    is indexed by its feature names.

    Args:
        result (dict): A fitted binary regression result dict, as returned by
        `get_logistic_regression` or `get_probit_regression`.

    Returns:
        pd.DataFrame: The coefficient table.
    """
    return pd.DataFrame(
        {
            "Coefficient": result["coefficients"],
            "Standard Error": result["standard_errors"],
            "z-Statistic": result["z_statistics"],
            "P-Value": result["p_values"],
        },
        index=result["feature_names"],
    )


def _fit_binary_glm(
    y: np.ndarray,
    x: np.ndarray,
    feature_names: list[str],
    link: str,
    max_iterations: int,
    tolerance: float,
) -> dict:
    """
    Fits a binary-outcome regression via `statsmodels.api.Logit`/`Probit`, used by
    both `get_logistic_regression` (`link="logit"`) and `get_probit_regression`
    (`link="probit"`). Returns the fitted output as a dict:

    Keys:
        coefficients (np.ndarray): The estimated coefficients, shape `(k,)`.
        standard_errors (np.ndarray): The standard errors, from the inverse Fisher
        information matrix at convergence, shape `(k,)`.
        z_statistics (np.ndarray): The coefficients divided by their standard errors
        (a Wald z-statistic, not a t-statistic -- these are asymptotic maximum
        likelihood estimates, not exact finite-sample OLS ones).
        p_values (np.ndarray): Two-sided p-values from the standard normal distribution.
        fitted_probabilities (np.ndarray): The fitted P(y=1 | x) for each observation,
        shape `(n,)`.
        log_likelihood (float): The maximized log-likelihood.
        null_log_likelihood (float): The log-likelihood of an intercept-only model,
        used as the baseline for `pseudo_r_squared`.
        pseudo_r_squared (float): McFadden's pseudo-R-squared,
        `1 - log_likelihood / null_log_likelihood`.
        n_observations (int): The number of observations used, `n`.
        n_parameters (int): The number of estimated parameters, `k`.
        n_iterations (int): The number of solver iterations used.
        converged (bool): Whether the solver converged within `max_iterations`.
        feature_names (list[str]): The name of each coefficient, in order.
    """
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y must contain only 0/1 values for a binary regression.")

    n, k = x.shape
    if n <= k:
        raise ValueError(
            f"Not enough observations ({n}) to estimate {k} parameters -- need "
            f"strictly more observations than parameters."
        )

    sm = import_optional(
        "statsmodels.api",
        f"The {'Logistic' if link == 'logit' else 'Probit'} regression",
    )
    model_cls = sm.Logit if link == "logit" else sm.Probit
    perfect_separation_warning = import_optional(
        "statsmodels.tools.sm_exceptions", "The binary regression"
    ).PerfectSeparationWarning
    # Under perfect separation the coefficients run off to infinity: statsmodels warns on every
    # iteration and its logistic function overflows in the fit and the statistics derived from
    # it, so the warnings are collected and reported once.
    with (
        warnings.catch_warnings(record=True) as raised,
        np.errstate(over="ignore", divide="ignore", invalid="ignore"),
    ):
        warnings.simplefilter("always", perfect_separation_warning)
        sm_result = model_cls(y, x).fit(
            disp=0, maxiter=max_iterations, tol=tolerance, warn_convergence=False
        )
        result = {
            "coefficients": np.asarray(sm_result.params),
            "standard_errors": np.asarray(sm_result.bse),
            "z_statistics": np.asarray(sm_result.tvalues),
            "p_values": np.asarray(sm_result.pvalues),
            "fitted_probabilities": np.asarray(sm_result.predict()),
            "log_likelihood": float(sm_result.llf),
            "null_log_likelihood": float(sm_result.llnull),
            "pseudo_r_squared": float(sm_result.prsquared),
            "n_observations": int(sm_result.nobs),
            "n_parameters": k,
            "n_iterations": int(sm_result.mle_retvals.get("iterations", 0)),
            "converged": bool(sm_result.mle_retvals.get("converged", False)),
            "feature_names": feature_names,
        }

    separated = False
    for entry in raised:
        if entry.category is perfect_separation_warning:
            separated = True
        else:
            # Re-emitted: recording captures every category, not just this one.
            warnings.warn_explicit(
                entry.message, entry.category, entry.filename, entry.lineno
            )
    if separated:
        logger.warning(
            "The %s regression separates the outcomes perfectly (or nearly so), so its "
            "coefficients are not identified and their size and p-values are not meaningful.",
            "Logistic" if link == "logit" else "Probit",
        )

    return result


def get_logistic_regression(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
    max_iterations: int = 50,
    tolerance: float = 1e-8,
) -> dict:
    """
    Fit a Logistic Regression (Logit model): how the probability of a binary outcome, such as
    a positive return, depends on a set of regressors.

    The model is fitted with statsmodels' Logit.

    Also known as: logit model, logit regression.

    Models the probability of a binary outcome via the logistic (sigmoid) link
    function:

    - P(y = 1 | x) = 1 / (1 + e^(-x'beta))

    Fit by Maximum Likelihood. Coefficients are log-odds ratios: a one-unit increase
    in a regressor changes the log-odds of `y = 1` by that regressor's coefficient,
    holding the others fixed.

    Args:
        y (pd.Series | np.ndarray): The binary (0/1) dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.
        max_iterations (int, optional): The maximum number of solver iterations.
        Defaults to 50.
        tolerance (float, optional): The convergence tolerance. Defaults to 1e-8.

    Returns:
        dict: The fitted coefficients, their standard errors/z-statistics/p-values,
        fitted probabilities, log-likelihood and McFadden's pseudo-R-squared -- see
        `_fit_binary_glm` for the full key list. Call `binary_regression_summary_table`
        for a coefficient table.

    Raises:
        TypeError: If `y` or `x` is not one of the accepted types.
        ValueError: If `y` contains values other than 0/1, or there are not more
        observations than parameters.

    Notes:
        Reference: Berkson, J. (1944). "Application of the Logistic Function to
        Bio-Assay." Journal of the American Statistical Association, 39(227), 357-365.
    """
    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)

    return _fit_binary_glm(
        y_values, x_values, feature_names, "logit", max_iterations, tolerance
    )


def get_probit_regression(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    add_constant: bool = True,
    max_iterations: int = 50,
    tolerance: float = 1e-8,
) -> dict:
    """
    Fit a Probit Regression: how the probability of a binary outcome, such as a positive
    return, depends on a set of regressors, through the normal distribution.

    The model is fitted with statsmodels' Probit.

    Also known as: probit model.

    Models the probability of a binary outcome via the standard normal CDF link
    function, rather than Logit's logistic CDF:

    - P(y = 1 | x) = Phi(x'beta)

    Where `Phi` is the standard normal cumulative distribution function. In practice
    Probit and Logit give very similar fitted probabilities for most data (their link
    functions are both roughly S-shaped and symmetric); Probit coefficients are not
    directly comparable to Logit's log-odds interpretation, but the model is
    preferred in some econometric traditions and is required for one specific
    two-step causal inference building block: it underlies the Heckman selection
    correction and closely related two-stage estimators.

    Args:
        y (pd.Series | np.ndarray): The binary (0/1) dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.
        max_iterations (int, optional): The maximum number of solver iterations.
        Defaults to 50.
        tolerance (float, optional): The convergence tolerance. Defaults to 1e-8.

    Returns:
        dict: The fitted coefficients, their standard errors/z-statistics/p-values,
        fitted probabilities, log-likelihood and McFadden's pseudo-R-squared -- see
        `_fit_binary_glm` for the full key list. Call `binary_regression_summary_table`
        for a coefficient table.

    Raises:
        TypeError: If `y` or `x` is not one of the accepted types.
        ValueError: If `y` contains values other than 0/1, or there are not more
        observations than parameters.

    Notes:
        Reference: Bliss, C.I. (1934). "The Method of Probits." Science, 79(2037),
        38-39.
    """
    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)

    return _fit_binary_glm(
        y_values, x_values, feature_names, "probit", max_iterations, tolerance
    )


def quantile_regression_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the coefficient table of a quantile regression: the Coefficient and Standard Error
    of every regressor.

    The table takes a `get_quantile_regression` result dict and is indexed by its feature
    names. The standard errors are `statsmodels`' analytic (kernel density-based) ones unless
    the fit requested bootstrap replicates, in which case they are the bootstrap
    ones -- either way they are always present.

    Args:
        result (dict): A fitted quantile regression result dict, as returned by
        `get_quantile_regression`.

    Returns:
        pd.DataFrame: The coefficient table.
    """
    data = {"Coefficient": result["coefficients"]}
    if result["standard_errors"] is not None:
        data["Standard Error"] = result["standard_errors"]
    return pd.DataFrame(data, index=result["feature_names"])


def get_quantile_regression(
    y: pd.Series | np.ndarray,
    x: pd.DataFrame | pd.Series | np.ndarray,
    tau: float = 0.5,
    add_constant: bool = True,
    n_bootstrap: int = 0,
    seed: int | None = None,
) -> dict:
    """
    Fit a linear Quantile Regression: how a quantile of a series, such as its median or its
    lower tail, depends on one or more regressors.

    The model is fitted with statsmodels' QuantReg.

    Also known as: QR.

    Unlike OLS (which minimizes squared residuals and estimates the conditional
    mean), Quantile Regression minimizes an asymmetric ("pinball") loss that is
    minimized at the conditional `tau`-quantile of `y` given `x`:

    - minimize: SUM(tau * max(r_t, 0) + (1 - tau) * max(-r_t, 0)),  r_t = y_t - x_t'beta

    Solved exactly as a Linear Program (Koenker & Bassett, 1978). Fitting at multiple
    values of `tau` (e.g. 0.1, 0.5, 0.9) characterizes how the *entire conditional
    distribution* of `y`, not just its mean, depends on `x` -- e.g. whether a
    regressor's effect is larger in the tails than at the median.

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x (pd.DataFrame | pd.Series | np.ndarray): The independent variable(s)/regressor(s).
        tau (float, optional): The quantile to fit, in (0, 1). Defaults to 0.5 (the
        median, i.e. Least Absolute Deviations regression).
        add_constant (bool, optional): Whether to prepend an intercept column of ones
        to `x`. Defaults to True.
        n_bootstrap (int, optional): The number of paired (row-)bootstrap resamples
        used to estimate coefficient standard errors, overriding `statsmodels`'
        default analytic (kernel density-based) standard errors. Defaults to 0 (use
        the analytic standard errors).
        seed (int | None, optional): The seed for the bootstrap random number
        generator, only used when `n_bootstrap > 0`. Defaults to None.

    Returns:
        dict: The fitted coefficients and standard errors, residuals, fitted values
        and Koenker-Machado pseudo-R-squared -- keys `coefficients`,
        `standard_errors` (the bootstrap standard deviation across replicates when
        `n_bootstrap > 0`, otherwise `statsmodels`' analytic kernel density-based
        ones -- always populated either way), `residuals`, `fitted_values`,
        `pseudo_r_squared`, `tau`, `n_observations`, `n_parameters`,
        `feature_names`. Call `quantile_regression_summary_table` for a coefficient
        table.

    Raises:
        TypeError: If `y` or `x` is not one of the accepted types.
        ValueError: If `tau` is not in (0, 1), or there are not more observations
        than parameters.

    Notes:
        Reference: Koenker, R., & Bassett, G. (1978). "Regression Quantiles."
        Econometrica, 46(1), 33-50.
    """
    if not 0 < tau < 1:
        raise InvalidArgumentError(f"tau must be in (0, 1), received {tau}.")

    y_values = _to_target_vector(y)
    x_values, feature_names = _to_design_matrix(x, add_constant)
    n, k = x_values.shape

    _validate_design(x_values, y_values)

    sm = import_optional("statsmodels.api", "The Quantile regression")
    iteration_limit_warning = import_optional(
        "statsmodels.tools.sm_exceptions", "The Quantile regression"
    ).IterationLimitWarning
    sm_result = sm.QuantReg(y_values, x_values).fit(q=tau)

    standard_errors = np.asarray(sm_result.bse)
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        bootstrap_coefficients = np.empty((n_bootstrap, k))

        for i in range(n_bootstrap):
            sample_indices = rng.integers(0, n, size=n)

            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always", iteration_limit_warning)
                replicate = sm.QuantReg(
                    y_values[sample_indices], x_values[sample_indices]
                ).fit(q=tau, max_iter=BOOTSTRAP_MAX_ITERATIONS)

            hit_iteration_limit = False

            for entry in raised:
                if entry.category is iteration_limit_warning:
                    hit_iteration_limit = True
                else:
                    # Re-emitted: recording captures every category, not just this one.
                    warnings.warn_explicit(
                        entry.message,
                        entry.category,
                        entry.filename,
                        entry.lineno,
                    )

            # Stopped short of the requested quantile, so it describes no quantile.
            if hit_iteration_limit:
                bootstrap_coefficients[i] = np.nan
                continue

            bootstrap_coefficients[i] = np.asarray(replicate.params)

        n_converged = int(np.sum(np.isfinite(bootstrap_coefficients[:, 0])))

        if n_converged < MINIMUM_CONVERGED_REPLICATES:
            raise ValueError(
                f"Only {n_converged} of {n_bootstrap} bootstrap replicates converged, "
                "which is too few to estimate a standard error from. Raise "
                "n_bootstrap, or drop it to fall back on the analytic standard errors."
            )

        standard_errors = np.nanstd(bootstrap_coefficients, axis=0, ddof=1)

    return {
        "coefficients": np.asarray(sm_result.params),
        "standard_errors": standard_errors,
        "residuals": np.asarray(sm_result.resid),
        "fitted_values": np.asarray(sm_result.fittedvalues),
        "pseudo_r_squared": float(sm_result.prsquared),
        "tau": tau,
        "n_observations": n,
        "n_parameters": k,
        "feature_names": feature_names,
    }
