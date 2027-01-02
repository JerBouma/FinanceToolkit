"""Time Series Model"""

__docformat__ = "google"

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.econometrics.helpers import import_optional
from financetoolkit.econometrics.least_squares_model import fit_least_squares
from financetoolkit.econometrics.regression import regression_model
from financetoolkit.econometrics.stationarity import cointegration_model
from financetoolkit.econometrics.stationarity.unitroot_model import get_kpss_test
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

# A margin beyond the estimated parameters, guarding against a degenerate fit.
MINIMUM_ARIMA_OBSERVATIONS_BUFFER = 5
MINIMUM_VAR_OBSERVATIONS_BUFFER = 5
MINIMUM_VAR_SERIES = 2

# The only levels get_johansen_cointegration tabulates, so the only usable ones.
JOHANSEN_TRACE_CRITICAL_VALUE_COLUMNS: dict[float, str] = {
    0.10: "Trace Critical Value 10%",
    0.05: "Trace Critical Value 5%",
    0.01: "Trace Critical Value 1%",
}


def arima_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the coefficient table of an ARIMA fit: the Coefficient and Standard Error of the
    mean, AR and MA coefficients.

    The table takes a `get_arima_forecast` result dict. The first row is labelled
    "Mean" for `d = 0` (the mean of the series) and "Drift" for `d >= 1` (the mean of the
    `d`-times differenced series).

    Args:
        result (dict): A fitted ARIMA result dict, as returned by `get_arima_forecast`.

    Returns:
        pd.DataFrame: The coefficient table.
    """
    p, d, q = result["order"]
    names = (
        ["Mean" if d == 0 else "Drift"]
        + [f"AR{i}" for i in range(1, p + 1)]
        + [f"MA{j}" for j in range(1, q + 1)]
    )
    coefficients = [
        result["mean"],
        *result["ar_coefficients"],
        *result["ma_coefficients"],
    ]
    standard_errors = [
        result["mean_std_error"],
        *result["ar_std_errors"],
        *result["ma_std_errors"],
    ]
    return pd.DataFrame(
        {"Coefficient": coefficients, "Standard Error": standard_errors}, index=names
    )


# The Hyndman-Khandakar search: the largest p + q, the largest number of differences and the
# starting models (p, q) of the stepwise search.
ARIMA_MAX_ORDER = 5
ARIMA_MAX_DIFFERENCES = 2
ARIMA_STARTING_ORDERS = ((2, 2), (1, 0), (0, 1), (1, 1))
ARIMA_NEIGHBOURS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
)


def get_arima_trend(d: int, add_constant: bool) -> str | list[int]:
    """
    Return the statsmodels trend of an ARIMA(p, d, q) with or without a constant: the mean for
    $$d = 0$$ and the drift of the d-times differenced series otherwise.

    Args:
        d (int): The number of differences.
        add_constant (bool): Whether the model has a constant.

    Returns:
        str | list[int]: The trend argument of statsmodels' ARIMA.
    """
    if not add_constant:
        return "n"

    return "c" if d == 0 else [0] * d + [1]


def get_arima_aicc(
    series: pd.Series, p: int, d: int, q: int, add_constant: bool
) -> float:
    """
    Calculate the corrected Akaike information criterion of an ARIMA(p, d, q) fit:
    AICc = -2·ln L + 2m + 2m(m + 1) / (n - m - 1), with m the estimated parameters (with the
    variance) and n the observations.

    Args:
        series (pd.Series): The series, without missing values.
        p (int): The AR order.
        d (int): The number of differences.
        q (int): The MA order.
        add_constant (bool): Whether the model has a constant.

    Returns:
        float: The AICc, infinite when the fit fails.
    """
    arima = import_optional("statsmodels.tsa.arima.model", "The ARIMA order selection")

    try:
        with warnings.catch_warnings():
            # A candidate that does not converge is simply a worse candidate.
            warnings.simplefilter("ignore")
            # The innovations algorithm gives the same likelihood as the state space fit of
            # get_arima_forecast at a fraction of the time.
            result = arima.ARIMA(
                series.to_frame(),
                order=(p, d, q),
                trend=get_arima_trend(d, add_constant),
            ).fit(method="innovations_mle")
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
        return np.inf

    return float(result.aicc) if np.isfinite(result.aicc) else np.inf


def get_arima_order(
    series: pd.Series, add_constant: bool = True
) -> tuple[int, int, int]:
    """
    Select the order of an ARIMA(p, d, q) with the stepwise search of Hyndman and
    Khandakar (2008): the number of differences by repeated KPSS tests and the AR and MA
    orders by the lowest AICc.

    The procedure is as follows:

    - d: difference the series until the KPSS test no longer rejects stationarity at 5%, at
      most twice
    - Fit ARIMA(2, d, 2), ARIMA(1, d, 0), ARIMA(0, d, 1) and ARIMA(1, d, 1) and keep the lowest AICc
    - Move p and/or q of the best model by ±1 (eight neighbours) and keep the best neighbour while
      it lowers the AICc, with $$p + q$$ between 1 and 5
    - The constant (mean or drift) is in every model when `add_constant` is True and d ≤ 1, as in
      Hyndman and Khandakar

    For more information, see the following paper:

    - Hyndman, R.J. and Khandakar, Y. (2008). "Automatic Time Series Forecasting: The
    forecast Package for R." Journal of Statistical Software, 27(3), 1-22.

    Args:
        series (pd.Series): The series.
        add_constant (bool, optional): Whether the models have a constant when d ≤ 1.
            Defaults to True.

    Returns:
        tuple[int, int, int]: The order (p, d, q).
    """
    values = series.dropna()
    if values.empty or values.min() == values.max():
        raise ValueError(
            "The series has no values that change, so it has no ARIMA order."
        )
    differenced = values
    d = 0
    while (
        d < ARIMA_MAX_DIFFERENCES
        and get_kpss_test(differenced)["Reject Stationarity (5%)"]
    ):
        differenced = differenced.diff().dropna()
        d += 1

    constant = add_constant and d <= 1
    scores: dict[tuple[int, int], float] = {}
    for p, q in ARIMA_STARTING_ORDERS:
        scores[p, q] = get_arima_aicc(values, p, d, q, constant)
    best = min(scores, key=scores.get)

    improved = True
    while improved:
        improved = False
        for step_p, step_q in ARIMA_NEIGHBOURS:
            candidate = (best[0] + step_p, best[1] + step_q)
            if (
                min(candidate) < 0
                or not 1 <= sum(candidate) <= ARIMA_MAX_ORDER
                or candidate in scores
            ):
                continue
            scores[candidate] = get_arima_aicc(
                values, candidate[0], d, candidate[1], constant
            )
        challenger = min(scores, key=scores.get)
        if scores[challenger] < scores[best]:
            best = challenger
            improved = True

    return best[0], d, best[1]


def get_arima_forecast(
    series: pd.Series,
    p: int,
    d: int,
    q: int,
    forecast_steps: int = 1,
    add_constant: bool = True,
    max_iterations: int = 1000,
) -> dict:
    """
    Fit an ARIMA(p, d, q) model and forecast it: the future path of a series from its own
    past values and past forecast errors.

    The model is fitted with statsmodels' ARIMA.

    Also known as: Box-Jenkins model, autoregressive integrated moving average.

    An ARIMA(p, d, q) model combines three ideas: `d` rounds of differencing to remove
    a (stochastic) trend and make the series stationary, an autoregressive (AR)
    component that regresses the (differenced) series on its own past `p` values, and
    a moving-average (MA) component that regresses it on the past `q` forecast errors:

    With $$z_t$$ the `series` differenced d times, $$mu$$ its mean and $$e_t$$ the forecast error, the
    model is

    $$z_t - mu = sum(i=1..p, phi_i * (z(t-i) - mu)) + sum(j=1..q, theta_j * e(t-j)) + e_t$$

    The model is estimated in this mean-deviation form, so the reported coefficient is the
    mean $$mu$$ itself (the "Mean" for $$d = 0$$, the "Drift" per period for $$d >= 1$$), not
    the intercept c of the recursion written as
    $$z_t = c + sum(i=1..p, phi_i * z(t-i)) + sum(j=1..q, theta_j * e(t-j)) + e_t$$.
    The two relate as $$c = mu * (1 - sum(i=1..p, phi_i))$$.

    Estimated by exact Maximum Likelihood via the Kalman filter (a state-space
    representation of the ARMA recursion), which correctly handles the MA component's
    unobserved initial innovations rather than approximating them.

    For more information about the method, see the following book:

    - Box, G.E.P., & Jenkins, G.M. (1970). "Time Series Analysis: Forecasting and
    Control." Holden-Day.

    Args:
        series (pd.Series): The series to fit, in levels (before differencing).
        p (int): The autoregressive order.
        d (int): The number of times to difference the series.
        q (int): The moving-average order.
        forecast_steps (int, optional): The number of periods ahead to forecast.
        Defaults to 1.
        add_constant (bool, optional): Whether to estimate the mean `mu` of the
        differenced series (the mean of the series for `d = 0`, its drift for
        `d >= 1`). When False, `mu` is fixed at 0 rather than estimated -- appropriate
        when the differenced series is not expected to have a nonzero mean/drift
        (leaving the constant on a truly zero-drift differenced series lets
        small-sample noise in the estimated drift compound into a spuriously trending
        multi-step forecast, since each step's drift accumulates). Defaults to True.
        max_iterations (int, optional): The maximum number of Maximum Likelihood
        optimizer iterations. Defaults to 1000.

    Returns:
        dict: The fitted mean/AR/MA coefficients and their standard errors,
        in-sample residuals and fitted values, and the `forecast_steps`-ahead
        forecast -- keys `order`, `mean`, `mean_std_error`,
        `ar_coefficients`, `ar_std_errors`, `ma_coefficients`, `ma_std_errors`,
        `residuals`, `fitted_values`, `forecast`, `sum_of_squared_residuals`,
        `n_observations`, `converged`. Call `arima_summary_table` for a coefficient
        table.

    Raises:
        TypeError: If `series` is not a `pd.Series`.
        ValueError: If `p`, `d` or `q` is negative, `p` and `q` are both 0,
        `forecast_steps` is not a positive integer, or there are not enough
        observations to fit the requested `(p, d, q)` order.

    Notes:
    - **ARMA parameter recovery is a genuine finite-sample identifiability issue, not
    an estimator quirk:** for `p + q >= 4` (e.g. ARMA(2, 2)), fitted coefficients can
    land noticeably far from the TRUE generating parameters even on several hundred
    observations, since near-canceling AR/MA roots make the likelihood surface close
    to flat in some directions. Keep orders small (e.g. ARIMA(1,1,1), ARIMA(2,0,1))
    for reliable parameter recovery.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    e = rng.standard_normal(300)
    y = np.zeros(300)
    for t in range(1, 300):
        y[t] = 0.6 * y[t - 1] + e[t]

    result = time_series_model.get_arima_forecast(pd.Series(y), p=1, d=0, q=0, forecast_steps=5)
    print(time_series_model.arima_summary_table(result).round(4))
    print(result["forecast"].round(4))
    ```
    """
    if not isinstance(series, pd.Series):
        raise TypeError(
            f"series must be a pd.Series, received {type(series).__name__}."
        )
    if p < 0 or d < 0 or q < 0:
        raise InvalidArgumentError("p, d and q must all be non-negative integers.")
    if p == 0 and q == 0:
        raise InvalidArgumentError(
            "p and q cannot both be 0 -- an ARIMA(0, d, 0) has no dynamics to "
            "estimate; difference the series d times directly instead."
        )
    if forecast_steps < 1:
        raise InvalidArgumentError("forecast_steps must be a positive integer.")

    clean_series = series.dropna()
    minimum_observations = d + p + q + MINIMUM_ARIMA_OBSERVATIONS_BUFFER
    if len(clean_series) <= minimum_observations:
        raise ValueError(
            f"Not enough observations ({len(clean_series)}) to fit an ARIMA({p}, "
            f"{d}, {q}) model -- need more than {minimum_observations}."
        )

    # A trend polynomial of order d is statsmodels' drift on the differenced series.
    trend = get_arima_trend(d, add_constant)

    arima = import_optional("statsmodels.tsa.arima.model", "The ARIMA forecast")

    try:
        # Passed 2D: statsmodels reshapes a 1D endog in place, deprecated in NumPy 2.5.
        sm_result = arima.ARIMA(
            clean_series.to_frame(), order=(p, d, q), trend=trend
        ).fit(method_kwargs={"maxiter": max_iterations})
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError(
            f"Could not fit an ARIMA({p}, {d}, {q}) model on {len(clean_series)} "
            "observations."
        ) from error

    is_trend_param = ~sm_result.params.index.str.startswith(("ar.", "ma.")) & (
        sm_result.params.index != "sigma2"
    )
    if is_trend_param.any():
        # statsmodels estimates the trend as b * t^d in levels; differencing it d times
        # leaves the constant d! * b, which is the mean (drift) of the differenced series.
        drift_scale = float(math.factorial(d))
        mean = drift_scale * float(sm_result.params[is_trend_param].iloc[0])
        mean_std_error = drift_scale * float(sm_result.bse[is_trend_param].iloc[0])
    else:
        mean, mean_std_error = 0.0, np.nan
    ar_coefficients = np.asarray(sm_result.arparams)
    ar_std_errors = sm_result.bse.filter(regex=r"^ar\.").to_numpy()
    ma_coefficients = np.asarray(sm_result.maparams)
    ma_std_errors = sm_result.bse.filter(regex=r"^ma\.").to_numpy()

    forecast_index = pd.RangeIndex(1, forecast_steps + 1, name="Step")
    forecast_series = pd.Series(
        sm_result.get_forecast(steps=forecast_steps).predicted_mean.to_numpy(),
        index=forecast_index,
        name="Forecast",
    )

    return {
        "order": (p, d, q),
        "mean": mean,
        "mean_std_error": mean_std_error,
        "ar_coefficients": ar_coefficients,
        "ar_std_errors": ar_std_errors,
        "ma_coefficients": ma_coefficients,
        "ma_std_errors": ma_std_errors,
        "residuals": sm_result.resid.rename("Residuals"),
        "fitted_values": sm_result.fittedvalues.rename("Fitted Values"),
        "forecast": forecast_series,
        "sum_of_squared_residuals": float(sm_result.sse),
        "n_observations": int(sm_result.nobs),
        "converged": bool(sm_result.mle_retvals.get("converged", True)),
    }


def _build_lagged_design(
    data: pd.DataFrame, lags: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds the standard multivariate-lag design matrix used by `get_var_forecast`
    (lags of the levels): for each lag `l = 1, ..., lags`, appends every column of
    `data` shifted by `l` periods, then drops the leading `lags` rows (which contain
    NaNs from the shift). Column order is lag-major: all of lag 1's columns (in
    `data`'s own column order), then all of lag 2's, etc. -- callers rely on this
    exact order to slice per-lag coefficient blocks back out of a fitted
    regression result dict.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: `(design, target)`, sharing an index --
        `target` is simply `data.iloc[lags:]`.
    """
    if lags < 1:
        raise InvalidArgumentError("lags must be a positive integer.")

    blocks = []
    for lag in range(1, lags + 1):
        shifted = data.shift(lag)
        shifted.columns = [f"{column}_lag{lag}" for column in data.columns]
        blocks.append(shifted)

    design = pd.concat(blocks, axis=1).iloc[lags:]
    target = data.iloc[lags:]
    return design, target


def _extract_lag_matrices(
    equations: dict[str, dict],
    variable_names: list[str],
    n_lags: int,
    coefficient_offset: int,
) -> dict[int, pd.DataFrame]:
    """
    Slices the shared lag-block coefficients (see `_build_lagged_design`'s column
    order) out of each variable's fitted regression result dict, used by
    `get_var_forecast` (`coefficient_offset=1`, right after the intercept) to build
    the `{lag: (k, k) DataFrame}` matrices `Phi_l`, indexed and columned by variable
    name (row = equation i.e. dependent variable, column = predictor variable).
    """
    k = len(variable_names)
    matrices: dict[int, pd.DataFrame] = {}
    for lag in range(1, n_lags + 1):
        start = coefficient_offset + (lag - 1) * k
        end = start + k
        matrix = pd.DataFrame(
            {
                target_column: pd.Series(
                    equation["coefficients"][start:end], index=variable_names
                )
                for target_column, equation in equations.items()
            }
        ).T
        matrix.index.name = "Equation"
        matrices[lag] = matrix
    return matrices


def var_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the coefficient table of a Vector Autoregression: the coefficients of every
    equation side by side.

    The table takes a `get_var_forecast` result dict, each equation's coefficient table (see
    `regression_model.regression_summary_table`) concatenated side by side under a top-level
    column per variable.

    Args:
        result (dict): A fitted VAR result dict, as returned by `get_var_forecast`.

    Returns:
        pd.DataFrame: The combined coefficient table.
    """
    return pd.concat(
        {
            name: regression_model.regression_summary_table(equation)
            for name, equation in result["equations"].items()
        },
        axis=1,
    )


def get_var_forecast(data: pd.DataFrame, lags: int, forecast_steps: int = 1) -> dict:
    """
    Fit a Vector Autoregression (VAR) and forecast it: how several series move together, each
    driven by the past values of all of them.

    Also known as: VAR model, vector autoregressive model.

    A VAR generalizes a univariate AR model to `k` series at once: every series is
    regressed on `lags` lagged values of ALL `k` series (including itself), letting
    each variable's future depend on its own past AND the others' past -- the natural
    tool for jointly modeling a small system of related series (e.g. several assets'
    returns) without imposing which one "drives" the others:

    - Y_t = c + SUM_{l=1}^{lags}(Phi_l * Y_(t-l)) + e_t

    Where `Y_t` is the `k`-vector of all series at time `t`. Because every equation
    has an identical set of regressors (the same lagged values of all `k` series), the
    Maximum Likelihood estimator of a VAR reduces to `k` separate Ordinary Least
    Squares regressions, one per equation -- no iterative fitting is needed: each
    equation here is fit with `regression_model.get_ols` directly.

    Forecasts are produced by iterating the fitted recursion forward `forecast_steps`
    times, feeding each step's forecast back in as the next step's most recent lag.

    For more information about the method, see the following paper:

    - Sims, C.A. (1980). "Macroeconomics and Reality." Econometrica, 48(1), 1-48.

    Referenced against:
    - statsmodels, VAR: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.html

    Args:
        data (pd.DataFrame): One column per series (e.g. several assets' returns),
        at least 2 columns.
        lags (int): The VAR order (number of lagged periods of every series included
        in every equation).
        forecast_steps (int, optional): The number of periods ahead to forecast.
        Defaults to 1.

    Returns:
        dict: The fitted intercept and per-lag coefficient matrices, the underlying
        per-equation regression result dicts, in-sample fitted values/residuals, and
        the `forecast_steps`-ahead forecast -- keys `lags`, `intercept`,
        `coefficient_matrices`, `equations`, `fitted_values`, `residuals`,
        `forecast`, `n_observations`, `variable_names`. Call `var_summary_table` for
        a combined coefficient table.

    Raises:
        TypeError: If `data` is not a `pd.DataFrame`.
        ValueError: If `data` has fewer than 2 columns, `lags` or `forecast_steps` is
        not a positive integer, or there are not enough observations to estimate the
        model.

    Notes:
    - Verified by simulating a synthetic bivariate VAR(1) with a known coefficient
    matrix and confirming the fitted coefficients recover it closely. VAR estimation is
    equation-by-equation OLS in both this function and statsmodels' VAR, so there is no
    estimation-method ambiguity, unlike ARIMA.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    n = 300
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    for t in range(1, n):
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.standard_normal() * 0.1
        y2[t] = 0.1 * y1[t - 1] + 0.6 * y2[t - 1] + rng.standard_normal() * 0.1

    data = pd.DataFrame({"Y1": y1, "Y2": y2})
    result = time_series_model.get_var_forecast(data, lags=1, forecast_steps=5)
    print(result["coefficient_matrices"][1].round(4))
    print(result["forecast"].round(4))
    ```
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pd.DataFrame, received {type(data).__name__}.")
    if lags < 1:
        raise InvalidArgumentError("lags must be a positive integer.")
    if forecast_steps < 1:
        raise InvalidArgumentError("forecast_steps must be a positive integer.")

    aligned = data.dropna()
    variable_names = list(aligned.columns)
    k = len(variable_names)

    if k < MINIMUM_VAR_SERIES:
        raise InvalidArgumentError(
            "data must have at least 2 columns (series) for a VAR model."
        )

    design, target = _build_lagged_design(aligned, lags)

    minimum_observations = k * lags + 1 + MINIMUM_VAR_OBSERVATIONS_BUFFER
    if len(design) <= minimum_observations:
        raise ValueError(
            f"Not enough observations ({len(design)}) to fit a VAR({lags}) model "
            f"across {k} series -- need more than {minimum_observations}."
        )

    equations: dict[str, dict] = {
        column: regression_model.get_ols(target[column], design, add_constant=True)
        for column in variable_names
    }

    intercept = pd.Series(
        {column: equation["coefficients"][0] for column, equation in equations.items()}
    )
    coefficient_matrices = _extract_lag_matrices(
        equations, variable_names, n_lags=lags, coefficient_offset=1
    )

    fitted_values = pd.DataFrame(
        {column: equation["fitted_values"] for column, equation in equations.items()},
        index=target.index,
    )
    residuals = pd.DataFrame(
        {column: equation["residuals"] for column, equation in equations.items()},
        index=target.index,
    )

    intercept_vector = intercept[variable_names].to_numpy()
    coefficient_arrays = {
        lag: coefficient_matrices[lag].loc[variable_names, variable_names].to_numpy()
        for lag in range(1, lags + 1)
    }

    history = list(aligned.tail(lags)[variable_names].to_numpy())
    forecasts = []
    for _ in range(forecast_steps):
        y_new = intercept_vector.copy()
        for lag in range(1, lags + 1):
            y_new = y_new + coefficient_arrays[lag] @ history[-lag]
        history.append(y_new)
        forecasts.append(y_new)

    forecast_index = pd.RangeIndex(1, forecast_steps + 1, name="Step")
    forecast = pd.DataFrame(forecasts, index=forecast_index, columns=variable_names)

    return {
        "lags": lags,
        "intercept": intercept,
        "coefficient_matrices": coefficient_matrices,
        "equations": equations,
        "fitted_values": fitted_values,
        "residuals": residuals,
        "forecast": forecast,
        "n_observations": len(design),
        "variable_names": variable_names,
    }


VAR_LAG_CRITERIA = ("aic", "bic", "hq", "fpe")


def get_var_lag_order(data: pd.DataFrame, max_lags: int = 10) -> pd.DataFrame:
    """
    Calculate the information criteria of a VAR for every lag order up to `max_lags`: the
    lag length the data supports, trading the fit against the number of coefficients.

    Every order is fitted on the same observations (those after the first `max_lags`), so the
    criteria are comparable. The formula is as follows, with k the series, T the observations
    used, p the lag order, E the residuals of the VAR(p) with a constant and m its coefficients:

    - Sigma_p = E' * E / T
    - m = p * k^2 + k
    - AIC = ln(Det(Sigma_p)) + 2 * m / T
    - BIC = ln(Det(Sigma_p)) + ln(T) * m / T
    - HQ = ln(Det(Sigma_p)) + 2 * ln(ln(T)) * m / T
    - FPE = ((T + k * p + 1) / (T - k * p - 1))^k * Det(Sigma_p)

    Det is the determinant and $$Sigma_p$$ the residual covariance of the VAR(p).

    The BIC and HQ are consistent (they pick the true order as T grows); the AIC and FPE
    tend to pick longer lags, which suits forecasting.

    For more information, see the following books and papers:

    - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis." Springer,
    section 4.3.
    - Akaike, H. (1974). "A New Look at the Statistical Model Identification." IEEE
    Transactions on Automatic Control, 19(6), 716-723.
    - Schwarz, G. (1978). "Estimating the Dimension of a Model." Annals of Statistics, 6(2),
    461-464.
    - Hannan, E.J. and Quinn, B.G. (1979). "The Determination of the Order of an
    Autoregression." Journal of the Royal Statistical Society, Series B, 41(2), 190-195.

    Referenced against:
    - statsmodels, VAR.select_order: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VAR.select_order.html

    Args:
        data (pd.DataFrame): The series, one per column.
        max_lags (int, optional): The largest lag order. Defaults to 10.

    Returns:
        pd.DataFrame: The AIC, BIC, HQ and FPE per lag order from 0 to `max_lags`.
    """
    aligned = data.dropna()
    k = aligned.shape[1]
    if max_lags < 1:
        raise InvalidArgumentError("max_lags must be a positive integer.")
    if len(aligned) - max_lags <= k * max_lags + 1 + MINIMUM_VAR_OBSERVATIONS_BUFFER:
        raise ValueError(
            f"Not enough observations ({len(aligned)}) for VAR lag orders up to {max_lags}."
        )

    values = aligned.to_numpy(dtype=float)
    unchanging = aligned.columns[np.ptp(values, axis=0) == 0]
    if len(unchanging):
        raise ValueError(
            f"{', '.join(map(str, unchanging))} does not change, so a VAR model has nothing "
            "to explain there. Leave it out."
        )
    observations = len(values) - max_lags
    target = values[max_lags:]

    rows = {}
    for order in range(max_lags + 1):
        design = np.column_stack(
            [np.ones(observations)]
            + [
                values[max_lags - lag : len(values) - lag]
                for lag in range(1, order + 1)
            ]
        )
        residuals = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
        log_determinant = np.linalg.slogdet(residuals.T @ residuals / observations)[1]
        penalty = (order * k**2 + k) / observations
        parameters = k * order + 1
        rows[order] = {
            "AIC": log_determinant + 2 * penalty,
            "BIC": log_determinant + np.log(observations) * penalty,
            "HQ": log_determinant + 2 * np.log(np.log(observations)) * penalty,
            "FPE": ((observations + parameters) / (observations - parameters)) ** k
            * np.exp(log_determinant),
        }

    return pd.DataFrame(rows).T.rename_axis("Lags")


def get_var_lags(data: pd.DataFrame, lags: int | str, max_lags: int = 10) -> int:
    """
    Resolve the lag order of a VAR: the number given, or the order with the lowest
    information criterion up to `max_lags`, see `get_var_lag_order`.

    Args:
        data (pd.DataFrame): The series, one per column.
        lags (int | str): The lag order, or the criterion that selects it. Options are: "aic"
            (Akaike), "bic" (Schwarz), "hq" (Hannan-Quinn), "fpe" (final prediction error).
        max_lags (int, optional): The largest order the criterion considers. Defaults to 10.

    Returns:
        int: The lag order, at least 1.
    """
    if not isinstance(lags, str):
        return lags

    check_option("lags", lags, VAR_LAG_CRITERIA)
    criteria = get_var_lag_order(data, max_lags)

    return max(int(criteria[lags.upper()].idxmin()), 1)


def get_var_diagnostics(
    var_result: dict, lags: int = 10, arch_lags: int = 5
) -> pd.Series:
    """
    Calculate the diagnostics of a fitted VAR: whether it is stable and whether its residuals
    are free of autocorrelation, normal and without volatility clustering.

    The formula is as follows, with k the series, T the observations of the fit, p its lags,
    uₜ its residuals and Cⱼ = Σₜ uₜuₜ₋ⱼ' / T their autocovariances:

    - Q = T^2 * sum(j=1..h, Tr(C_j' * C_0^(-1) * C_j * C_0^(-1)) / (T - j))
    - w_t = P^(-1) * (u_t - bar(u))
    - P * P' = sum(t=1..T, v_t * v_t') / T
    - v_t = u_t - bar(u)
    - b_1 = sum(t=1..T, w_t^3) / T
    - b_2 = sum(t=1..T, w_t^4) / T - 3
    - JB = T * b_1' * b_1 / 6 + T * b_2' * b_2 / 24
    - R_m^2 = 1 - 2 * Tr(hat(Omega) * hat(Omega_0)^(-1)) / (k * (k + 1))
    - LM = T_a * k * (k + 1) * R_m^2 / 2

    The stability check takes the moduli of the eigenvalues of the companion matrix of $$A_1$$,
    ..., $$A_p$$: the VAR is stable when the largest is below 1. Q is the portmanteau (Hosking)
    statistic, chi-squared with $$k^2 * (h - p)$$ degrees of freedom, h = `lags`, and Tr the
    trace. The normality (Lütkepohl) test uses $$b_1$$ and $$b_2$$, the skewness and excess kurtosis
    of every component of $$w_t$$, the powers taken element by element; JB is chi-squared with
    $$2 * k$$ degrees of freedom. The ARCH (multivariate LM) test regresses the distinct elements
    (the half-vectorization) of $$u_t * u_t'$$ on a constant and its own $$q = `arch_lags`$$ lags, with
    $$hat(Omega)$$ and $$hat(Omega_0)$$ the residual covariances of that regression and of the constant
    only; LM is over its $$T_a$$ observations and chi-squared with $$q * k^2 * (k + 1)^2 / 4$$ degrees of freedom.

    For more information, see the following books and papers:

    - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis." Springer,
    sections 2.1.1, 4.4 and 4.5, and 16.5 for the ARCH test.
    - Hosking, J.R.M. (1980). "The Multivariate Portmanteau Statistic." Journal of the
    American Statistical Association, 75(371), 602-608.
    - Doornik, J.A. and Hendry, D.F. (1997). "Modelling Dynamic Systems Using PcFiml 9.0 for
    Windows." International Thomson Business Press.

    Referenced against:
    - statsmodels, VARResults.is_stable, test_whiteness and test_normality: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.html

    Args:
        var_result (dict): A fitted VAR, as `get_var_forecast` returns it.
        lags (int, optional): The autocorrelation lags h of the portmanteau test, more than the
            lags of the VAR. Defaults to 10.
        arch_lags (int, optional): The lags q of the ARCH test. Defaults to 5.

    Returns:
        pd.Series: The largest root modulus and whether the VAR is stable, then the statistic,
        degrees of freedom and p-value of the portmanteau, normality and ARCH tests.
    """
    _require_var_result(var_result)
    order = var_result["lags"]
    if lags <= order:
        raise InvalidArgumentError(
            f"The portmanteau lags ({lags}) must exceed the lags of the VAR ({order})."
        )

    names = var_result["variable_names"]
    k = len(names)
    residuals = var_result["residuals"][names].to_numpy(dtype=float)
    observations = len(residuals)

    companion = np.zeros((k * order, k * order))
    companion[:k] = np.hstack(
        [
            var_result["coefficient_matrices"][lag].loc[names, names].to_numpy()
            for lag in range(1, order + 1)
        ]
    )
    companion[k:, :-k] = np.eye(k * (order - 1))
    largest_root = float(np.max(np.abs(np.linalg.eigvals(companion))))

    centred = residuals - residuals.mean(axis=0)
    inverse_zero = np.linalg.inv(centred.T @ centred / observations)
    portmanteau = 0.0
    for lag in range(1, lags + 1):
        autocovariance = centred[lag:].T @ centred[:-lag] / observations
        portmanteau += np.trace(
            autocovariance.T @ inverse_zero @ autocovariance @ inverse_zero
        ) / (observations - lag)
    portmanteau *= observations**2
    portmanteau_df = k**2 * (lags - order)

    standardized = np.linalg.solve(
        np.linalg.cholesky(centred.T @ centred / observations), centred.T
    )
    skewness = np.mean(standardized**3, axis=1)
    excess_kurtosis = np.mean(standardized**4, axis=1) - 3
    normality = observations * (
        skewness @ skewness / 6 + excess_kurtosis @ excess_kurtosis / 24
    )

    rows, columns = np.triu_indices(k)
    products = residuals[:, rows] * residuals[:, columns]
    dimension = products.shape[1]
    arch_target = products[arch_lags:]
    arch_observations = len(arch_target)
    arch = np.nan
    # The regression of vech(uₜuₜ') on its lags needs more observations than coefficients.
    if arch_observations > 2 * (1 + arch_lags * dimension):
        arch_design = np.column_stack(
            [np.ones(arch_observations)]
            + [products[arch_lags - lag : -lag] for lag in range(1, arch_lags + 1)]
        )
        arch_residuals = (
            arch_target
            - arch_design @ np.linalg.lstsq(arch_design, arch_target, rcond=None)[0]
        )
        demeaned = arch_target - arch_target.mean(axis=0)
        explained = 1 - 2 / (k * (k + 1)) * np.trace(
            arch_residuals.T @ arch_residuals @ np.linalg.pinv(demeaned.T @ demeaned)
        )
        arch = arch_observations * k * (k + 1) * explained / 2
    arch_df = arch_lags * dimension**2

    return pd.Series(
        {
            "Largest Root Modulus": largest_root,
            "Stable": bool(largest_root < 1),
            "Portmanteau Statistic": float(portmanteau),
            "Portmanteau Degrees of Freedom": portmanteau_df,
            "Portmanteau P-Value": float(stats.chi2.sf(portmanteau, portmanteau_df)),
            "Normality Statistic": float(normality),
            "Normality Degrees of Freedom": 2 * k,
            "Normality P-Value": float(stats.chi2.sf(normality, 2 * k)),
            "ARCH Statistic": float(arch),
            "ARCH Degrees of Freedom": arch_df,
            "ARCH P-Value": float(stats.chi2.sf(arch, arch_df)),
        },
        dtype=object,
    )


def _wold_ma_matrices(
    coefficient_matrices: dict[int, pd.DataFrame],
    variable_names: list[str],
    lags: int,
    periods: int,
) -> list[np.ndarray]:
    """
    Recursively builds the Wold (moving-average) representation `Psi_0, ..., Psi_periods`
    of a fitted VAR(`lags`), via `Psi_0 = I` and
    `Psi_n = SUM_{l=1}^{min(n, lags)} Phi_l @ Psi_(n-l)` -- the standard MA(infinity)
    recursion (Lütkepohl, 2005, "New Introduction to Multiple Time Series Analysis",
    Section 2.1.2), truncated at `periods`. Shared by `get_impulse_response_function`
    (which orthogonalizes `Psi_n` via a Cholesky factor) and
    `get_variance_decomposition` (which accumulates `Psi_n`'s squared entries).
    """
    k = len(variable_names)
    phi = {
        lag: coefficient_matrices[lag].loc[variable_names, variable_names].to_numpy()
        for lag in range(1, lags + 1)
    }

    psi = [np.eye(k)]
    for n in range(1, periods + 1):
        psi_n = np.zeros((k, k))
        for lag in range(1, min(n, lags) + 1):
            psi_n = psi_n + phi[lag] @ psi[n - lag]
        psi.append(psi_n)

    return psi


def irf_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the response table of an Impulse Response Function: the responses to every shock
    side by side.

    The table takes a `get_impulse_response_function` result dict, each shock variable's
    response table concatenated side by side under a top-level column per shock variable.

    Args:
        result (dict): A fitted IRF result dict, as returned by
        `get_impulse_response_function`.

    Returns:
        pd.DataFrame: The combined response table, with the column levels named "Shock"
        and "Response".
    """
    return pd.concat(result["responses"], axis=1, names=["Shock", "Response"])


_VAR_RESULT_KEYS = {"coefficient_matrices", "variable_names", "lags", "residuals"}


def _require_var_result(var_result: dict) -> None:
    """
    Shared validation for `get_impulse_response_function`/`get_variance_decomposition`
    -- both need a fitted `get_var_forecast` result dict specifically (not just any
    dict), so this checks for the keys they actually read rather than accepting an
    arbitrary mapping.
    """
    if not isinstance(var_result, dict) or not _VAR_RESULT_KEYS.issubset(var_result):
        raise TypeError(
            "var_result must be a dict returned by get_var_forecast (missing one or "
            f"more of {sorted(_VAR_RESULT_KEYS)})."
        )


def _residual_covariance(var_result: dict) -> np.ndarray:
    """
    The degrees-of-freedom adjusted residual covariance matrix `Sigma_u` of a fitted VAR.

    Each equation of a VAR(p) in `k` variables estimates `k * p + 1` parameters (one
    coefficient per variable per lag, plus the intercept), so the residual cross-product
    has to be divided by `T - (k * p + 1)`, not by the `T - 1` a plain sample covariance
    would use. Dividing by `T - 1` leaves `Sigma_u` too small by a factor of
    `(T - k * p - 1) / (T - 1)`, which scales every orthogonalized impulse response by
    the square root of that -- roughly 1% for a small bivariate system, and worse as the
    number of lags or variables grows. This matches `sigma_u` on statsmodels'
    `VARResults`.

    Args:
        var_result (dict): A result dict returned by `get_var_forecast`.

    Returns:
        np.ndarray: The `k` x `k` residual covariance matrix.

    Raises:
        ValueError: If the VAR leaves no degrees of freedom for the covariance estimate.
    """
    variable_names = var_result["variable_names"]
    residuals = var_result["residuals"][variable_names].dropna().to_numpy()
    n_observations, k = residuals.shape
    degrees_of_freedom = n_observations - (k * var_result["lags"] + 1)

    if degrees_of_freedom <= 0:
        raise ValueError(
            f"A VAR({var_result['lags']}) in {k} variables estimates "
            f"{k * var_result['lags'] + 1} parameters per equation, which leaves no "
            f"degrees of freedom in {n_observations} observations -- use fewer lags."
        )

    return residuals.T @ residuals / degrees_of_freedom


def get_impulse_response_function(
    var_result: dict, periods: int = 10, orthogonalized: bool = True
) -> dict:
    """
    Calculate the Impulse Response Function (IRF) of a Vector Autoregression: how a
    one-standard-deviation shock to each variable propagates through the whole system over
    the periods ahead.

    Also known as: IRF.

    A VAR's moving-average (Wold) representation `Y_t = SUM_{n=0}^inf(Psi_n * e_(t-n))`
    gives the reduced-form response `Psi_n` of the system `n` periods after a unit
    reduced-form shock `e_t`. Because the reduced-form residuals are typically
    contemporaneously correlated (a shock to one variable's equation coincides with
    shocks to the others'), the orthogonalized response (the default, and the standard
    choice for interpretation) instead identifies structural shocks via a Cholesky
    decomposition of the residual covariance matrix `Sigma_u = P @ P.T` and reports
    `Theta_n = Psi_n @ P` -- the response to a one-standard-deviation structural shock
    that is, by construction, uncorrelated with the other shocks. This makes the
    ordering of `var_result.variable_names` an identifying assumption: the Cholesky
    factor is lower-triangular, so the first variable is treated as contemporaneously
    unaffected by (i.e. causally prior to) every other variable, the second is
    contemporaneously affected only by the first, and so on -- reorder the columns of
    the `data` passed to `get_var_forecast` to change this assumption.

    For more information about the method, see the following reference:

    - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis."
      Springer, Chapter 2.3.2.

    Referenced against:
    - statsmodels, VARResults.irf: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.irf.html

    Args:
        var_result (dict): A fitted VAR result dict, from `get_var_forecast`.
        periods (int, optional): The number of periods ahead to trace the response
        out to. Defaults to 10.
        orthogonalized (bool, optional): Whether to orthogonalize the shocks via a
        Cholesky decomposition of the residual covariance matrix (see above). If
        False, returns the reduced-form response to a unit (not orthogonalized, and
        not standardized) reduced-form shock instead -- rarely what's wanted given
        contemporaneously correlated residuals, but provided for completeness/
        cross-checking against other software. Defaults to True.

    Returns:
        dict: The horizon-by-horizon response of every variable to a shock in every
        other variable -- keys `periods`, `orthogonalized`, `responses`,
        `variable_names`. Call `irf_summary_table` for a combined table.

    Raises:
        TypeError: If `var_result` is not a `get_var_forecast` result dict.
        ValueError: If `periods` is not a positive integer.

    Notes:
    - Verified by simulating a synthetic bivariate VAR(1) with a known coefficient
    matrix and confirming the impact (horizon 0) response of a variable to its own
    shock equals that shock's standard deviation, and by confirming the sum of squared
    orthogonalized responses at each horizon matches `get_variance_decomposition`'s
    un-normalized forecast error variance exactly.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    n = 300
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    for t in range(1, n):
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.standard_normal() * 0.1
        y2[t] = 0.1 * y1[t - 1] + 0.6 * y2[t - 1] + rng.standard_normal() * 0.1

    data = pd.DataFrame({"Y1": y1, "Y2": y2})
    var_result = time_series_model.get_var_forecast(data, lags=1)
    irf = time_series_model.get_impulse_response_function(var_result, periods=10)
    print(irf["responses"]["Y1"].round(4))
    ```
    """
    _require_var_result(var_result)
    if periods < 1:
        raise InvalidArgumentError("periods must be a positive integer.")

    variable_names = var_result["variable_names"]
    psi = _wold_ma_matrices(
        var_result["coefficient_matrices"],
        variable_names,
        var_result["lags"],
        periods,
    )

    if orthogonalized:
        cholesky_factor = np.linalg.cholesky(_residual_covariance(var_result))
        theta = [psi_n @ cholesky_factor for psi_n in psi]
    else:
        theta = psi

    horizon_index = pd.RangeIndex(0, periods + 1, name="Horizon")
    responses = {
        shock_name: pd.DataFrame(
            [theta_n[:, shock_index] for theta_n in theta],
            index=horizon_index,
            columns=variable_names,
        )
        for shock_index, shock_name in enumerate(variable_names)
    }

    return {
        "periods": periods,
        "orthogonalized": orthogonalized,
        "responses": responses,
        "variable_names": variable_names,
    }


def variance_decomposition_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the table of a Forecast Error Variance Decomposition: the decomposition of every
    variable side by side.

    The table takes a `get_variance_decomposition` result dict, each response variable's
    decomposition table concatenated side by side under a top-level column per response
    variable.

    Args:
        result (dict): A fitted FEVD result dict, as returned by
        `get_variance_decomposition`.

    Returns:
        pd.DataFrame: The combined decomposition table, with the column levels named
        "Response" and "Shock".
    """
    return pd.concat(result["decomposition"], axis=1, names=["Response", "Shock"])


def get_variance_decomposition(var_result: dict, periods: int = 10) -> dict:
    """
    Calculate the (orthogonalized) Forecast Error Variance Decomposition (FEVD) of a Vector
    Autoregression: which share of each variable's forecast error variance comes from the
    shock of each variable.

    The shares are calculated for every horizon $$h = 1$$, ..., periods.

    Also known as: FEVD, variance decomposition.

    Using the same orthogonalized moving-average representation as
    `get_impulse_response_function` (`Theta_n = Psi_n @ P`, `P` the Cholesky factor of
    the residual covariance matrix), the `h`-step-ahead forecast error of variable `i`
    is `SUM_{n=0}^(h-1) Theta_n @ e_(t+h-n)`. Because the structural shocks `e` are
    orthogonal by construction, the total forecast error variance splits additively
    across shocks:

    - Var_i(h) = SUM_j SUM_{n=0}^(h-1) Theta_n[i, j]^2

    and shock `j`'s share is that inner sum divided by `Var_i(h)`. A large own-shock
    share at short horizons that decays as `h` grows is the classic signature of a
    variable that is initially self-driven but increasingly explained by the rest of
    the system over time. As with the IRF, the split depends on the Cholesky
    ordering of `var_result.variable_names` (see `get_impulse_response_function`).

    For more information about the method, see the following reference:

    - Lütkepohl, H. (2005). "New Introduction to Multiple Time Series Analysis."
      Springer, Chapter 2.3.3.

    Referenced against:
    - statsmodels, VARResults.fevd: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.fevd.html

    Args:
        var_result (dict): A fitted VAR result dict, from `get_var_forecast`.
        periods (int, optional): The forecast horizon to decompose out to. Defaults
        to 10.

    Returns:
        dict: Each variable's forecast error variance share attributable to each
        shock, at every horizon `1, ..., periods` -- keys `periods`,
        `decomposition`, `variable_names`. Call `variance_decomposition_summary_table`
        for a combined table.

    Raises:
        TypeError: If `var_result` is not a `get_var_forecast` result dict.
        ValueError: If `periods` is not a positive integer.

    Notes:
    - Verified by confirming every row of every variable's decomposition sums to 1,
    and that horizon-1's decomposition for the first (Cholesky-ordered) variable
    attributes 100% of its variance to its own shock (by construction, the first
    variable has no contemporaneous exposure to the others' structural shocks).

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    n = 300
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    for t in range(1, n):
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.standard_normal() * 0.1
        y2[t] = 0.1 * y1[t - 1] + 0.6 * y2[t - 1] + rng.standard_normal() * 0.1

    data = pd.DataFrame({"Y1": y1, "Y2": y2})
    var_result = time_series_model.get_var_forecast(data, lags=1)
    fevd = time_series_model.get_variance_decomposition(var_result, periods=10)
    print(fevd["decomposition"]["Y2"].round(4))
    ```
    """
    _require_var_result(var_result)
    if periods < 1:
        raise InvalidArgumentError("periods must be a positive integer.")

    variable_names = var_result["variable_names"]
    k = len(variable_names)
    psi = _wold_ma_matrices(
        var_result["coefficient_matrices"],
        variable_names,
        var_result["lags"],
        periods,
    )
    cholesky_factor = np.linalg.cholesky(_residual_covariance(var_result))
    theta = [psi_n @ cholesky_factor for psi_n in psi]

    squared_theta = np.stack([t**2 for t in theta])  # shape (periods + 1, k, k)
    cumulative = np.cumsum(squared_theta, axis=0)  # cumulative over horizon

    # Horizon h (1-indexed) reads cumulative[h - 1], so 1..periods is [0:periods].
    horizon_index = pd.RangeIndex(1, periods + 1, name="Horizon")
    decomposition = {
        variable_names[i]: pd.DataFrame(
            cumulative[0:periods, i, :]
            / cumulative[0:periods, i, :].sum(axis=1, keepdims=True),
            index=horizon_index,
            columns=variable_names,
        )
        for i in range(k)
    }

    return {
        "periods": periods,
        "decomposition": decomposition,
        "variable_names": variable_names,
    }


def get_generalized_variance_decomposition(
    var_result: dict, periods: int = 10
) -> pd.DataFrame:
    """
    Calculate the Generalized Forecast Error Variance Decomposition (GFEVD) of a Vector Autoregression:
    which share of each variable's forecast error variance comes from a shock to each variable, without
    depending on the order of the variables.

    The orthogonalized decomposition of `get_variance_decomposition` identifies the shocks with a Cholesky
    factor, so its shares change with the order of the variables. The generalized decomposition of Koop,
    Pesaran and Potter (1996) and Pesaran and Shin (1998) shocks one variable at a time and lets the others
    respond through their historical correlation with it, which needs no ordering. Because the shocks are
    correlated, the raw shares of a row do not sum to 1; following Diebold and Yilmaz (2012) each row is
    divided by its sum.

    The formula is as follows:

    - theta_{i,j}(H) = sum(h=0..H-1, (e_i' * Psi_h * Sigma * e_j)^2) / (sigma_{j,j} * M_i)
    - M_i = sum(h=0..H-1, e_i' * Psi_h * Sigma * Psi_h' * e_i)
    - S_{i,j}(H) = theta_{i,j}(H) / sum(j=1..N, theta_{i,j}(H))

    Where $$Psi_h$$ are the moving-average matrices of the VAR ($$Psi_0 = I$$), $$Sigma$$ the residual
    covariance matrix with diagonal $$sigma_{j,j}$$, $$e_i$$ the i-th unit vector, N the number of
    variables and H = `periods` the forecast horizon. $$S_{i,j}(H)$$, the normalized share, is
    the share of variable i's H-step forecast error variance due to shocks to variable j.

    For more information about the method, see the following papers:

    - Koop, G., Pesaran, M.H. and Potter, S.M. (1996). "Impulse Response Analysis in Nonlinear
    Multivariate Models." Journal of Econometrics, 74(1), 119-147.
    - Pesaran, H.H. and Shin, Y. (1998). "Generalized Impulse Response Analysis in Linear Multivariate
    Models." Economics Letters, 58(1), 17-29.
    - Diebold, F.X. and Yilmaz, K. (2012). "Better to Give than to Receive: Predictive Directional
    Measurement of Volatility Spillovers." International Journal of Forecasting, 28(1), 57-66.

    Shares similar logic:
    - statsmodels, VARResults.ma_rep: https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.ma_rep.html

    Args:
        var_result (dict): A fitted VAR result dict, from `get_var_forecast`.
        periods (int, optional): The forecast horizon H. Defaults to 10.

    Returns:
        pd.DataFrame: The normalized shares θ̃ᵢⱼ(H), with the receiving variable i in the rows and the
        shocked variable j in the columns; every row sums to 1.

    Raises:
        TypeError: If `var_result` is not a `get_var_forecast` result dict.
        ValueError: If `periods` is not a positive integer.

    Notes:
    - The shares do not depend on the scaling of Σ (the degrees of freedom of its estimate), since Σ
    enters the numerator twice and is divided by σⱼⱼ and the denominator once.
    - With uncorrelated residuals (a diagonal Σ) the generalized decomposition equals the orthogonalized
    one of `get_variance_decomposition` at the same horizon.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    n = 300
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    for t in range(1, n):
        shock = rng.standard_normal()
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + (shock + rng.standard_normal()) * 0.1
        y2[t] = 0.1 * y1[t - 1] + 0.6 * y2[t - 1] + (shock + rng.standard_normal()) * 0.1

    data = pd.DataFrame({"Y1": y1, "Y2": y2})
    var_result = time_series_model.get_var_forecast(data, lags=1)
    print(time_series_model.get_generalized_variance_decomposition(var_result, periods=10).round(4))
    ```

    Which returns:

    ```
            Y1      Y2
    Y1  0.7118  0.2882
    Y2  0.2328  0.7672
    ```
    """
    _require_var_result(var_result)
    if periods < 1:
        raise InvalidArgumentError("periods must be a positive integer.")

    variable_names = var_result["variable_names"]
    psi = _wold_ma_matrices(
        var_result["coefficient_matrices"],
        variable_names,
        var_result["lags"],
        periods - 1,
    )
    sigma = _residual_covariance(var_result)

    # Ψₕ Σ holds eᵢ' Ψₕ Σ eⱼ in row i and column j, and Ψₕ Σ Ψₕ' holds the own variance terms on its diagonal.  # noqa: E501
    numerator = np.sum([(psi_h @ sigma) ** 2 for psi_h in psi], axis=0) / np.diag(sigma)
    denominator = np.sum([np.diag(psi_h @ sigma @ psi_h.T) for psi_h in psi], axis=0)

    decomposition = numerator / denominator[:, np.newaxis]
    decomposition = decomposition / decomposition.sum(axis=1, keepdims=True)

    return pd.DataFrame(decomposition, index=variable_names, columns=variable_names)


def get_connectedness(var_result: dict, periods: int = 10) -> dict:
    """
    Calculate the Diebold-Yilmaz connectedness of a Vector Autoregression: how much of the variables'
    forecast error variance comes from shocks to the other variables, in total, from and to each variable
    and between each pair.

    Diebold and Yilmaz (2009, 2012, 2014) read the Generalized Forecast Error Variance Decomposition
    (`get_generalized_variance_decomposition`) as a network: the share θ̃ᵢⱼ is how much variable j
    transmits to variable i. Applied to returns it measures return spillovers, applied to volatilities
    volatility spillovers. A total connectedness that rises sharply marks a crisis, when shocks travel
    between markets; the net connectedness says which variables transmit shocks (positive) and which
    receive them (negative).

    The formula is as follows:

    - From Others_i = sum(j=1..N, S_{i,j}(H)) - S_{i,i}(H)
    - To Others_j = sum(i=1..N, S_{i,j}(H)) - S_{j,j}(H)
    - Net_i = To Others_i - From Others_i
    - Total Connectedness = sum(i=1..N, From Others_i) / N

    Where $$S_{i,j}(H)$$ is the normalized generalized variance share at horizon H = `periods` and
    N the number of variables. From $$Others_i$$ is the share of variable i's forecast error
    variance from the others and To $$Others_j$$ what variable j contributes to the others'
    forecast error variances. Every value is a decimal: 0.45 total connectedness means 45% of the forecast error variance
    comes from shocks to other variables. To Othersⱼ can exceed 1, From Othersᵢ cannot.

    For more information about the method, see the following papers:

    - Diebold, F.X. and Yilmaz, K. (2009). "Measuring Financial Asset Return and Volatility Spillovers,
    with Application to Global Equity Markets." The Economic Journal, 119(534), 158-171.
    - Diebold, F.X. and Yilmaz, K. (2012). "Better to Give than to Receive: Predictive Directional
    Measurement of Volatility Spillovers." International Journal of Forecasting, 28(1), 57-66.
    - Diebold, F.X. and Yilmaz, K. (2014). "On the Network Topology of Variance Decompositions: Measuring
    the Connectedness of Financial Firms." Journal of Econometrics, 182(1), 119-134.

    Args:
        var_result (dict): A fitted VAR result dict, from `get_var_forecast`.
        periods (int, optional): The forecast horizon H. Defaults to 10.

    Returns:
        dict: The normalized shares and the connectedness measures -- keys `periods`, `decomposition`
        (the pairwise table θ̃ᵢⱼ, receiving variable in the rows), `from_others`, `to_others`, `net`
        (pd.Series per variable), `total` (float) and `variable_names`. Call `connectedness_summary_table`
        for the connectedness table of Diebold and Yilmaz.

    Raises:
        TypeError: If `var_result` is not a `get_var_forecast` result dict.
        ValueError: If `periods` is not a positive integer.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    n = 300
    y1 = np.zeros(n)
    y2 = np.zeros(n)
    for t in range(1, n):
        shock = rng.standard_normal()
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + (shock + rng.standard_normal()) * 0.1
        y2[t] = 0.1 * y1[t - 1] + 0.6 * y2[t - 1] + (shock + rng.standard_normal()) * 0.1

    data = pd.DataFrame({"Y1": y1, "Y2": y2})
    var_result = time_series_model.get_var_forecast(data, lags=1)
    result = time_series_model.get_connectedness(var_result, periods=10)
    print(round(result["total"], 4))
    print(result["net"].round(4))
    ```

    Which returns:

    ```
    0.2605
    Y1   -0.0554
    Y2    0.0554
    dtype: float64
    ```
    """
    decomposition = get_generalized_variance_decomposition(var_result, periods)
    spillovers = decomposition.to_numpy()
    own = np.diag(spillovers)

    from_others = pd.Series(spillovers.sum(axis=1) - own, index=decomposition.index)
    to_others = pd.Series(spillovers.sum(axis=0) - own, index=decomposition.columns)

    return {
        "periods": periods,
        "decomposition": decomposition,
        "from_others": from_others,
        "to_others": to_others,
        "net": to_others - from_others,
        "total": float(from_others.sum() / len(from_others)),
        "variable_names": var_result["variable_names"],
    }


def connectedness_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the connectedness table of Diebold and Yilmaz: the pairwise variance shares with what each
    variable receives from and transmits to the others and the total connectedness.

    The table takes a `get_connectedness` result dict: the pairwise shares θ̃ᵢⱼ (receiving variable in the
    rows, transmitting variable in the columns) with a "From Others" column, and "To Others" and "Net"
    rows below them. The cell where the "To Others" row meets the "From Others" column holds the total
    connectedness, as in Diebold and Yilmaz (2012, Table 2).

    Args:
        result (dict): A connectedness result dict, as returned by `get_connectedness`.

    Returns:
        pd.DataFrame: The connectedness table.
    """
    table = result["decomposition"].copy()
    table["From Others"] = result["from_others"]
    table.loc["To Others"] = pd.concat(
        [result["to_others"], pd.Series({"From Others": result["total"]})]
    )
    table.loc["Net"] = result["net"]

    return table


def get_rolling_connectedness(
    data: pd.DataFrame, lags: int = 1, periods: int = 10, window: int = 200
) -> pd.DataFrame:
    """
    Calculate the Diebold-Yilmaz connectedness over a rolling window: how the total connectedness and each
    variable's net connectedness move over time.

    Every window of `window` observations gets its own VAR(`lags`) fit and its own generalized variance
    decomposition at horizon `periods` (see `get_connectedness`), dated by the last observation of the
    window, so a value only uses data up to its date. Diebold and Yilmaz (2012) use 200-day windows and a
    10-day horizon.

    The formula is as follows:

    - Total Connectedness_t = sum(i=1..N, sum(j=1..N, S_{i,j,t}(H)) - S_{i,i,t}(H)) / N
    - Net_{i,t} = sum(j=1..N, S_{j,i,t}(H) - S_{i,j,t}(H))

    Where $$S_{i,j,t}(H)$$ is the normalized generalized variance share of the VAR fitted on the
    `window` observations up to t and N the number of variables.

    For more information about the method, see the following paper:

    - Diebold, F.X. and Yilmaz, K. (2012). "Better to Give than to Receive: Predictive Directional
    Measurement of Volatility Spillovers." International Journal of Forecasting, 28(1), 57-66.

    Args:
        data (pd.DataFrame): One column per series (e.g. several assets' returns), at least 2 columns.
        lags (int, optional): The VAR order. Defaults to 1.
        periods (int, optional): The forecast horizon H. Defaults to 10.
        window (int, optional): The number of observations of every VAR fit. Defaults to 200.

    Returns:
        pd.DataFrame: The total connectedness in the "Total" column and each variable's net connectedness
        in a column named after it, one row per window end date.

    Raises:
        ValueError: If `window` leaves too few observations to fit the VAR.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.standard_normal((260, 3)) * 0.01, columns=["A", "B", "C"])
    data["B"] += 0.5 * data["A"]

    print(time_series_model.get_rolling_connectedness(data, window=250).round(4).tail(3))
    ```

    Which returns:

    ```
          Total       A       B       C
    257  0.1189  0.0147  0.0009 -0.0155
    258  0.1180  0.0145  0.0017 -0.0162
    259  0.1205  0.0141 -0.0002 -0.0139
    ```
    """
    aligned = data.dropna()
    if len(aligned) < window:
        raise ValueError(
            f"The {len(aligned)} observations without gaps are fewer than the window of {window}. "
            "Use a smaller window or a longer history."
        )

    variable_names = list(aligned.columns)
    k = len(variable_names)
    design, target = _build_lagged_design(aligned, lags)
    design = np.column_stack([np.ones(len(design)), design.to_numpy()])
    target = target.to_numpy()

    if window - lags <= k * lags + 1 + MINIMUM_VAR_OBSERVATIONS_BUFFER:
        raise InvalidArgumentError(
            f"A window of {window} leaves too few observations to fit a VAR({lags}) model across {k} series -- "  # noqa: E501
            f"need a window above {k * lags + 1 + MINIMUM_VAR_OBSERVATIONS_BUFFER + lags}."
        )

    rows = {}

    # Each window is the equation-by-equation OLS of get_var_forecast on its own `window` observations
    # (the first `lags` of them only serve as lags), solved in one least squares call since only the
    # coefficients and residuals enter the decomposition.
    for end in range(window, len(aligned) + 1):
        window_design = design[end - window : end - lags]
        window_target = target[end - window : end - lags]
        coefficients = np.linalg.lstsq(window_design, window_target, rcond=None)[0]
        var_result = {
            "lags": lags,
            "variable_names": variable_names,
            "coefficient_matrices": {
                lag: pd.DataFrame(
                    coefficients[1 + (lag - 1) * k : 1 + lag * k].T,
                    index=variable_names,
                    columns=variable_names,
                )
                for lag in range(1, lags + 1)
            },
            "residuals": pd.DataFrame(
                window_target - window_design @ coefficients, columns=variable_names
            ),
        }
        result = get_connectedness(var_result, periods)
        rows[aligned.index[end - 1]] = pd.concat(
            [pd.Series({"Total": result["total"]}), result["net"]]
        )

    return pd.DataFrame.from_dict(rows, orient="index")


def vecm_summary_table(result: dict) -> pd.DataFrame:
    """
    Build the table of a Vector Error Correction Model: the cointegrating vector(s) (beta)
    and adjustment speeds (alpha) side by side.

    The table takes a `get_vecm_forecast` result dict and is indexed by variable name.

    Args:
        result (dict): A fitted VECM result dict, as returned by `get_vecm_forecast`.

    Returns:
        pd.DataFrame: The combined table.
    """
    return pd.concat(
        {
            "Cointegrating Vector": result["cointegrating_vectors"],
            "Adjustment Speed": result["adjustment_speeds"],
        },
        axis=1,
    )


def get_vecm_forecast(
    data: pd.DataFrame,
    lags: int = 1,
    forecast_steps: int = 1,
    significance: float = 0.05,
) -> dict:
    """
    Fit a Vector Error Correction Model (VECM) and forecast it: how cointegrated series move
    back towards their long-run equilibrium while following their short-run dynamics.

    The model is fitted with statsmodels' VECM.

    Also known as: VECM, error correction model (for the multivariate/cointegrated
    case).

    A plain VAR in levels is misspecified for non-stationary, cointegrated series (see
    `cointegration_model.get_johansen_cointegration`), and a VAR in differences throws
    away the long-run equilibrium relationship entirely. The VECM keeps both: it
    models the change in each series as reacting partly to how far the system
    currently sits from its long-run equilibrium/equilibria (the "error correction"
    term) and partly to recent short-run dynamics:

    - Delta_Y_t = Pi * Y_(t-1) + SUM_{i=1}^{lags}(Gamma_i * Delta_Y_(t-i)) + c + e_t
    - Pi = alpha * beta'

    Where `beta` (the cointegrating vector(s)) and the cointegrating rank are taken
    from `cointegration_model.get_johansen_cointegration` -- reused here rather than
    re-derived, since that function already contains this codebase's verified
    rank-testing machinery. Given the rank, `alpha`, `beta` and the `Gamma_i`
    short-run matrices are then jointly estimated by statsmodels' VECM (with an
    unrestricted constant outside the cointegrating relation, Johansen's case 3, matching
    the convention used for rank determination).

    Forecasts are produced on the levels scale via the fitted model's own multi-step
    forecast recursion.

    For more information about the method, see the following paper:

    - Engle, R.F., & Granger, C.W.J. (1987). "Co-integration and Error Correction:
    Representation, Estimation, and Testing." Econometrica, 55(2), 251-276.

    Args:
        data (pd.DataFrame): One column per series, in LEVELS (e.g. price levels, not
        returns) -- a VECM only makes sense for non-stationary, cointegrated series,
        the same input `get_johansen_cointegration` expects.
        lags (int, optional): The number of lagged first differences to include
        as short-run dynamics. Defaults to 1.
        forecast_steps (int, optional): The number of periods ahead to forecast.
        Defaults to 1.
        significance (float, optional): The significance level (one of 0.01, 0.05,
        0.10) at which the Johansen trace test determines the cointegrating rank.
        Defaults to 0.05.

    Returns:
        dict: The fitted cointegrating vector(s), adjustment speeds, short-run
        coefficient matrices, in-sample fitted values/residuals (differenced scale),
        and the `forecast_steps`-ahead forecast (levels scale) -- keys `rank`,
        `lags`, `cointegrating_vectors` (`beta`, shape `(k, rank)`),
        `adjustment_speeds` (`alpha`, shape `(k, rank)`), `short_run_coefficients`
        (`{lag: (k, k) DataFrame}` of the `Gamma_l` matrices, same layout as
        `get_var_forecast`'s `coefficient_matrices`), `intercept`, `fitted_values`,
        `residuals`, `forecast`, `n_observations`, `variable_names`. Call
        `vecm_summary_table` for the cointegrating vector(s)/adjustment speeds side
        by side.

    Raises:
        TypeError: If `data` is not a `pd.DataFrame`.
        ValueError: If `lags` or `forecast_steps` is not a positive integer,
        `significance` is not one of 0.01/0.05/0.10, there are not enough
        observations, or -- most importantly -- the Johansen test does not reject a
        cointegrating rank of 0 at `significance`, in which case a VECM is not an
        appropriate model (use `get_var_forecast` on the differenced data instead).

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.econometrics.forecasting import time_series_model

    rng = np.random.default_rng(3)
    n = 300
    common_trend = np.cumsum(rng.standard_normal(n))
    series_a = common_trend + rng.standard_normal(n) * 0.2
    series_b = common_trend * 1.5 + 3 + rng.standard_normal(n) * 0.2

    data = pd.DataFrame({"A": series_a, "B": series_b})
    result = time_series_model.get_vecm_forecast(data, lags=1, forecast_steps=5)
    print(result["cointegrating_vectors"].round(4))
    print(result["forecast"].round(4))
    ```
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pd.DataFrame, received {type(data).__name__}.")
    if lags < 1:
        raise InvalidArgumentError(
            "lags must be a positive integer -- with 0 lags there is no short-run "
            "dynamics term to estimate."
        )
    if forecast_steps < 1:
        raise InvalidArgumentError("forecast_steps must be a positive integer.")
    if significance not in JOHANSEN_TRACE_CRITICAL_VALUE_COLUMNS:
        raise InvalidArgumentError(
            "significance must be one of 0.01, 0.05 or 0.10 -- the only levels "
            "tabulated by cointegration_model.get_johansen_cointegration."
        )

    aligned = data.dropna()
    variable_names = list(aligned.columns)
    k = len(variable_names)

    johansen_result = cointegration_model.get_johansen_cointegration(
        aligned, det_order=0, lags=lags
    )

    if johansen_result["Trace Statistic"].isna().all():
        raise ValueError(
            f"Not enough observations to fit a Johansen/VECM model with "
            f"lags={lags} across {k} series."
        )

    critical_value_column = JOHANSEN_TRACE_CRITICAL_VALUE_COLUMNS[significance]
    rank = 0
    for label in johansen_result.index:
        if (
            johansen_result.loc[label, "Trace Statistic"]
            > johansen_result.loc[label, critical_value_column]
        ):
            rank += 1
        else:
            break

    if rank == 0:
        raise ValueError(
            "The Johansen test does not reject a cointegrating rank of 0 (no "
            f"cointegration) at the {significance:.0%} level -- a VECM is not "
            "appropriate for these series; use get_var_forecast on the differenced "
            "data instead."
        )

    vecm = import_optional("statsmodels.tsa.vector_ar.vecm", "The VECM forecast")

    try:
        sm_result = vecm.VECM(
            aligned, k_ar_diff=lags, coint_rank=rank, deterministic="co"
        ).fit()
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError(
            f"Could not fit a VECM with rank {rank} and lags={lags} across "
            f"{k} series."
        ) from error

    cointegrating_vector_names = [f"EC{i + 1}" for i in range(rank)]

    cointegrating_vectors = pd.DataFrame(
        sm_result.beta, index=variable_names, columns=cointegrating_vector_names
    )
    adjustment_speeds = pd.DataFrame(
        sm_result.alpha, index=variable_names, columns=cointegrating_vector_names
    )
    intercept = pd.Series(sm_result.const.ravel(), index=variable_names)

    short_run_coefficients = {}
    for lag in range(1, lags + 1):
        block = sm_result.gamma[:, (lag - 1) * k : lag * k]
        matrix = pd.DataFrame(block, index=variable_names, columns=variable_names)
        matrix.index.name = "Equation"
        short_run_coefficients[lag] = matrix

    residual_index = aligned.index[-sm_result.resid.shape[0] :]
    fitted_values = pd.DataFrame(
        sm_result.fittedvalues, index=residual_index, columns=variable_names
    )
    residuals = pd.DataFrame(
        sm_result.resid, index=residual_index, columns=variable_names
    )

    forecast_values = sm_result.predict(steps=forecast_steps)
    forecast_index = pd.RangeIndex(1, forecast_steps + 1, name="Step")
    forecast = pd.DataFrame(
        forecast_values, index=forecast_index, columns=variable_names
    )

    return {
        "rank": rank,
        "lags": lags,
        "cointegrating_vectors": cointegrating_vectors,
        "adjustment_speeds": adjustment_speeds,
        "short_run_coefficients": short_run_coefficients,
        "intercept": intercept,
        "fitted_values": fitted_values,
        "residuals": residuals,
        "forecast": forecast,
        "n_observations": int(sm_result.nobs),
        "variable_names": variable_names,
    }


def get_local_projections(
    response: pd.Series,
    shock: pd.Series,
    horizons: int = 10,
    lags: int = 1,
    cumulative: bool = False,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Calculate the impulse response of a series to a shock by local projections: how the
    series moves h periods after a one-unit move in the shock, estimated by a separate
    regression for every horizon instead of iterating a fitted VAR.

    Each horizon has its own regression of the series h periods ahead on today's shock, with
    lags of both as controls, so a misspecified VAR does not carry its errors into every
    later horizon. The errors of overlapping horizons are autocorrelated, so the standard
    errors are Newey-West with $$h + 1$$ lags.

    The formula is as follows:

    - y(t+h) = alpha_h + beta_h * s_t + sum(l=1..p, gamma_{h,l} * y(t-l) + delta_{h,l} * s(t-l)) + epsilon(t+h)
    - Y(t+h) = sum(j=0..h, y(t+j))
    - Lower Band_h = beta_h - z * SE(beta_h)
    - Upper Band_h = beta_h + z * SE(beta_h)
    - z = Phi_inv((1 + `confidence`) / 2)

    with $$h = 0$$, ..., H, H = `horizons` and p = `lags`. The cumulative response puts $$Y(t+h)$$ on the left instead
    of $$y(t+h)$$, the response of the level of a series given as changes (returns). The response
    at horizon h is $$beta_h$$, with SE the Newey-West standard error with $$h + 1$$ lags (without a
    small-sample correction) and $$Phi_inv$$ the standard normal quantile function.

    For more information, see the following paper:

    - Jordà, Ò. (2005). "Estimation and Inference of Impulse Responses by Local
    Projections." American Economic Review, 95(1), 161-182.

    Referenced against:
    - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        response (pd.Series): The series whose response is traced, in time order.
        shock (pd.Series): The shock, on the same dates.
        horizons (int, optional): The last horizon H, at least 0. Defaults to 10.
        lags (int, optional): The lags p of the series and the shock as controls, at least 0.
            Defaults to 1.
        cumulative (bool, optional): Whether to trace the cumulative response. Defaults to
            False.
        confidence (float, optional): The confidence level of the band. Defaults to 0.95.

    Returns:
        pd.DataFrame: The response, its standard error, the lower and upper band and the
        observations, a row per horizon.
    """
    data = pd.concat([response, shock], axis=1, join="inner").dropna()
    target = data.iloc[:, 0].to_numpy(dtype=float)
    impulse = data.iloc[:, 1].to_numpy(dtype=float)
    count = len(data)
    critical_value = stats.norm.ppf((1 + confidence) / 2)
    rows = {}

    for horizon in range(horizons + 1):
        # The dates t with p lags behind them and h periods ahead of them.
        dates = np.arange(lags, count - horizon)
        row = {
            "Response": np.nan,
            "Standard Error": np.nan,
            "Lower": np.nan,
            "Upper": np.nan,
            "Observations": len(dates),
        }

        if len(dates) > 2 * lags + 2 + horizon + 1:
            left = (
                np.array([target[t : t + horizon + 1].sum() for t in dates])
                if cumulative
                else target[dates + horizon]
            )
            design = np.column_stack(
                [np.ones(len(dates)), impulse[dates]]
                + [target[dates - lag] for lag in range(1, lags + 1)]
                + [impulse[dates - lag] for lag in range(1, lags + 1)]
            )
            fit = fit_least_squares(left, design, cov_type="HAC", lags=horizon + 1)
            beta, error = fit["coefficients"][1], fit["standard_errors"][1]
            row |= {
                "Response": float(beta),
                "Standard Error": float(error),
                "Lower": float(beta - critical_value * error),
                "Upper": float(beta + critical_value * error),
            }

        rows[horizon] = row

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Horizon")
