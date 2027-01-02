"""Value at Risk Model"""

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from financetoolkit.helpers import concat_periods, periods_to_rows
from financetoolkit.risk import risk_model
from financetoolkit.risk.helpers import as_float
from financetoolkit.risk.volatility import garch_model
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    validate_alpha,
    validate_window,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.statistics_model import (
    by_own_trading_days,
    has_variation,
)

logger = get_logger()

ALPHA_CONSTRAINT = 0.5

# Two levels when a 'within period' index nests days inside a period (2020Q1).
MULTI_PERIOD_INDEX_LEVELS = 2

# A Student-T fit has three parameters, so fewer observations cannot identify it.
MINIMUM_STUDENT_T_OBSERVATIONS = 3

# Floating point slack when comparing alpha with the GPD exceedance probability.
ALPHA_TOLERANCE = 1e-12

# The losses above the threshold a GPD fit needs: its shape and scale are unstable on a
# handful of points, so with fewer the EVT VaR and CVaR are NaN rather than a random value.
MINIMUM_NUMBER_OF_EXCEEDANCES = 10

# The asymptotic standard errors of the GPD fit (the inverse Fisher information) exist for xi > -0.5.
MINIMUM_GPD_STANDARD_ERROR_SHAPE = -0.5

# The values of theta * max(excess) the GPD profile likelihood is first searched on (theta = xi / beta):
# fine just above -1, where the support ends at the largest excess, and on both sides of 0, the
# exponential limit, up to 10,000 for a very heavy tail.
GPD_PROFILE_GRID = np.sort(
    np.concatenate(
        [
            -1 + np.logspace(-8, -1, 30),
            -np.logspace(-6, 0, 80, endpoint=False),
            np.logspace(-6, 4, 120),
        ]
    )
)

# The loss quantiles the Mean Excess Function is calculated at by default: 0.80, 0.81, ..., 0.99.
DEFAULT_MEAN_EXCESS_QUANTILES = np.round(np.arange(0.80, 0.995, 0.01), 2)

# The standard deviation of the spreads needs two of them (ddof=1).
MINIMUM_SPREAD_OBSERVATIONS = 2

# A GARCH fit needs a long sample: as rugarch's ugarchfit, at least 100 returns per fit.
MINIMUM_GARCH_OBSERVATIONS = 100

# Cache-friendly column/row tile sizes and mathematical constants for vectorized VaR/GPD solvers.
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_KERNEL_CHUNK_ROWS = 64
_EXPECTILE_CHUNK_COLS = 64
_GPD_COL_CHUNK = 64
_GPD_GRID_CHUNK = 32
_GPD_PARABOLIC_ROUNDS = 8
_GPD_GOLDEN_STEPS = 60
_INV_PHI = (np.sqrt(5.0) - 1.0) / 2.0
_GPD_REFINEMENT_TOL = 1e-12
_KERNEL_SOLVER_TOL = 1e-14
_KERNEL_MAX_ITER = 40
_HALF = 0.5
_QUARTER = 0.25
_PARABOLIC_DENOM_MIN = -1e-30
_MIN_KERNEL_OBS = risk_model.MINIMUM_QUANTILE_OBSERVATIONS
_MIN_EXPECTILE_OBS = _MIN_KERNEL_OBS

_GPD_FIT_INDEX = [
    "Threshold",
    "Exceedances",
    "Exceedance Probability",
    "Shape (xi)",
    "Scale (beta)",
    "Shape Standard Error",
    "Scale Standard Error",
]


@by_own_trading_days(rolling_only=True)
def get_var_historic(
    returns: pd.Series | pd.DataFrame, alpha: float, window: int | None = None
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the historical Value at Risk (VaR) of returns: the return that is only beaten
    on the downside in a fraction alpha of the observed periods, over the whole sample or
    within every rolling window.

    The formula is as follows:

    - VaR = Quantile(Return, alpha)

    Where the quantile interpolates linearly between observations.

    Shares similar logic:
    - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329
    - empyrical, value_at_risk: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2095
    - Riskfolio-Lib, VaR_Hist: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.VaR_Hist
    - skfolio, value_at_risk: https://skfolio.org/generated/skfolio.measures.value_at_risk.html

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        window (int | None, optional): The number of observations of a rolling window, at least 1. Defaults
            to None, which calculates the VaR over all returns (per period for a 'within
            period' index).

    Returns:
        pd.Series | pd.DataFrame: VaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.

    Notes:
    - The VaR is the alpha quantile of the returns with linear interpolation; Riskfolio-Lib and
      skfolio take an observed return instead and report the loss as a positive number.
    """
    validate_window("window", window, 1)
    if window is not None:
        # Linear interpolation, as np.percentile, in one pass instead of a call per window.
        return returns.rolling(window=window).quantile(alpha, interpolation="linear")

    return risk_model.get_quantile(returns, alpha)


def get_expectile(returns: np.ndarray, alpha: float) -> float:
    """
    The alpha expectile of a sample: the value e at which the asymmetrically weighted gains above it
    and losses below it balance, $$alpha * sum(max(r - e, 0)) = (1 - alpha) * sum(max(e - r, 0))$$.

    Args:
        returns (np.ndarray): The returns, without NaN.
        alpha (float): The tail probability, between 0 and 1.

    Returns:
        float: The expectile, NaN with fewer than two distinct returns.
    """
    if len(returns) < 2 or returns.min() == returns.max():  # noqa: PLR2004
        return np.nan

    # The balance falls from positive at the lowest return to negative at the highest, so it has one root.
    return brentq(
        lambda level: alpha * np.clip(returns - level, 0, None).sum()
        - (1 - alpha) * np.clip(level - returns, 0, None).sum(),
        returns.min(),
        returns.max(),
    )


def get_var_expectile(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the expectile Value at Risk of returns: the alpha expectile, the level below which the expected
    shortfall weighted by $$1 - alpha$$ balances the expected gain above it weighted by alpha.

    The formula is as follows:

    - VaR = e
    - alpha * E(max(Return - e, 0)) = (1 - alpha) * E(max(e - Return, 0))

    Where e is the expectile that solves the second line.

    Expectiles are the asymmetric least squares counterparts of quantiles (Newey and Powell, 1987). Unlike the
    quantile they take the size of the losses into account, not only how often they occur, and the expectile is
    the only risk measure that is both coherent and elicitable (Bellini, Klar, Müller and Rosazza Gianin, 2014;
    Ziegel, 2016), so forecasts of it can be compared with a scoring function. An expectile at a given alpha
    lies closer to the mean than the quantile at that alpha: for normal returns the 1% quantile matches about
    the 0.15% expectile.

    - Newey, W.K. and Powell, J.L. (1987). "Asymmetric Least Squares Estimation and Testing." Econometrica,
    55(4), 819-847.
    - Bellini, F., Klar, B., Müller, A. and Rosazza Gianin, E. (2014). "Generalized Quantiles as Risk
    Measures." Insurance: Mathematics and Economics, 54, 41-48.
    - Ziegel, J.F. (2016). "Coherence and Elicitability." Mathematical Finance, 26(4), 901-918.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or DataFrame of returns, or a 'within period' (period,
            date) MultiIndex for one value per period.
        alpha (float): The tail probability (e.g., 0.05).

    Returns:
        pd.Series | pd.DataFrame | float: The expectile as a float for a Series, per column for a DataFrame and
        per period and column for a within period index; NaN with fewer than two distinct returns.
    """
    if isinstance(returns, pd.Series):
        return get_expectile(returns.dropna().to_numpy(dtype=float), alpha)
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Expects pd.DataFrame or pd.Series, no other value.")

    if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = _expectiles_dataframe(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        result = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        ).T
        result.index.name = None

        return result

    return _expectiles_dataframe(returns, alpha)


def _expectiles_dataframe(returns: pd.DataFrame, alpha: float) -> pd.Series:
    """
    Exact vectorized piecewise-linear alpha-expectiles across all columns of a DataFrame.

    Sorting each L2-sized column block contiguously along time gives sorted observations
    and prefix sums. At each sorted observation, the asymmetric balance function is strictly
    decreasing, so counting the knots with positive balance yields the exact closed-form
    root between adjacent observations.
    """
    n_cols = len(returns.columns)
    if n_cols == 0:
        return pd.Series(dtype=float, index=returns.columns)
    n_rows = len(returns)
    if n_rows < _MIN_EXPECTILE_OBS:
        return pd.Series(np.nan, index=returns.columns, dtype=float)

    values = returns.to_numpy(dtype=float)
    out = np.full(n_cols, np.nan, dtype=np.float64)
    one_minus_2a = 1.0 - 2.0 * alpha

    for start in range(0, n_cols, _EXPECTILE_CHUNK_COLS):
        end = min(start + _EXPECTILE_CHUNK_COLS, n_cols)
        sorted_rows = np.sort(np.ascontiguousarray(values[:, start:end].T), axis=1)
        counts = np.sum(np.isfinite(sorted_rows), axis=1)
        valid = counts >= _MIN_EXPECTILE_OBS
        if not valid.any():
            continue

        sv = sorted_rows[valid]
        cv = counts[valid]
        row_idx = np.arange(sv.shape[0])
        non_const = sv[row_idx, cv - 1] > sv[:, 0]
        if not non_const.any():
            continue

        sv = sv[non_const]
        cv = cv[non_const]
        row_idx = np.arange(sv.shape[0])
        sv_clean = np.where(np.arange(sv.shape[1])[None, :] < cv[:, None], sv, 0.0)
        prefix = np.zeros((sv_clean.shape[0], sv_clean.shape[1] + 1), dtype=np.float64)
        np.cumsum(sv_clean, axis=1, out=prefix[:, 1:])
        total = prefix[row_idx, cv]
        ks = np.arange(sv_clean.shape[1], dtype=np.float64)[None, :]
        in_range = np.arange(sv_clean.shape[1])[None, :] < cv[:, None]
        balance = np.where(
            in_range,
            alpha * total[:, None]
            + one_minus_2a * prefix[:, :-1]
            - (ks + alpha * (cv[:, None] - 2.0 * ks)) * sv_clean,
            -np.inf,
        )
        k_star = np.sum(balance > 0.0, axis=1)
        p_star = prefix[row_idx, k_star]
        denom = k_star + alpha * (cv - 2 * k_star)
        roots = (alpha * total + one_minus_2a * p_star) / denom
        target_indices = np.flatnonzero(valid)[non_const] + start
        out[target_indices] = roots

    return pd.Series(out, index=returns.columns, dtype=float)


def get_var_gaussian(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the gaussian Value at Risk (VaR) of returns: the alpha quantile of a normal
    distribution with the mean and standard deviation of the returns.

    The formula is as follows:

    - VaR = mean + z_alpha * std

    Where `z_alpha` is the standard normal quantile at `alpha` and `std` is the sample
    standard deviation (with $$n - 1$$ in the denominator), the estimator every parametric VaR
    and CVaR in this module uses. See `get_var_cornish_fisher` for the version that corrects the
    quantile for the skewness and kurtosis of the returns.

    More material/resources:
     - "Finance Compact Plus" by Zimmerman; Part 1, page 130-131;
     - "Risk Management and Financial Institutions" by John C. Hull

    Shares similar logic:
    - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329
    - quantstats, value_at_risk: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2014

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns. A rolling
            window of them (`returns.rolling(window_size)`) works too and gives the VaR of
            every window, as the out-of-sample estimate of the risk module uses.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: VaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_var_gaussian(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    za = stats.norm.ppf(alpha, 0, 1)

    return returns.mean() + za * returns.std(ddof=1)


def get_kernel_bandwidth(samples: np.ndarray) -> np.ndarray:
    """
    Calculate the bandwidth of a Gaussian kernel density of every row of returns: how far
    each return is smoothed out, by Silverman's (1986) normal reference rule.

    The formula is as follows:

    - h = Std * (4 / (3 * n))^(1/5)

    Where Std is the sample standard deviation (with $$n - 1$$ in the denominator) and n the
    number of returns.

    Shares similar logic:
    - scipy, gaussian_kde: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html

    Args:
        samples (np.ndarray): The returns, one sample per row.

    Returns:
        np.ndarray: The bandwidth of every row.
    """
    return samples.std(axis=1, ddof=1) * (4 / (3 * samples.shape[1])) ** 0.2


def _var_kernel_solve_with_bw(
    samples: np.ndarray, bandwidth: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Solve the smoothed Gaussian kernel VaR equation for every row of `samples` using
    precomputed row `bandwidth` values in L2-resident chunks via safeguarded Newton-Raphson.
    """
    result = samples[:, 0].astype(float).copy()
    valid = np.flatnonzero(bandwidth > 0)
    if valid.size == 0:
        return result

    n_cols = samples.shape[1]
    z_alpha = float(ndtri(alpha))
    bw_scale = z_alpha / ((4.0 / (3.0 * n_cols)) ** 0.2)

    m_max = min(_KERNEL_CHUNK_ROWS, valid.size)
    z_buf = np.empty((m_max, n_cols), dtype=np.float64)
    e_buf = np.empty((m_max, n_cols), dtype=np.float64)
    q_buf = np.empty(m_max, dtype=np.float64)
    lo_buf = np.empty(m_max, dtype=np.float64)
    hi_buf = np.empty(m_max, dtype=np.float64)
    f_buf = np.empty(m_max, dtype=np.float64)
    df_buf = np.empty(m_max, dtype=np.float64)
    inv_h_buf = np.empty(m_max, dtype=np.float64)
    q_next_buf = np.empty(m_max, dtype=np.float64)
    neg_buf = np.empty(m_max, dtype=bool)
    pos_buf = np.empty(m_max, dtype=bool)

    # Batched safeguarded Newton-Raphson over scipy.special.ndtr in L2-resident chunks.
    for start in range(0, valid.size, _KERNEL_CHUNK_ROWS):
        idx = valid[start : start + _KERNEL_CHUNK_ROWS]
        m = len(idx)
        vals = samples[idx]
        h = bandwidth[idx]
        inv_h = inv_h_buf[:m]
        np.reciprocal(h, out=inv_h)

        lo = lo_buf[:m]
        hi = hi_buf[:m]
        np.min(vals, axis=1, out=lo)
        np.max(vals, axis=1, out=hi)
        mean_v = vals.mean(axis=1)

        q = q_buf[:m]
        np.multiply(h, bw_scale, out=q)
        np.add(q, mean_v, out=q)
        lo -= 10.0 * h
        hi += 10.0 * h
        np.clip(q, lo, hi, out=q)

        z = z_buf[:m]
        e = e_buf[:m]
        f = f_buf[:m]
        df = df_buf[:m]
        q_next = q_next_buf[:m]
        neg = neg_buf[:m]
        pos = pos_buf[:m]

        for _ in range(_KERNEL_MAX_ITER):
            np.subtract(q[:, None], vals, out=z)
            np.multiply(z, inv_h[:, None], out=z)
            ndtr(z, out=e)
            np.mean(e, axis=1, out=f)
            np.subtract(f, alpha, out=f)

            np.less(f, 0.0, out=neg)
            np.greater(f, 0.0, out=pos)
            np.copyto(lo, q, where=neg)
            np.copyto(hi, q, where=pos)

            np.multiply(z, z, out=e)
            np.multiply(e, -_HALF, out=e)
            np.exp(e, out=e)
            np.mean(e, axis=1, out=df)
            np.multiply(df, _INV_SQRT_2PI * inv_h, out=df)

            done = (np.abs(f) <= _KERNEL_SOLVER_TOL) | ((hi - lo) <= _KERNEL_SOLVER_TOL)
            if done.all():
                break

            np.divide(f, df, out=q_next)
            np.subtract(q, q_next, out=q_next)
            in_bracket = (q_next > lo) & (q_next < hi) & np.isfinite(q_next)
            mid = _HALF * (lo + hi)
            np.copyto(mid, q_next, where=in_bracket)
            np.copyto(q, mid, where=~done)

        result[idx] = q

    return result


def _var_kernel_samples_with_bw(
    samples: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return both kernel VaR and Silverman bandwidth for every row of `samples`."""
    bandwidth = get_kernel_bandwidth(samples)
    return _var_kernel_solve_with_bw(samples, bandwidth, alpha), bandwidth


def get_var_kernel_samples(samples: np.ndarray, alpha: float) -> np.ndarray:
    """
    Calculate the kernel Value at Risk of every row of returns without missing values: the
    alpha quantile of a smoothed (Gaussian kernel) density of the returns.

    The VaR is the root of the following, with h from `get_kernel_bandwidth`:

    - mean(Φ((VaR - Return_i) / h)) = alpha

    Referenced against:
    - scipy, gaussian_kde: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html

    Args:
        samples (np.ndarray): The returns, one sample per row.
        alpha (float): The tail probability, between 0 and 1.

    Returns:
        np.ndarray: The VaR of every row as a return, negative for a loss.
    """
    return _var_kernel_samples_with_bw(samples, alpha)[0]


def _var_kernel_ragged(
    samples: np.ndarray, counts: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Batched safeguarded Newton-Raphson kernel VaR for rows with variable valid lengths
    `counts` (rows in `samples` are NaN-padded beyond `counts[i]`, or all-NaN when
    `counts[i] == 0`). Returns NaN for rows with fewer than 2 valid observations or zero
    spread, and `samples[i, 0]` for constant non-empty rows.
    """
    n_rows, max_cols = samples.shape
    result = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0 or max_cols == 0:
        return result

    valid_mask = np.arange(max_cols)[None, :] < counts[:, None]
    safe_counts = np.where(counts > 0, counts, 1).astype(np.float64)
    vals_zero = np.where(valid_mask, samples, 0.0)
    means = vals_zero.sum(axis=1) / safe_counts
    diffs = np.where(valid_mask, samples - means[:, None], 0.0)
    variances = (diffs * diffs).sum(axis=1) / np.where(counts > 1, counts - 1, 1)
    stds = np.sqrt(np.maximum(variances, 0.0))

    row_min = np.where(valid_mask, samples, np.inf).min(axis=1)
    row_max = np.where(valid_mask, samples, -np.inf).max(axis=1)
    constant = (counts >= _MIN_KERNEL_OBS) & (row_max == row_min)
    result[constant] = row_min[constant]

    active_rows = np.flatnonzero((counts >= _MIN_KERNEL_OBS) & (stds > 0.0))
    if active_rows.size == 0:
        return result

    bw_factor = (4.0 / (3.0 * safe_counts)) ** 0.2
    bandwidth = stds * bw_factor
    z_alpha = float(ndtri(alpha))

    m_max = min(_KERNEL_CHUNK_ROWS, active_rows.size)
    z_buf = np.empty((m_max, max_cols), dtype=np.float64)
    e_buf = np.empty((m_max, max_cols), dtype=np.float64)
    q_buf = np.empty(m_max, dtype=np.float64)
    lo_buf = np.empty(m_max, dtype=np.float64)
    hi_buf = np.empty(m_max, dtype=np.float64)
    f_buf = np.empty(m_max, dtype=np.float64)
    df_buf = np.empty(m_max, dtype=np.float64)
    inv_h_buf = np.empty(m_max, dtype=np.float64)
    q_next_buf = np.empty(m_max, dtype=np.float64)
    neg_buf = np.empty(m_max, dtype=bool)
    pos_buf = np.empty(m_max, dtype=bool)
    pad_mask_buf = np.empty((m_max, max_cols), dtype=bool)

    for start in range(0, active_rows.size, _KERNEL_CHUNK_ROWS):
        idx = active_rows[start : start + _KERNEL_CHUNK_ROWS]
        m = len(idx)
        vals = np.where(valid_mask[idx], samples[idx], 0.0)
        pmask = pad_mask_buf[:m]
        np.logical_not(valid_mask[idx], out=pmask)
        cnt_f = safe_counts[idx]
        h = bandwidth[idx]
        inv_h = inv_h_buf[:m]
        np.reciprocal(h, out=inv_h)

        lo = lo_buf[:m]
        hi = hi_buf[:m]
        np.copyto(lo, row_min[idx])
        np.copyto(hi, row_max[idx])
        q = q_buf[:m]
        np.multiply(h, z_alpha / bw_factor[idx], out=q)
        np.add(q, means[idx], out=q)
        lo -= 10.0 * h
        hi += 10.0 * h
        np.clip(q, lo, hi, out=q)

        z = z_buf[:m]
        e = e_buf[:m]
        f = f_buf[:m]
        df = df_buf[:m]
        q_next = q_next_buf[:m]
        neg = neg_buf[:m]
        pos = pos_buf[:m]

        for _ in range(_KERNEL_MAX_ITER):
            np.subtract(q[:, None], vals, out=z)
            np.multiply(z, inv_h[:, None], out=z)
            ndtr(z, out=e)
            np.putmask(e, pmask, 0.0)
            np.sum(e, axis=1, out=f)
            np.divide(f, cnt_f, out=f)
            np.subtract(f, alpha, out=f)

            np.less(f, 0.0, out=neg)
            np.greater(f, 0.0, out=pos)
            np.copyto(lo, q, where=neg)
            np.copyto(hi, q, where=pos)

            np.multiply(z, z, out=e)
            np.multiply(e, -_HALF, out=e)
            np.exp(e, out=e)
            np.putmask(e, pmask, 0.0)
            np.sum(e, axis=1, out=df)
            np.multiply(df, _INV_SQRT_2PI * inv_h / cnt_f, out=df)

            done = (np.abs(f) <= _KERNEL_SOLVER_TOL) | ((hi - lo) <= _KERNEL_SOLVER_TOL)
            if done.all():
                break

            np.divide(f, df, out=q_next)
            np.subtract(q, q_next, out=q_next)
            in_bracket = (q_next > lo) & (q_next < hi) & np.isfinite(q_next)
            mid = _HALF * (lo + hi)
            np.copyto(mid, q_next, where=in_bracket)
            np.copyto(q, mid, where=~done)

        result[idx] = q

    return result


def _pack_period_observations(
    returns: pd.DataFrame,
) -> tuple[list, np.ndarray, np.ndarray]:
    """
    Pack a (period, date) MultiIndex DataFrame into a 2D array of valid observations per
    period and column (NaN-padded to the longest cell) together with the valid counts.
    """
    vals = returns.to_numpy(dtype=float)
    n_cols = vals.shape[1]
    period_codes, period_uniques = pd.factorize(
        returns.index.get_level_values(0), sort=False
    )
    n_periods = len(period_uniques)
    order = np.argsort(period_codes, kind="mergesort")
    sorted_codes = period_codes[order]
    p_starts = np.searchsorted(sorted_codes, np.arange(n_periods), side="left")
    p_ends = np.searchsorted(sorted_codes, np.arange(n_periods), side="right")

    total_cells = n_periods * n_cols
    cell_counts = np.zeros(total_cells, dtype=np.int64)
    vals_ordered = vals[order]
    max_len = 0
    for p_idx in range(n_periods):
        s_row = int(p_starts[p_idx])
        e_row = int(p_ends[p_idx])
        if s_row == e_row or n_cols == 0:
            continue
        col_cnts = np.sum(~np.isnan(vals_ordered[s_row:e_row]), axis=0)
        cell_counts[p_idx * n_cols : (p_idx + 1) * n_cols] = col_cnts
        max_len = max(max_len, int(col_cnts.max()))

    packed = np.full((total_cells, max_len), np.nan, dtype=np.float64)
    if max_len > 0:
        for p_idx in range(n_periods):
            s_row = int(p_starts[p_idx])
            e_row = int(p_ends[p_idx])
            if s_row == e_row or n_cols == 0:
                continue
            sub = vals_ordered[s_row:e_row]
            base = p_idx * n_cols
            cnts = cell_counts[base : base + n_cols]
            for col in range(n_cols):
                c = int(cnts[col])
                if c == 0:
                    continue
                col_vals = sub[:, col]
                packed[base + col, :c] = col_vals[~np.isnan(col_vals)]

    return list(period_uniques), packed, cell_counts


def _unpack_period_series(
    flat_vals: np.ndarray, n_periods: int, columns: pd.Index, periods: list
) -> pd.DataFrame:
    """Reshape flat period-by-column values back into a DataFrame indexed by period."""
    mat = flat_vals.reshape(n_periods, len(columns))
    return pd.DataFrame(mat, index=pd.Index(periods), columns=columns)


def get_var_kernel(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the kernel Value at Risk (VaR) of returns: the alpha quantile of a smoothed
    estimate of the return distribution, a less jumpy version of the historical VaR.

    The distribution is a Gaussian kernel density estimate with Silverman's bandwidth
    (Gourieroux, Laurent and Scaillet 2000).

    The formula is as follows:

    - mean(Phi((VaR - Return_i) / h)) = alpha
    - h = Std * (4 / (3 * n))^(1 / 5)

    Where the VaR solves the first line and $$Phi$$ is the standard normal distribution.

    For more information see:

    - Gourieroux, C., Laurent, J.P. and Scaillet, O. (2000). "Sensitivity Analysis of Values
    at Risk." Journal of Empirical Finance, 7(3-4), 225-245.
    - Silverman, B.W. (1986). "Density Estimation for Statistics and Data Analysis." Chapman
    and Hall.

    Referenced against:
    - scipy, gaussian_kde: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html

    Shares similar logic:
    - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329

    Args:
        returns (pd.Series | pd.DataFrame): A Series or DataFrame of returns, optionally with
            a (period, date) index.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame | float: The VaR as a return, negative for a loss.
    """
    validate_alpha(alpha)

    if isinstance(returns, pd.DataFrame):
        if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
            periods, packed, cell_counts = _pack_period_observations(returns)
            flat = _var_kernel_ragged(packed, cell_counts, alpha)
            return _unpack_period_series(flat, len(periods), returns.columns, periods)

        n_cols = returns.shape[1]
        out = np.full(n_cols, np.nan, dtype=np.float64)
        if n_cols > 0:
            vals = returns.to_numpy(dtype=float)
            n_rows = vals.shape[0]
            if n_rows >= _MIN_KERNEL_OBS:
                valid_mask = ~np.isnan(vals)
                counts = valid_mask.sum(axis=0)
                complete = np.flatnonzero(counts == n_rows)
                bw_factor = (4.0 / (3.0 * n_rows)) ** 0.2
                for start in range(0, complete.size, _KERNEL_CHUNK_ROWS):
                    idx = complete[start : start + _KERNEL_CHUNK_ROWS]
                    blk = np.ascontiguousarray(vals[:, idx].T)
                    bw = blk.std(axis=1, ddof=1) * bw_factor
                    out[idx] = _var_kernel_solve_with_bw(blk, bw, alpha)
                for col in np.flatnonzero(
                    (counts >= _MIN_KERNEL_OBS) & (counts < n_rows)
                ):
                    col_vals = vals[valid_mask[:, col], col][None, :]
                    out[col] = get_var_kernel_samples(col_vals, alpha)[0]
        return pd.Series(out, index=returns.columns)

    values = returns.dropna().to_numpy(dtype=float)
    if len(values) < _MIN_KERNEL_OBS:
        return np.nan
    return float(get_var_kernel_samples(values[None, :], alpha)[0])


def get_gpd_profile_log_likelihood(
    excesses: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """
    Calculate the profile log-likelihood of a Generalized Pareto Distribution (GPD): the highest
    log-likelihood of the excesses for each value of $$theta = xi / beta$$.

    For a fixed theta the likelihood equations of the GPD solve in closed form (Davison and Smith
    1990, Grimshaw 1993), which reduces the two-parameter Maximum Likelihood fit to a search over
    theta alone:

    - xi(theta) = (1 / n) * Σ ln(1 + theta * y_i)
    - beta(theta) = xi(theta) / theta
    - l(theta) = -n * ln(beta(theta)) - n * (1 + xi(theta))

    Where $$y_i$$ are the n excesses over the threshold. Theta lies above $$-1 / max(y_i)$$, where every
    $$1 + theta * y_i$$ is positive; a theta with $$xi(theta) <= -1$$ gets a log-likelihood of minus infinity,
    since the likelihood is unbounded there (the GPD then has no Maximum Likelihood estimate).

    For more information about the method, see the following papers:

    - Davison, A.C. and Smith, R.L. (1990). "Models for Exceedances over High Thresholds." Journal of
    the Royal Statistical Society, Series B, 52(3), 393-442.
    - Grimshaw, S.D. (1993). "Computing Maximum Likelihood Estimates for the Generalized Pareto
    Distribution." Technometrics, 35(2), 185-191.

    Args:
        excesses (np.ndarray): The losses above the threshold minus the threshold, all positive.
        theta (np.ndarray): The values of theta = xi / beta, each above -1 / max(excesses) and not 0.

    Returns:
        np.ndarray: The profile log-likelihood for each theta.

    As an example:

    ```python
    import numpy as np
    from financetoolkit.risk.value_at_risk import var_model

    excesses = np.array([0.002, 0.004, 0.005, 0.009, 0.012, 0.015, 0.021, 0.03, 0.041, 0.07])

    print(var_model.get_gpd_profile_log_likelihood(excesses, np.array([-5.0, 10.0, 30.0])).round(4))
    ```

    Which returns:

    ```
    [28.6818 28.5434 28.1741]
    ```
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    number_of_excesses = len(excesses)

    shape = np.log1p(np.outer(theta, excesses)).mean(axis=1)
    scale = shape / theta

    with np.errstate(invalid="ignore", divide="ignore"):
        log_likelihood = -number_of_excesses * np.log(scale) - number_of_excesses * (
            1 + shape
        )

    return np.where((shape > -1) & (scale > 0), log_likelihood, -np.inf)


def fit_generalized_pareto(excesses: np.ndarray | pd.Series) -> tuple[float, float]:
    """
    Fit a Generalized Pareto Distribution (GPD) to excesses over a threshold by Maximum Likelihood:
    the shape $$xi$$ and scale beta of the tail.

    The fit maximizes the profile log-likelihood of `get_gpd_profile_log_likelihood` over theta =
    xi / beta: first on a grid of theta * max(excesses) from just above -1 to 10,000 (fine near -1 and
    near 0), then with a bounded Brent search between the grid points around the best one. The
    exponential distribution ($$xi = 0$$) is the limit as theta goes to 0, which the grid approaches
    from both sides. The log-density of the GPD is:

    - ln f(y) = -ln(beta) - (1 + 1 / xi) * ln(1 + xi * y / beta) for xi ≠ 0
    - ln f(y) = -ln(beta) - y / beta for xi = 0

    For more information about the method, see the following papers:

    - Davison, A.C. and Smith, R.L. (1990). "Models for Exceedances over High Thresholds." Journal of
    the Royal Statistical Society, Series B, 52(3), 393-442.
    - Grimshaw, S.D. (1993). "Computing Maximum Likelihood Estimates for the Generalized Pareto
    Distribution." Technometrics, 35(2), 185-191.

    Referenced against:
    - scipy, genpareto: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html

    Args:
        excesses (np.ndarray | pd.Series): The losses above the threshold minus the threshold, all
        positive.

    Returns:
        tuple[float, float]: The fitted shape (xi) and scale (beta).

    Notes:
    - scipy's genpareto.fit with the location fixed at 0 maximizes the same likelihood with a
    Nelder-Mead search; its estimates agree to about four significant digits and its log-likelihood
    is never higher.

    As an example:

    ```python
    import numpy as np
    from financetoolkit.risk.value_at_risk import var_model

    excesses = np.array([0.002, 0.004, 0.005, 0.009, 0.012, 0.015, 0.021, 0.03, 0.041, 0.07])

    shape, scale = var_model.fit_generalized_pareto(excesses)
    print(round(shape, 4), round(scale, 4))
    ```

    Which returns:

    ```
    -0.0628 0.0222
    ```
    """
    excesses = np.asarray(excesses, dtype=float)
    theta_grid = GPD_PROFILE_GRID / excesses.max()
    log_likelihood = get_gpd_profile_log_likelihood(excesses, theta_grid)

    best = int(np.argmax(log_likelihood))
    refined = optimize.minimize_scalar(
        lambda theta: -get_gpd_profile_log_likelihood(excesses, theta)[0],
        bounds=(
            theta_grid[max(best - 1, 0)],
            theta_grid[min(best + 1, len(theta_grid) - 1)],
        ),
        method="bounded",
        options={"xatol": 1e-12 / excesses.max()},
    )
    theta = refined.x if -refined.fun >= log_likelihood[best] else theta_grid[best]

    shape = float(np.mean(np.log1p(theta * excesses)))

    return shape, shape / theta


def get_generalized_pareto_fit(
    returns: pd.Series | pd.DataFrame,
    threshold_percentile: float = 0.90,
    threshold: float | None = None,
) -> pd.Series | pd.DataFrame:
    """
    Fit a Generalized Pareto Distribution (GPD) to the losses above a threshold (Peak-over-Threshold):
    the shape and scale of the extreme losses with their standard errors.

    By the Pickands-Balkema-de Haan theorem, the losses above a high threshold u follow a GPD for a wide
    class of distributions. The shape $$xi$$ says how heavy the tail is: $$xi > 0$$ is a power-law tail (as
    Student-t returns, with tail index $$1 / xi$$), $$xi = 0$$ an exponential tail (as normal returns) and
    $$xi < 0$$ a tail with a finite end point. The fit is the base of the Extreme Value Theory VaR and
    Expected Shortfall (`get_var_evt`, `cvar_model.get_cvar_evt`).

    The formula is as follows:

    - Loss_i = -Return_i
    - y_i = Loss_i - u
    - ln(f(y)) = -ln(beta) - (1 + 1 / xi) * ln(1 + xi * y / beta)
    - Shape Standard Error = (1 + xi) / sqrt(N_u)
    - Scale Standard Error = beta * sqrt(2 * (1 + xi) / N_u)
    - Exceedance Probability = N_u / n

    Where $$y_i$$ are the excesses of every $$Loss_i > u$$, the shape $$xi$$ and the scale beta maximize the sum of
    $$ln(f(y_i))$$, u is the `threshold_percentile` percentile of the losses (linear interpolation) or the given
    `threshold`, $$N_u$$ the number of losses above u and n the number of losses. The standard errors are
    the asymptotic ones of the Maximum Likelihood estimator (the inverse Fisher information), which hold
    for $$xi > -0.5$$; below that they are NaN.

    For more information about the method, see the following sources:

    - Smith, R.L. (1987). "Estimating Tails of Probability Distributions." The Annals of Statistics,
    15(3), 1174-1207.
    - McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for Heteroscedastic
    Financial Time Series: An Extreme Value Approach." Journal of Empirical Finance, 7(3-4), 271-300.
    - McNeil, A.J., Frey, R. and Embrechts, P. (2015). "Quantitative Risk Management: Concepts,
    Techniques and Tools." Revised Edition, Princeton University Press, Section 5.2.

    Referenced against:
    - scipy, genpareto: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.genpareto.html

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        threshold_percentile (float, optional): The percentile of losses above which the GPD is fitted
        (e.g. 0.90 fits the GPD on the worst 10% of losses). Defaults to 0.90.
        threshold (float | None, optional): A loss threshold as a positive decimal (0.03 fits the GPD to
        the losses beyond 3%), which replaces `threshold_percentile`. Defaults to None.

    Returns:
        pd.Series | pd.DataFrame: The threshold, the number of exceedances, the exceedance probability,
        the shape, the scale and their standard errors, as a pd.Series if returns is a pd.Series,
        otherwise as a pd.DataFrame with one column per asset. The shape, scale and standard errors are
        NaN with fewer than 10 exceedances (MINIMUM_NUMBER_OF_EXCEEDANCES).

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.risk.value_at_risk import var_model

    returns = pd.Series(np.random.default_rng(1).standard_t(4, 1000) * 0.01)

    print(var_model.get_generalized_pareto_fit(returns).round(4))
    ```

    Which returns:

    ```
    Threshold                   0.0155
    Exceedances               100.0000
    Exceedance Probability      0.1000
    Shape (xi)                  0.3109
    Scale (beta)                0.0064
    Shape Standard Error        0.1311
    Scale Standard Error        0.0010
    dtype: float64
    ```
    """
    if isinstance(returns, pd.DataFrame):
        return _fit_gpd_dataframe(returns, threshold_percentile, threshold)

    losses = -returns.dropna()

    shape = scale = shape_error = scale_error = np.nan
    column_threshold = np.nan
    number_of_exceedances = 0

    # A ticker without observations (e.g. a period before the listing) has no tail to fit.
    if not losses.empty:
        column_threshold = (
            threshold
            if threshold is not None
            else np.percentile(losses, threshold_percentile * 100)
        )
        excesses = losses[losses > column_threshold] - column_threshold
        number_of_exceedances = len(excesses)

        if number_of_exceedances >= MINIMUM_NUMBER_OF_EXCEEDANCES:
            shape, scale = fit_generalized_pareto(excesses)

            # The inverse Fisher information of the GPD (Smith 1987) exists for xi > -0.5.
            if shape > MINIMUM_GPD_STANDARD_ERROR_SHAPE:
                shape_error = (1 + shape) / np.sqrt(number_of_exceedances)
                scale_error = scale * np.sqrt(2 * (1 + shape) / number_of_exceedances)

    return pd.Series(
        {
            "Threshold": column_threshold,
            "Exceedances": number_of_exceedances,
            "Exceedance Probability": (
                number_of_exceedances / len(losses) if len(losses) else np.nan
            ),
            "Shape (xi)": shape,
            "Scale (beta)": scale,
            "Shape Standard Error": shape_error,
            "Scale Standard Error": scale_error,
        },
        name=returns.name,
    )


def _fit_gpd_block(
    u_sub: np.ndarray,
    nu_sub: np.ndarray,
    max_exc_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Batched profile-likelihood GPD MLE across normalized excesses `u_sub = y / max(y)`
    (zero-padded beyond each column's true exceedance count `nu_sub`): evaluates
    `GPD_PROFILE_GRID` in L2-resident tiles, then refines each column's bracket with
    safeguarded 3-point parabolic zoom and exact golden-section fallback to 1e-12.
    """
    n_fit = u_sub.shape[0]
    grid = GPD_PROFILE_GRID
    n_grid = len(grid)
    nu_f = nu_sub.astype(np.float64)

    ll_c = np.empty((n_fit, n_grid), dtype=np.float64)
    for gs in range(0, n_grid, _GPD_GRID_CHUNK):
        ge = min(gs + _GPD_GRID_CHUNK, n_grid)
        tg = grid[gs:ge]
        shape_g = (
            np.log1p(tg[:, None, None] * u_sub[None, :, :]).sum(axis=2) / nu_f[None, :]
        )
        scale_g = shape_g / tg[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            ll_g = np.where(
                (shape_g > -1.0) & (scale_g > 0.0),
                -np.log(scale_g) - (1.0 + shape_g),
                -np.inf,
            )
        ll_c[:, gs:ge] = ll_g.T

    def eval_ll(t_vec: np.ndarray, mat: np.ndarray, nu: np.ndarray) -> np.ndarray:
        sh = np.log1p(t_vec[:, None] * mat).sum(axis=1) / nu
        sc = sh / t_vec
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(
                (sh > -1.0) & (sc > 0.0),
                -np.log(sc) - (1.0 + sh),
                -np.inf,
            )

    best_idx = np.argmax(ll_c, axis=1)
    row_ar = np.arange(n_fit)
    best_t = grid[best_idx]
    best_ll = ll_c[row_ar, best_idx]
    a = grid[np.maximum(best_idx - 1, 0)]
    b = grid[np.minimum(best_idx + 1, n_grid - 1)]
    h = b - a

    for _ in range(_GPD_PARABOLIC_ROUNDS):
        if np.max(h) <= _GPD_REFINEMENT_TOL:
            break
        mid = _HALF * (a + b)
        fa = eval_ll(a, u_sub, nu_f)
        fm = eval_ll(mid, u_sub, nu_f)
        fb = eval_ll(b, u_sub, nu_f)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = fb - 2.0 * fm + fa
            v = mid - _QUARTER * h * (fb - fa) / denom
        valid_v = (denom < _PARABOLIC_DENOM_MIN) & np.isfinite(v) & (v > a) & (v < b)
        v_safe = np.where(valid_v, v, mid)
        fv = np.where(valid_v, eval_ll(v_safe, u_sub, nu_f), fm)
        use_v = fv > fm
        cand_t = np.where(use_v, v_safe, mid)
        cand_ll = np.where(use_v, fv, fm)
        imp = cand_ll > best_ll
        best_t = np.where(imp, cand_t, best_t)
        best_ll = np.where(imp, cand_ll, best_ll)
        # Unimodal parabolic bracket update: if v is valid, narrow to [mid, b] (v > mid, fv >= fm),
        # [a, v] (v > mid, fv < fm), [a, mid] (v < mid, fv >= fm), or [v, b] (v < mid, fv < fm).
        v_right = v > mid
        v_wins = fv >= fm
        par_a = np.where(
            v_right,
            np.where(v_wins, mid, a),
            np.where(v_wins, a, v),
        )
        par_b = np.where(
            v_right,
            np.where(v_wins, b, v),
            np.where(v_wins, mid, b),
        )
        a_infeas = ~np.isfinite(fa)
        b_infeas = ~np.isfinite(fb)
        fb_wins = (fb >= fm) & (fb >= fa)
        fa_wins = (fa >= fm) & (fa >= fb)
        fb_a = np.where(
            a_infeas,
            np.where(fb_wins, mid, a),
            np.where(fa_wins, a, np.where(fb_wins, mid, a + _QUARTER * h)),
        )
        fb_b = np.where(
            a_infeas,
            np.where(fb_wins, b, mid),
            np.where(
                b_infeas,
                np.where(fa_wins, mid, b),
                np.where(fa_wins, mid, np.where(fb_wins, b, b - _QUARTER * h)),
            ),
        )
        a = np.where(valid_v, par_a, fb_a)
        b = np.where(valid_v, par_b, fb_b)
        h = b - a

    active = np.flatnonzero(h > _GPD_REFINEMENT_TOL)
    if active.size > 0:
        u_act = u_sub[active]
        nu_act = nu_f[active]
        aa = a[active].copy()
        bb = b[active].copy()
        fa_act = eval_ll(aa, u_act, nu_act)
        fb_act = eval_ll(bb, u_act, nu_act)
        hh = bb - aa
        cc = aa + (1.0 - _INV_PHI) * hh
        dd = aa + _INV_PHI * hh
        fcc = eval_ll(cc, u_act, nu_act)
        fdd = eval_ll(dd, u_act, nu_act)
        for _ in range(_GPD_GOLDEN_STEPS):
            if np.max(hh) <= _GPD_REFINEMENT_TOL:
                break
            # When both interior points are -inf (infeasible), step toward the feasible endpoint.
            left = np.where(
                fcc == fdd,
                np.isfinite(fa_act) & ~np.isfinite(fb_act),
                fcc > fdd,
            )
            bb_n = np.where(left, dd, bb)
            aa_n = np.where(left, aa, cc)
            fb_act = np.where(left, fdd, fb_act)
            fa_act = np.where(left, fa_act, fcc)
            cc_n = np.where(left, aa_n + (1.0 - _INV_PHI) * (bb_n - aa_n), dd)
            dd_n = np.where(left, cc, aa_n + _INV_PHI * (bb_n - aa_n))
            ex_x = np.where(left, cc_n, dd_n)
            ex_f = eval_ll(ex_x, u_act, nu_act)
            fcc_n = np.where(left, ex_f, fdd)
            fdd_n = np.where(left, fcc, ex_f)
            aa, bb, cc, dd, fcc, fdd = aa_n, bb_n, cc_n, dd_n, fcc_n, fdd_n
            hh = bb - aa
        t_g = np.where(fcc >= fdd, cc, dd)
        f_g = np.maximum(fcc, fdd)
        imp = f_g > best_ll[active]
        best_t[active] = np.where(imp, t_g, best_t[active])

    sh_final = np.log1p(best_t[:, None] * u_sub).sum(axis=1) / nu_f
    sc_final = sh_final / best_t * max_exc_sub
    return sh_final, sc_final


def _fit_gpd_dataframe(
    returns: pd.DataFrame,
    threshold_percentile: float = 0.90,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Vectorized batched Peak-over-Threshold GPD fit across all columns of a DataFrame."""
    n_cols = len(returns.columns)
    if n_cols == 0:
        return pd.DataFrame(
            np.nan,
            index=_GPD_FIT_INDEX,
            columns=returns.columns,
            dtype=np.float64,
        )

    vals = returns.to_numpy(dtype=float)
    n_rows = vals.shape[0]
    losses = -vals
    counts = np.sum(np.isfinite(losses), axis=0)

    u = np.full(n_cols, np.nan, dtype=np.float64)
    n_exc = np.zeros(n_cols, dtype=np.int64)
    exc_prob = np.full(n_cols, np.nan, dtype=np.float64)
    shapes = np.full(n_cols, np.nan, dtype=np.float64)
    scales = np.full(n_cols, np.nan, dtype=np.float64)
    shape_err = np.full(n_cols, np.nan, dtype=np.float64)
    scale_err = np.full(n_cols, np.nan, dtype=np.float64)

    for cs in range(0, n_cols, _GPD_COL_CHUNK):
        ce = min(cs + _GPD_COL_CHUNK, n_cols)
        blk = np.ascontiguousarray(losses[:, cs:ce].T)
        b_size = ce - cs
        cb = counts[cs:ce]
        if not (cb > 0).any():
            continue

        fit_local_parts: list[np.ndarray] = []
        u_sub_parts: list[np.ndarray] = []
        nu_fit_parts: list[np.ndarray] = []
        m_max_parts: list[np.ndarray] = []

        if threshold is None and n_rows > 0:
            complete = np.flatnonzero(cb == n_rows)
            incomplete = np.flatnonzero((cb > 0) & (cb < n_rows))
            if complete.size == b_size:
                complete = None
        else:
            complete = np.empty(0, dtype=np.int64)
            incomplete = np.flatnonzero(cb > 0)

        if threshold is None and n_rows > 0 and (complete is None or complete.size > 0):
            sub_blk = blk if complete is None else blk[complete]
            pos = threshold_percentile * (n_rows - 1)
            lo = int(np.floor(pos))
            hi = int(np.ceil(pos))
            sub_blk.partition(lo, axis=1)
            if lo == hi:
                ub = sub_blk[:, lo].copy()
            else:
                v_lo = sub_blk[:, lo]
                v_hi = sub_blk[:, lo + 1 :].min(axis=1)
                t = pos - lo
                diff = v_hi - v_lo
                ub = np.where(t < _HALF, v_lo + t * diff, v_hi - (1.0 - t) * diff)
            tail_blk = sub_blk[:, lo + 1 :]
            mask_ex = tail_blk > ub[:, None]
            kb = mask_ex.sum(axis=1)
            target_idx = np.arange(b_size) if complete is None else complete
            u[cs + target_idx] = ub
            n_exc[cs + target_idx] = kb
            exc_prob[cs + target_idx] = kb / n_rows

            fit_local = np.flatnonzero(kb >= MINIMUM_NUMBER_OF_EXCEEDANCES)
            if fit_local.size > 0:
                ex_sub = tail_blk[fit_local]
                m_sub = mask_ex[fit_local]
                ex_only = np.where(m_sub, ex_sub - ub[fit_local, None], 0.0)
                m_max = ex_only.max(axis=1)
                u_sub_c = ex_only / m_max[:, None]
                fit_local_parts.append(target_idx[fit_local])
                u_sub_parts.append(u_sub_c)
                nu_fit_parts.append(kb[fit_local])
                m_max_parts.append(m_max)

        if incomplete.size > 0:
            ex_list = []
            inc_fit_list = []
            max_list = []
            for off in incomplete:
                raw = blk[off]
                col = raw[np.isfinite(raw)]
                c = col.size
                if threshold is not None:
                    uj = float(threshold)
                else:
                    pos = threshold_percentile * (c - 1)
                    lo = int(np.floor(pos))
                    hi = int(np.ceil(pos))
                    pcol = col.copy()
                    pcol.partition(lo)
                    if lo == hi:
                        uj = float(pcol[lo])
                    else:
                        v_lo = float(pcol[lo])
                        v_hi = float(pcol[lo + 1 :].min())
                        t = pos - lo
                        diff = v_hi - v_lo
                        uj = v_lo + t * diff if t < _HALF else v_hi - (1.0 - t) * diff
                ex = col[col > uj] - uj
                k = len(ex)
                u[cs + off] = uj
                n_exc[cs + off] = k
                exc_prob[cs + off] = k / c
                if k >= MINIMUM_NUMBER_OF_EXCEEDANCES:
                    ex_list.append(ex)
                    inc_fit_list.append(int(off))
                    max_list.append(float(ex.max()))
            if inc_fit_list:
                inc_fit_arr = np.asarray(inc_fit_list, dtype=np.int64)
                inc_m_max = np.asarray(max_list, dtype=np.float64)
                inc_nu = np.asarray([len(e) for e in ex_list], dtype=np.int64)
                max_nu = int(inc_nu.max())
                u_sub_i = np.zeros((inc_fit_arr.size, max_nu), dtype=np.float64)
                for i, ex in enumerate(ex_list):
                    u_sub_i[i, : len(ex)] = ex / inc_m_max[i]
                fit_local_parts.append(inc_fit_arr)
                u_sub_parts.append(u_sub_i)
                nu_fit_parts.append(inc_nu)
                m_max_parts.append(inc_m_max)

        if not fit_local_parts:
            continue

        fit_local = np.concatenate(fit_local_parts)
        nu_fit = np.concatenate(nu_fit_parts)
        m_max_all = np.concatenate(m_max_parts)
        max_nu_all = max(p.shape[1] for p in u_sub_parts)
        if all(p.shape[1] == max_nu_all for p in u_sub_parts):
            u_sub_all = np.vstack(u_sub_parts)
        else:
            u_sub_all = np.zeros((fit_local.size, max_nu_all), dtype=np.float64)
            row_off = 0
            for part in u_sub_parts:
                u_sub_all[row_off : row_off + part.shape[0], : part.shape[1]] = part
                row_off += part.shape[0]

        sh_b, sc_b = _fit_gpd_block(u_sub_all, nu_fit, m_max_all)
        valid_se = sh_b > MINIMUM_GPD_STANDARD_ERROR_SHAPE
        shapes[cs + fit_local] = sh_b
        scales[cs + fit_local] = sc_b
        shape_err[cs + fit_local] = np.where(
            valid_se, (1.0 + sh_b) / np.sqrt(nu_fit), np.nan
        )
        scale_err[cs + fit_local] = np.where(
            valid_se, sc_b * np.sqrt(2.0 * (1.0 + sh_b) / nu_fit), np.nan
        )

    return pd.DataFrame(
        {
            "Threshold": u,
            "Exceedances": n_exc.astype(np.float64),
            "Exceedance Probability": exc_prob,
            "Shape (xi)": shapes,
            "Scale (beta)": scales,
            "Shape Standard Error": shape_err,
            "Scale Standard Error": scale_err,
        },
        index=returns.columns,
        columns=_GPD_FIT_INDEX,
    ).T


def fit_gpd_tail(
    returns: pd.DataFrame, threshold_percentile: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a Generalized Pareto Distribution (GPD) to the losses of each column of `returns`
    that exceed a threshold: the shape and scale of the extreme losses (Peak-over-Threshold).

    This is the shared fitting routine behind both `get_var_evt` (below) and
    `cvar_model.get_cvar_evt`, since both need the same shape, scale and threshold
    parameters of the fitted GPD tail; the fit itself is `get_generalized_pareto_fit`.

    Args:
        returns (pd.DataFrame): A Dataframe of returns, one column per asset.
        threshold_percentile (float): The percentile of losses above which the GPD is
        fitted (e.g. 0.90 fits the GPD on the worst 10% of losses).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The fitted shape (xi), scale
        (sigma), threshold (u) and exceedance probability, one value per column of `returns`,
        in the same order as `returns.columns`. The GPD fit needs at least 10 losses above
        the threshold (MINIMUM_NUMBER_OF_EXCEEDANCES), so about 100 returns at the default
        threshold percentile of 0.90; with fewer (e.g. a short sub-period) NaN is returned
        for the shape, scale and exceedance probability of that column, see
        `warn_too_few_exceedances`.
    """
    fit = get_generalized_pareto_fit(returns, threshold_percentile)
    shape = fit.loc["Shape (xi)"].to_numpy(dtype=float)

    return (
        shape,
        fit.loc["Scale (beta)"].to_numpy(dtype=float),
        fit.loc["Threshold"].to_numpy(dtype=float),
        np.where(
            np.isnan(shape), np.nan, fit.loc["Exceedance Probability"].to_numpy(float)
        ),
    )


def get_gpd_tail_loss(
    threshold: np.ndarray,
    shape: np.ndarray,
    scale: np.ndarray,
    exceedance_probability: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Calculate the loss that a Generalized Pareto tail exceeds with probability alpha: the
    Peak-over-Threshold VaR as a positive loss.

    The tail estimator of Smith (1987) and McNeil and Frey (2000) is:

    - VaR_loss = u + (beta / xi) * ((alpha / p)^(-xi) - 1) for xi ≠ 0
    - VaR_loss = u - beta * ln(alpha / p) for xi = 0

    Where u is the threshold, $$xi$$ and beta the fitted shape and scale and p the exceedance probability.
    The term $$((alpha / p)^(-xi) - 1) / xi$$ is evaluated as $$(exp(-xi * ln(alpha / p)) - 1) / xi$$ with
    numpy's `expm1` for the numerator, which stays exact as $$xi$$ approaches 0 and meets the exponential limit there.

    Args:
        threshold (np.ndarray): The loss threshold u per asset.
        shape (np.ndarray): The fitted shape xi per asset.
        scale (np.ndarray): The fitted scale beta per asset.
        exceedance_probability (np.ndarray): The fraction of losses above the threshold per asset.
        alpha (float): The tail probability (e.g., 0.01 for the 99% confidence level).

    Returns:
        np.ndarray: The VaR as a positive loss per asset.

    As an example:

    ```python
    import numpy as np
    from financetoolkit.risk.value_at_risk import var_model

    print(
        var_model.get_gpd_tail_loss(
            np.array([0.02, 0.02]), np.array([0.2, 0.0]), np.array([0.01, 0.01]), np.array([0.05, 0.05]), 0.01
        ).round(4)
    )
    ```

    Which returns:

    ```
    [0.039  0.0361]
    ```
    """
    log_ratio = np.log(alpha / np.asarray(exceedance_probability, dtype=float))
    shape = np.asarray(shape, dtype=float)

    with np.errstate(invalid="ignore", divide="ignore"):
        growth = np.where(shape == 0, -log_ratio, np.expm1(-shape * log_ratio) / shape)

    return threshold + scale * growth


def get_mean_excess_function(
    returns: pd.Series | pd.DataFrame,
    quantiles: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Calculate the empirical Mean Excess Function of the losses: the average amount by which the losses
    exceed each of a range of thresholds, used to choose the threshold of a Generalized Pareto fit.

    Above a threshold where the losses follow a Generalized Pareto Distribution, the mean excess is a
    straight line in the threshold with slope $$xi / (1 - xi)$$: rising for a heavy (power-law) tail, flat for
    an exponential tail and falling for a tail with an end point. A good threshold is the lowest one above
    which the plot is close to linear (Davison and Smith 1990).

    The formula is as follows:

    - Loss_i = -Return_i
    - e(u) = sum(i=1..n, max(Loss_i - u, 0)) / N_u

    Where $$N_u$$ is the number of losses above u, so $$e(u)$$ is the average excess of those losses, and u is the
    quantile of the losses at each of `quantiles` (linear interpolation).

    For more information about the method, see the following sources:

    - Davison, A.C. and Smith, R.L. (1990). "Models for Exceedances over High Thresholds." Journal of
    the Royal Statistical Society, Series B, 52(3), 393-442.
    - McNeil, A.J., Frey, R. and Embrechts, P. (2015). "Quantitative Risk Management: Concepts,
    Techniques and Tools." Revised Edition, Princeton University Press, Section 5.2.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        quantiles (list[float] | np.ndarray | None, optional): The quantiles of the losses to use as
        thresholds. Defaults to None, which uses 0.80, 0.81, ..., 0.99.

    Returns:
        pd.DataFrame: The threshold, the mean excess and the number of exceedances for each quantile,
        with a top-level column per asset when returns is a pd.DataFrame.

    As an example:

    ```python
    import numpy as np
    import pandas as pd
    from financetoolkit.risk.value_at_risk import var_model

    returns = pd.Series(np.random.default_rng(1).standard_t(4, 1000) * 0.01)

    print(var_model.get_mean_excess_function(returns, quantiles=[0.9, 0.95, 0.99]).round(4))
    ```

    Which returns:

    ```
              Threshold  Mean Excess  Exceedances
    Quantile
    0.90         0.0155       0.0092        100.0
    0.95         0.0207       0.0111         50.0
    0.99         0.0387       0.0155         10.0
    ```
    """
    quantiles = np.asarray(
        quantiles if quantiles is not None else DEFAULT_MEAN_EXCESS_QUANTILES,
        dtype=float,
    )

    if isinstance(returns, pd.DataFrame):
        return pd.concat(
            {
                column: get_mean_excess_function(returns[column], quantiles)
                for column in returns.columns
            },
            axis=1,
        )

    losses = -returns.dropna().to_numpy()
    rows = []

    for quantile in quantiles:
        threshold = np.percentile(losses, quantile * 100) if len(losses) else np.nan
        excesses = losses[losses > threshold] - threshold
        rows.append(
            {
                "Threshold": threshold,
                "Mean Excess": excesses.mean() if len(excesses) else np.nan,
                "Exceedances": float(len(excesses)),
            }
        )

    return pd.DataFrame(rows, index=pd.Index(quantiles, name="Quantile"))


def get_number_of_exceedances(
    returns: pd.DataFrame, threshold_percentile: float
) -> pd.Series:
    """
    Calculate the number of losses above the `threshold_percentile` percentile of the losses
    per column: how many observations `fit_gpd_tail` fits the GPD to.

    Args:
        returns (pd.DataFrame): A Dataframe of returns, one column per asset.
        threshold_percentile (float): The percentile of losses above which the GPD is fitted.

    Returns:
        pd.Series: The number of exceedances per column, NaN for a column without returns.
    """
    losses = -returns

    return (
        (losses > losses.quantile(threshold_percentile)).sum().where(losses.count() > 0)
    )


def warn_too_few_exceedances(
    returns: pd.Series | pd.DataFrame, threshold_percentile: float
) -> None:
    """
    Log, once for all columns and periods, where the EVT VaR or CVaR is NaN: where fewer than
    `MINIMUM_NUMBER_OF_EXCEEDANCES` losses lie above the threshold (see `fit_gpd_tail`).

    Args:
        returns (pd.Series | pd.DataFrame): The returns, optionally with a (period, date)
            index.
        threshold_percentile (float): The percentile of losses above which the GPD is fitted.
    """
    returns = pd.DataFrame(returns)

    if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
        counts = returns.groupby(level=0, sort=False).apply(
            lambda period_returns: get_number_of_exceedances(
                period_returns, threshold_percentile
            )
        )
    else:
        counts = get_number_of_exceedances(returns, threshold_percentile).to_frame().T

    too_few = (counts < MINIMUM_NUMBER_OF_EXCEEDANCES).sum()
    too_few = too_few[too_few > 0]

    if not too_few.empty:
        logger.warning(
            "The Extreme Value Theory VaR and CVaR fit the Generalized Pareto Distribution to at least %s losses "  # noqa: E501
            "above the %s percentile, which %s do not have in up to %s of %s periods, so those are NaN. Use more returns "  # noqa: E501
            "per period (a longer period, within_period=False or daily data), about %s for this threshold.",  # noqa: E501
            MINIMUM_NUMBER_OF_EXCEEDANCES,
            threshold_percentile,
            ", ".join(map(str, too_few.index)),
            int(too_few.max()),
            len(counts),
            int(np.ceil(MINIMUM_NUMBER_OF_EXCEEDANCES / (1 - threshold_percentile))),
        )


def get_tail_share(returns: pd.DataFrame, threshold: np.ndarray) -> np.ndarray:
    """
    The share of the losses of each column at or above the last loss at its threshold: the
    tail the quantile at the threshold percentile reaches, counting equal losses at the
    threshold and the loss the interpolated threshold lies just above.

    Args:
        returns (pd.DataFrame): The returns, one column per asset.
        threshold (np.ndarray): The loss threshold per column, as returned by `fit_gpd_tail`.

    Returns:
        np.ndarray: The share per column, NaN for a column without losses or threshold.
    """
    n_cols = len(returns.columns)
    if n_cols == 0:
        return np.empty(0, dtype=float)
    losses = -returns.to_numpy(dtype=float)
    thresh = np.asarray(threshold, dtype=float)
    has_below = np.any(losses <= thresh[None, :], axis=0)
    below_max = np.max(np.where(losses <= thresh[None, :], losses, -np.inf), axis=0)
    valid_counts = np.sum(~np.isnan(losses), axis=0)
    at_or_above = np.sum(losses >= below_max[None, :], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(
            has_below & (valid_counts > 0), at_or_above / valid_counts, np.nan
        )
    return shares.astype(float)


def validate_evt_alpha(
    alpha: float,
    threshold_percentile: float,
    exceedance_probability: np.ndarray,
    tail_share: np.ndarray | None = None,
) -> None:
    """
    Check that the Peak-over-Threshold VaR and CVaR are evaluated in the fitted tail, where
    the GPD describes the losses.

    The GPD only describes the losses beyond the threshold, so the quantile at `alpha`
    must lie beyond it: `alpha` can be at most the exceedance probability p, the share of
    the losses above the threshold. That share is $$N_u / n$$, which lies a little below the
    nominal 1 - `threshold_percentile` for many sample sizes (13 of 261 daily losses, 0.0498,
    lie above their 95th percentile), so it is the share of the fitted sample that is
    checked. The threshold is an interpolated percentile and the exceedances lie strictly
    above it, so with a `threshold_percentile` of exactly 1 - `alpha` that share can fall just
    below `alpha` (one loss short, or more with equal losses at the threshold) while the
    quantile at `alpha` is still the threshold itself. So `alpha` may reach the share of the
    losses at or above the last loss at the threshold (`tail_share`). Columns without a fit
    (NaN) are skipped. Shared by `get_var_evt` and `cvar_model.get_cvar_evt`.

    Args:
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        threshold_percentile (float): The percentile of losses above which the GPD is fitted.
        exceedance_probability (np.ndarray): The share of the losses above the threshold per
            column, as returned by `fit_gpd_tail`.
        tail_share (np.ndarray | None, optional): The share of the losses at or above the last
            loss at the threshold per column, as returned by `get_tail_share`. Defaults to None,
            which checks against the exceedance probability alone.

    Raises:
        ValueError: If `alpha` is larger than the exceedance probability of any column.
    """
    exceedance_probability = np.asarray(exceedance_probability, dtype=float)
    reach = (
        np.fmax(np.asarray(tail_share, dtype=float), exceedance_probability)
        if tail_share is not None
        else exceedance_probability
    )
    fitted = ~np.isnan(exceedance_probability)

    if fitted.any() and np.any(alpha > reach[fitted] + ALPHA_TOLERANCE):
        fitted = reach[fitted]
        raise InvalidArgumentError(
            f"An alpha of {alpha} lies outside the tail fitted above the {threshold_percentile} "
            f"threshold_percentile: only a share of {fitted.min():.4g} of the losses lies above that "
            f"threshold, so the VaR would fall inside it. Use an alpha of at most {fitted.min():.4g} or "
            f"a lower threshold_percentile, such as {round(1 - 2 * alpha, 4):g}."
        )


def get_var_evt(
    returns: pd.Series | pd.DataFrame,
    alpha: float,
    threshold_percentile: float = 0.90,
    warn: bool = True,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Value at Risk (VaR) of returns based on Extreme Value Theory (EVT): the
    alpha quantile of a distribution fitted to the extreme losses alone.

    It uses a Peak-over-Threshold approach in which a Generalized Pareto Distribution (GPD)
    is fitted to the losses that exceed a given threshold.

    The formula is as follows:

    - VaR = -(u + (sigma / xi) * ((alpha / p)^(-xi) - 1)) if xi != 0
    - VaR = -(u - sigma * ln(alpha / p)) if xi = 0

    The second line is the exponential limit.

    Where `u` is the loss threshold, `xi` and `sigma` the fitted GPD shape and scale (see
    `get_generalized_pareto_fit`) and `p` the fraction of losses above the threshold. The
    formula extrapolates the tail beyond the threshold, so it only holds for `alpha <= p`.

    For more information see:

    - McNeil, A.J., & Frey, R. (2000). "Estimation of Tail-Related Risk Measures for
    Heteroscedastic Financial Time Series: An Extreme Value Approach." Journal of Empirical
    Finance, 7(3-4), 271-300.

    Shares similar logic:
    - empyrical, gpd_risk_estimates: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1675

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level). It needs
        to be at most the share of the losses above the threshold, about 1 - `threshold_percentile`.
        threshold_percentile (float, optional): The percentile of losses above which the GPD is
        fitted (e.g. 0.90 fits the GPD on the worst 10% of losses). Defaults to 0.90.
        warn (bool, optional): Whether to log the columns and periods with fewer than 10 losses
        above the threshold, for which the VaR is NaN (see `fit_gpd_tail`). Defaults to True.

    Returns:
        pd.Series | pd.DataFrame: VaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.

    Raises:
        ValueError: If `alpha` is larger than the share of the losses above the threshold,
        where the VaR would lie below the threshold the GPD is fitted above.

    Notes:
        At an `alpha` of 1 - `threshold_percentile` the EVT VaR is the threshold itself, the historic
        VaR, so alpha is taken below it. The default threshold of 0.90 fits the GPD to about
        the worst 10% of the losses, as McNeil and Frey (2000) do, so that the default alpha of
        0.05 lies well inside the fitted tail.
    """
    if warn:
        warn_too_few_exceedances(returns, threshold_percentile)

    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_var_evt(
                returns.loc[sub_period], alpha, threshold_percentile, warn=False
            )
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    returns = pd.DataFrame(returns)

    # Fitting a Generalized Pareto Distribution to the exceedances over the threshold.
    shape, scale, threshold, exceedance_probability = fit_gpd_tail(
        returns, threshold_percentile
    )
    validate_evt_alpha(
        alpha,
        threshold_percentile,
        exceedance_probability,
        get_tail_share(returns, threshold),
    )

    value_at_risk = -get_gpd_tail_loss(
        threshold, shape, scale, exceedance_probability, alpha
    )

    return pd.Series(value_at_risk, index=returns.columns)


def fit_student_t(
    returns: pd.Series | pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a Student-T distribution to each column of `returns` by maximum likelihood: the
    degrees of freedom, location and scale that describe their fat tails.

    Shared by `get_var_studentt` and `cvar_model.get_cvar_studentt`, so the VaR and CVaR
    come from the same fitted distribution. Missing observations are dropped per column,
    since scipy's fit raises on any non-finite value.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The degrees of freedom, location and
        scale, one value per column (NaN for a column with fewer than three observations).
    """
    columns = (
        [returns.dropna()]
        if isinstance(returns, pd.Series)
        else [returns[column].dropna() for column in returns.columns]
    )

    fitted = []
    for column in columns:
        if len(column) < MINIMUM_STUDENT_T_OBSERVATIONS:
            fitted.append((np.nan, np.nan, np.nan))
            continue
        # scipy stops searching once the parameters move by less than 0.0001, which is too
        # early for the returns of a bond fund or currency pair, whose scale is 0.004 or less.
        # The returns are therefore fitted in units of their interquartile range, which a few
        # extreme returns do not stretch as they do the standard deviation.
        unit = float(column.quantile(0.75) - column.quantile(0.25)) or 1.0
        degrees_of_freedom, location, scale = stats.t.fit(column / unit)
        fitted.append((degrees_of_freedom, location * unit, scale * unit))

    return (
        np.array([parameters[0] for parameters in fitted], dtype=float),
        np.array([parameters[1] for parameters in fitted], dtype=float),
        np.array([parameters[2] for parameters in fitted], dtype=float),
    )


def get_var_studentt(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Student-T Value at Risk (VaR) of returns: the alpha quantile of a fat-tailed
    Student-T distribution fitted to the returns.

    The degrees of freedom `v`, the location and the scale are estimated jointly by
    maximum likelihood (scipy's t.fit), and the VaR is the corresponding quantile
    of the fitted distribution:

    - VaR = location + scale * t_v^-1(alpha)

    The fitted location is used rather than the sample mean so that the quantile
    belongs to one and the same fitted distribution (with fat tails the two can differ).
    Columns with fewer than three observations return NaN, since the three parameters
    cannot be identified.

    Note that the scale of a Student-T distribution is *not* its standard deviation:
    the standard deviation is the scale times $$sqrt(v / (v - 2))$$, and only for $$v > 2$$,
    since a Student-T with two or fewer degrees of freedom has no finite Variance at
    all. Using the fitted scale rather than rescaling the sample standard deviation
    therefore keeps the estimate well defined for every fitted v (heavily fat-tailed
    return samples routinely fit below $$v = 2$$), and matches the convention used by
    `cvar_model.get_cvar_studentt`. It also avoids the classic overstatement of risk
    that results from multiplying the sample standard deviation by the *unscaled*
    `t_v^-1(alpha)` quantile.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: VaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_var_studentt(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    degrees_of_freedom, location, scale = fit_student_t(returns)
    value_at_risk = location + scale * stats.t.ppf(alpha, degrees_of_freedom)

    # A Series gives a length one array, the type `as_float` (risk helpers) reduces.
    if isinstance(returns, pd.Series):
        return value_at_risk

    return pd.Series(value_at_risk, index=returns.columns)


def get_var_cornish_fisher(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Cornish-Fisher (modified) Value at Risk (VaR) of returns: the gaussian VaR
    corrected for the skewness and fat tails of the returns.

    The Cornish-Fisher expansion adjusts the standard normal quantile for the sample
    skewness and (excess) kurtosis of the return distribution, which makes the resulting
    VaR more accurate than the plain gaussian VaR (`get_var_gaussian`) for returns that
    are not normally distributed, i.e. that are skewed and/or fat-tailed (as most asset
    returns are, see `econometrics.diagnostics_model.get_jarque_bera_test`).

    The formula is as follows:

    - z_cf = z + (z^2 - 1) * S / 6 + (z^3 - 3 * z) * K / 24 - (2 * z^3 - 5 * z) * S^2 / 36
    - VaR = Mean + z_cf * Std

    Where z is the gaussian quantile at `alpha`, S is the skewness, K is the
    excess (Fisher) kurtosis and Mean and Std the mean and the sample standard deviation (with $$n - 1$$ in the
    denominator) of `returns`.

    The expansion is only a valid quantile function while it is monotone in `z`, which
    holds for moderate skewness and excess kurtosis only (Maillard, 2012). For strongly
    skewed or very fat-tailed returns the adjusted quantile can bend back, so a deeper
    tail gives a less negative VaR; compare with `get_var_historic` or `get_var_evt`
    in that case.

    Also known as: modified VaR, mVaR.

    For more information about the method, see the following papers:

    - Cornish, E.A., & Fisher, R.A. (1938). "Moments and Cumulants in the Specification
    of Distributions." Revue de l'Institut International de Statistique, 5(4), 307-320.
    - Favre, L., & Galeano, J.A. (2002). "Mean-Modified Value-at-Risk Optimization with
    Hedge Funds." Journal of Alternative Investments, 5(2), 21-25.
    - Maillard, D. (2012). "A User's Guide to the Cornish Fisher Expansion." SSRN
    Working Paper 1997178.

    Shares similar logic:
    - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: VaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_var_cornish_fisher(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    za = stats.norm.ppf(alpha, 0, 1)
    skewness = risk_model.get_skewness(returns)
    excess_kurtosis = risk_model.get_kurtosis(returns, fisher=True)

    z_cornish_fisher = (
        za
        + (za**2 - 1) * skewness / 6
        + (za**3 - 3 * za) * excess_kurtosis / 24
        - (2 * za**3 - 5 * za) * (skewness**2) / 36
    )

    return returns.mean() + z_cornish_fisher * returns.std(ddof=1)


def _get_portfolio_var(
    portfolio_returns: pd.Series, alpha: float, method: str
) -> float:
    """
    Dispatch to the requested single-asset VaR calculation for a portfolio return
    series. Shared by `get_marginal_var` and, transitively, `get_component_var`.

    Args:
        portfolio_returns (pd.Series): The weighted portfolio return series.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        method (str): One of "historic", "gaussian", "cornish-fisher" or
            "studentt".

    Returns:
        float: The portfolio VaR.

    Raises:
        ValueError: If `method` is not one of the supported options.
    """
    if method == "historic":
        return get_var_historic(portfolio_returns, alpha)
    if method == "gaussian":
        return get_var_gaussian(portfolio_returns, alpha)
    if method == "cornish-fisher":
        return get_var_cornish_fisher(portfolio_returns, alpha)
    if method == "studentt":
        return get_var_studentt(portfolio_returns, alpha)

    raise InvalidArgumentError(
        f"method must be one of 'historic', 'gaussian', 'cornish-fisher' or 'studentt', "
        f"not {method!r}. Please pass one of these as method."
    )


def get_marginal_var(
    returns: pd.DataFrame,
    weights: pd.Series,
    alpha: float,
    method: str = "historic",
) -> pd.Series:
    """
    Calculate the Marginal Value at Risk (Marginal VaR) of each asset in a portfolio: how
    much the portfolio's VaR changes when the weight of that asset rises a little.

    Ordinary VaR (see `get_var_historic`) treats each asset in isolation. Marginal VaR
    instead measures how much the *portfolio's* VaR would change for an infinitesimal
    increase in a given asset's portfolio weight — i.e. the sensitivity of portfolio
    risk to each holding, not the risk of the holding on its own. VaR is homogeneous of
    degree one in the portfolio weights, so these sensitivities are the Euler
    allocation of the portfolio VaR.

    For the gaussian distribution the derivative has an exact closed form, which also
    accounts for the mean returns:

    - Portfolio Return = SUM(weight_i * Return_i)
    - Marginal VaR_i = Mean_i + z_alpha * Cov(Return_i, Portfolio Return) / Std(Portfolio Return)

    For the other distributions (historic, cornish-fisher and studentt) there is no
    such closed form, and the sensitivity is approximated with each asset's beta
    against the portfolio, which is exact for a zero-mean elliptical distribution:

    - Beta_i = Cov(Return_i, Portfolio Return) / Var(Portfolio Return)
    - Marginal VaR_i = Beta_i * Portfolio VaR

    The covariances and standard deviations are sample estimates (with $$n - 1$$ in the
    denominator), the same estimator as the portfolio VaR. An asset with $$Beta_i > 1$$ contributes
    disproportionately to portfolio risk (adding to it increases portfolio VaR by more
    than the asset's own weight would suggest), while $$Beta_i < 1$$ (and especially
    $$Beta_i < 0$$) indicates a diversifying holding. Returns are expected on common dates;
    rows with a missing return are dropped.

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
        returns (pd.DataFrame): A DataFrame of asset returns, one column per asset.
        weights (pd.Series): Portfolio weights, indexed by the same asset labels as
            `returns`'s columns. Normalized internally to sum to 1.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        method (str, optional): The estimator of the underlying portfolio VaR. Options
            are: "historic" (historical), "gaussian" (gaussian), "cornish-fisher"
            (Cornish-Fisher), "studentt" (Student-T). The gaussian decomposition is exact;
            the Beta-based decomposition of the others is an approximation. Defaults to
            "historic".

    Returns:
        pd.Series: The Marginal VaR of each asset, indexed the same as `returns`'s
            columns.

    Raises:
        TypeError: If `returns` is not a pd.DataFrame or `weights` is not a pd.Series.
        ValueError: If `weights` does not cover every column in `returns`, or if
            `method` is not one of the supported options.
    """
    if not isinstance(returns, pd.DataFrame) or not isinstance(weights, pd.Series):
        raise TypeError(
            "returns must be a pd.DataFrame and weights must be a pd.Series."
        )

    weights = weights.reindex(returns.columns)

    if weights.isna().any():
        raise InvalidArgumentError(
            "weights must be provided for every column in returns."
        )

    weights = weights / weights.sum()

    # The portfolio return is only defined on dates where every constituent has a return.
    returns = returns.dropna()

    portfolio_returns = returns.mul(weights, axis=1).sum(axis=1)
    portfolio_var = as_float(_get_portfolio_var(portfolio_returns, alpha, method))
    portfolio_variance = portfolio_returns.var(ddof=1)

    if np.isnan(portfolio_variance) or not has_variation(
        portfolio_returns.to_numpy(dtype=float)
    ):
        return pd.Series(np.nan, index=returns.columns)

    covariance_with_portfolio = returns.apply(
        lambda column: column.cov(portfolio_returns, ddof=1)
    )

    if method == "gaussian":
        # The exact derivative of mean_p + z * std_p with respect to weight_i; the weighted sum of these is the portfolio VaR again, also with a non-zero mean (the beta form drops the mean).  # noqa: E501
        return returns.mean() + stats.norm.ppf(
            alpha
        ) * covariance_with_portfolio / np.sqrt(portfolio_variance)

    beta = covariance_with_portfolio / portfolio_variance

    return beta * portfolio_var


def get_component_var(
    returns: pd.DataFrame,
    weights: pd.Series,
    alpha: float,
    method: str = "historic",
) -> pd.Series:
    """
    Calculate the Component Value at Risk (Component VaR) of each asset in a portfolio: the
    part of the portfolio's VaR that each holding accounts for.

    Component VaR allocates total portfolio VaR across its constituent assets, such
    that the allocations sum exactly back to the portfolio VaR — an "Euler" (or
    "fully consistent") risk decomposition, following from the fact that VaR is
    homogeneous of degree one in the portfolio weights:

    - Component VaR_i = weight_i * Marginal VaR_i    (see `get_marginal_var`)
    - SUM(Component VaR_i) = Portfolio VaR

    Where Marginal VaR (see `get_marginal_var`) measures each asset's risk
    *sensitivity*, Component VaR measures its actual *contribution* in the same units
    as portfolio VaR, making it directly usable to identify which holdings account for
    the largest share of portfolio risk.

    For more information about the method, see the following sources:

    - Garman, M.B. (1997). "Taking VaR to Pieces." Risk, 10(10), 70-71.
    - Litterman, R. (1996). "Hot Spots and Hedges." Goldman Sachs Risk Management
    Series.
    - Jorion, P. (2006). "Value at Risk: The New Benchmark for Managing Financial
    Risk." 3rd ed., McGraw-Hill, Chapter 7.

    Also known as: Component VaR, CVaR (portfolio-decomposition sense, unrelated to
    Conditional VaR / Expected Shortfall), risk contribution.

    Shares similar logic:
    - PerformanceAnalytics (R), VaR: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/VaR.R#L329
    - Riskfolio-Lib, Risk_Contribution: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Risk_Contribution

    Args:
        returns (pd.DataFrame): A DataFrame of asset returns, one column per asset.
        weights (pd.Series): Portfolio weights, indexed by the same asset labels as
            `returns`'s columns. Normalized internally to sum to 1.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        method (str, optional): The estimator of the underlying portfolio VaR. Options
            are: "historic" (historical), "gaussian" (gaussian), "cornish-fisher"
            (Cornish-Fisher), "studentt" (Student-T). Defaults to "historic".

    Returns:
        pd.Series: The Component VaR of each asset, indexed the same as `returns`'s
            columns. Sums to the total portfolio VaR.

    Raises:
        TypeError: If `returns` is not a pd.DataFrame or `weights` is not a pd.Series.
        ValueError: If `weights` does not cover every column in `returns`, or if
            `method` is not one of the supported options.
    """
    marginal_var = get_marginal_var(returns, weights, alpha, method)

    weights = weights.reindex(returns.columns)
    weights = weights / weights.sum()

    return weights * marginal_var


def get_liquidity_cost(
    spreads: pd.Series | pd.DataFrame, alpha: float, spread_scaling: float | None = None
) -> pd.Series | float:
    """
    Calculate the exogenous liquidity cost of Bangia, Diebold, Schuermann and Stroughair
    (1999): what closing a position at the bid (or the ask) instead of the mid price costs
    when spreads are wide, half of a bad-case relative bid-ask spread.

    The formula is as follows:

    - Liquidity Cost = 0.5 * (Mean(S) + a * Std(S))

    Where S are the relative spreads (the spread divided by the mid price) and Std the
    sample standard deviation (with $$n - 1$$ in the denominator). Without a `spread_scaling` a, the paper's choice
    applies: a is set so that $$Mean(S) + a * Std(S)$$ is the empirical ($$1 - alpha$$) percentile
    of the spreads, which makes the cost 0.5 * Quantile(S, $$1 - alpha$$) (linear
    interpolation, as the historic VaR), since spreads are far from normally distributed.

    The spreads are best quoted spreads, such as the average relative spread of each day
    from quote data. Spreads estimated from daily prices (`get_corwin_schultz_spread`,
    `get_abdi_ranaldo_spread`, `get_edge_spread`) work too, but for liquid large caps they
    mostly measure volatility rather than the spread (Jahan-Parvar and Zikes, 2023): their
    monthly Corwin-Schultz spread puts a stock with a quoted spread of 1 to 2 basis points
    at a cost of about 40 basis points, while for small and illiquid stocks they are of
    the right order.

    Args:
        spreads (pd.Series | pd.DataFrame): The relative spreads as decimals, one column
            per asset for a DataFrame.
        alpha (float): The tail probability of the Value at Risk the cost is added to
            (e.g., 0.05 for the 95% confidence level).
        spread_scaling (float | None, optional): The scaling factor a of the spread
            volatility, such as 2.33 for the normal 99% quantile. Defaults to None, the
            empirical percentile.

    Returns:
        pd.Series | float: The liquidity cost as a decimal of the price, a float for a
        Series and per column for a DataFrame. NaN with fewer than two spreads.
    """
    if isinstance(spreads, pd.DataFrame):
        return pd.Series(
            {
                column: get_liquidity_cost(spreads[column], alpha, spread_scaling)
                for column in spreads.columns
            },
            dtype=float,
        )

    spreads = spreads.dropna()

    if len(spreads) < MINIMUM_SPREAD_OBSERVATIONS:
        return np.nan

    if spread_scaling is None:
        return 0.5 * spreads.quantile(1 - alpha, interpolation="linear")

    return 0.5 * (spreads.mean() + spread_scaling * spreads.std(ddof=1))


def get_liquidity_adjusted_value_at_risk(
    value_at_risk: pd.Series | float,
    spreads: pd.Series | pd.DataFrame,
    alpha: float,
    spread_scaling: float | None = None,
) -> pd.Series | float:
    """
    Calculate the liquidity-adjusted Value at Risk of Bangia, Diebold, Schuermann and
    Stroughair (1999): the bad-case loss of a position including the cost of closing it at
    a wide bid-ask spread (see `get_liquidity_cost`).

    The formula is as follows:

    - Liquidity-Adjusted VaR = VaR - Liquidity Cost

    The VaR is a return, negative for a loss, as the other Value at Risk functions return
    it, and the liquidity cost a positive decimal of the price, so the liquidity-adjusted
    VaR is the larger loss. The paper writes the same as a positive loss in price terms.
    The spreads and the returns of the VaR should cover the same history, and the spread
    is not scaled with the horizon of the VaR.

    Args:
        value_at_risk (pd.Series | float): The Value at Risk as a return, per asset for a
            Series (such as the result of `get_var_historic`).
        spreads (pd.Series | pd.DataFrame): The relative spreads as decimals, one column
            per asset for a DataFrame, matching the assets of `value_at_risk`.
        alpha (float): The tail probability of the Value at Risk (e.g., 0.05 for the 95%
            confidence level).
        spread_scaling (float | None, optional): The scaling factor of the spread
            volatility. Defaults to None, the empirical percentile (see
            `get_liquidity_cost`).

    Returns:
        pd.Series | float: The liquidity-adjusted Value at Risk as a return.
    """
    return value_at_risk - get_liquidity_cost(spreads, alpha, spread_scaling)


def get_var_garch(
    returns: pd.Series | pd.DataFrame,
    alpha: float,
    window_size: int | None = None,
    refit_every: int = 21,
    method: str = "garch",
    distribution: str = "normal",
    expected_shortfall: bool = False,
    filtered: bool = False,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the conditional Value at Risk (VaR) of returns from a GARCH-family model: the
    alpha quantile of the model's distribution of the next return, given today's volatility.

    The formula is as follows:

    - VaR(t+1) = Mu + Volatility(t+1) * F_inv(alpha)
    - CVaR(t+1) = Mu + Volatility(t+1) * ES_F(alpha)

    The formula for the filtered historical simulation (`filtered=True`) is as follows:

    - z_s = (Return_s - Mu) / Volatility_s
    - VaR(t+1) = Mu + Volatility(t+1) * Quantile(z, alpha)
    - CVaR(t+1) = Mu + Volatility(t+1) * bar(z_alpha)

    Where CVaR is the Conditional Value at Risk, $$z_s$$ are the standardized residuals of the fitted returns,
    $$bar(z_alpha)$$ their mean at or below $$Quantile(z, alpha)$$, Mu and Volatility(t+1) are the constant mean and the
    one-step volatility forecast of the model fitted by maximum likelihood (see
    `garch_model.get_garch_family_rolling_forecast`), $$F_inv$$ the quantile of its standardized innovation distribution
    and $$ES_F(alpha)$$, the mean of z where $$z <= F_inv(alpha)$$, its expected shortfall (see
    `garch_model.get_standardized_quantile` and `garch_model.get_standardized_expected_shortfall`), both with the fitted
    Shape and Skew.

    Without a window size the model is fitted on all returns of every column (or of every
    period of a 'within period' index) and the result is the VaR of the period after the last
    return. With a window size the result is the path of the VaR of the next period at every
    date, from a model refitted every `refit_every` returns on the `window_size` returns
    before it, so each value only uses the returns up to its date.

    The filtered historical simulation replaces the quantile of the assumed innovation
    distribution with the empirical quantile of the standardized residuals (linearly
    interpolated, as the historic VaR), so the tail takes the skewness and fat tails the
    residuals show while the volatility still responds to the latest returns. The residuals of
    a rolling path are those of the `window_size` returns up to each date, filtered with the
    weights of the fit the forecast uses.

    For more information, see the following sources:

    - Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity."
    Journal of Econometrics, 31(3), 307-327.
    - McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for
    Heteroscedastic Financial Time Series: An Extreme Value Approach." Journal of Empirical
    Finance, 7(3-4), 271-300.
    - Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). "VaR without Correlations for
    Portfolios of Derivative Securities." Journal of Futures Markets, 19(5), 583-602.
    - Hull, J. and White, A. (1998). "Incorporating Volatility Updating into the Historical
    Simulation Method for Value-at-Risk." Journal of Risk, 1(1), 5-19.

    Referenced against:
    - arch, GARCH: https://bashtage.github.io/arch/univariate/generated/arch.univariate.GARCH.html

    Shares similar logic:
    - rugarch (R), ugarchroll: https://github.com/cran/rugarch/blob/1.5-6/R/rugarch-methods.R#L1141

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        window_size (int | None, optional): The number of returns of every fit of a rolling
            path, at least 100. Defaults to None, which fits once on all returns.
        refit_every (int, optional): The number of returns between two fits of a rolling path.
            Defaults to 21.
        method (str, optional): The variance model of `garch_model.get_garch_family`. Options
            are: "garch" (GARCH), "gjr" (GJR-GARCH), "egarch" (EGARCH), "igarch" (IGARCH),
            "aparch" (APARCH), "tgarch" (threshold GARCH), "ngarch" (nonlinear GARCH),
            "avgarch" (absolute value GARCH), "nagarch" (nonlinear asymmetric GARCH),
            "component" (component GARCH), "figarch" (FIGARCH). Defaults to "garch".
        distribution (str, optional): The innovation distribution. Options are: "normal"
            (normal), "t" (Student-t), "skewt" (Hansen's skewed Student-t),
            "skewt_fernandez_steel" (Fernández and Steel's skewed Student-t), "ged"
            (generalized error distribution), "johnson_su" (Johnson's SU). Defaults to
            "normal".
        expected_shortfall (bool, optional): Whether to return the Conditional Value at Risk
            (expected shortfall) instead. Defaults to False.
        filtered (bool, optional): Whether to use the empirical tail of the standardized
            residuals (filtered historical simulation) instead of that of `distribution`, which
            then only serves the fit. Defaults to False.

    Returns:
        pd.Series | pd.DataFrame | float: The VaR (or CVaR) of the next period as a float for a
        Series, per column for a DataFrame and per period for a 'within period' index, or the
        rolling path with `window_size`. A column with fewer than 100 returns is NaN.
    """
    arguments = {
        "window_size": window_size,
        "refit_every": refit_every,
        "method": method,
        "distribution": distribution,
        "expected_shortfall": expected_shortfall,
        "filtered": filtered,
    }

    if isinstance(returns, pd.DataFrame):
        if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
            periods = returns.index.get_level_values(0).unique()
            return periods_to_rows(
                {
                    sub_period: get_var_garch(
                        returns.loc[sub_period], alpha, **arguments
                    )
                    for sub_period in periods
                },
                returns,
            )

        values = {
            column: get_var_garch(returns[column], alpha, **arguments)
            for column in returns.columns
        }

        if window_size is None:
            return pd.Series(values, index=returns.columns, dtype=float)

        return pd.DataFrame(values, columns=returns.columns)

    if not isinstance(returns, pd.Series):
        raise TypeError("Expects pd.DataFrame or pd.Series, no other value.")

    returns = returns.dropna()
    window = len(returns) if window_size is None else window_size

    if window < MINIMUM_GARCH_OBSERVATIONS or len(returns) < window:
        if window_size is not None and window_size < MINIMUM_GARCH_OBSERVATIONS:
            raise InvalidArgumentError(
                f"A GARCH fit needs a window of at least {MINIMUM_GARCH_OBSERVATIONS} returns, "
                f"received window_size={window_size}."
            )
        logger.warning(
            "The GARCH VaR needs at least %s returns, %s has %s, so it is NaN.",
            max(window, MINIMUM_GARCH_OBSERVATIONS),
            returns.name,
            len(returns),
        )
        return float("nan") if window_size is None else pd.Series(dtype=float)

    if filtered:
        forecast = garch_model.get_garch_family_rolling_forecast(
            returns, window_size, refit_every, method, distribution, "constant", alpha
        )
        standardized = forecast[
            "Filtered Shortfall" if expected_shortfall else "Filtered Quantile"
        ]
        value_at_risk = forecast["Mean"] + forecast["Volatility"] * standardized

        return float(value_at_risk.iloc[-1]) if window_size is None else value_at_risk

    forecast = garch_model.get_garch_family_rolling_forecast(
        returns, window_size, refit_every, method, distribution, "constant"
    )
    parameter_names = list(forecast.columns[2:])
    tail = (
        garch_model.get_standardized_expected_shortfall
        if expected_shortfall
        else garch_model.get_standardized_quantile
    )

    # The distribution parameters change at a refit only, so the tail of each set is computed once.  # noqa: E501
    parameters = (
        list(forecast[parameter_names].itertuples(index=False, name=None))
        if parameter_names
        else [()] * len(forecast)
    )
    tails = {
        values: float(tail(alpha, distribution, values))
        for values in set(parameters)
        if np.all(np.isfinite(values))
    }
    standardized = pd.Series(
        [tails.get(values, np.nan) for values in parameters], index=forecast.index
    )

    value_at_risk = forecast["Mean"] + forecast["Volatility"] * standardized

    if window_size is None:
        return float(value_at_risk.iloc[-1])

    return value_at_risk
