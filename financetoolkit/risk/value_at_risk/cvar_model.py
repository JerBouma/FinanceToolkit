"""Conditional Value at Risk Model"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.special import ndtr

from financetoolkit.helpers import concat_periods
from financetoolkit.risk import risk_model
from financetoolkit.risk.value_at_risk import var_model
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    validate_alpha,
    validate_window,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.statistics_model import by_own_trading_days

logger = get_logger()

ALPHA_CONSTRAINT = 0.5

# Two levels when a 'within period' index nests days inside a period (2020Q1).
MULTI_PERIOD_INDEX_LEVELS = 2

# L2-resident chunk size and constants for rolling historical CVaR and kernel CVaR.
_CVAR_WINDOW_CHUNK = 256
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_HALF = 0.5
_MIN_KERNEL_OBS = risk_model.MINIMUM_QUANTILE_OBSERVATIONS


def _cvar_tail_mean_from_partitioned(
    partitioned: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Exact mean of elements `<= linear_percentile(row, alpha * 100)` for every row of
    `partitioned`, already partitioned in-place at `hi = ceil(alpha * (W - 1))`.
    """
    if alpha <= 0.0:
        return partitioned.min(axis=1)
    if alpha >= 1.0:
        return partitioned.mean(axis=1)

    window = partitioned.shape[1]
    pos = alpha * (window - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    frac = pos - lo

    s_lo = partitioned[:, lo] if lo == hi else partitioned[:, :hi].max(axis=1)
    s_hi = partitioned[:, hi]
    diff = s_hi - s_lo
    # Match NumPy's _lerp exactly so ties at 1-ULP boundaries agree with np.percentile.
    dar = np.where(frac >= _HALF, s_hi - diff * (1.0 - frac), s_lo + diff * frac)

    # When s_lo <= dar < s_hi, the tail is exactly the first lo + 1 partitioned entries.
    strict = (dar >= s_lo) & (dar < s_hi)
    if strict.all():
        return (
            partitioned[:, : lo + 1].sum(axis=1) / (lo + 1)
            if lo < hi
            else partitioned[:, 0].copy()
        )

    result = (
        partitioned[:, : lo + 1].sum(axis=1) / (lo + 1)
        if lo < hi
        else partitioned[:, 0].copy()
    )
    for tie in np.flatnonzero(~strict):
        row = partitioned[tie]
        mask = row <= dar[tie]
        count = int(mask.sum())
        result[tie] = row[mask].sum() / count if count > 0 else np.nan

    return result


@by_own_trading_days(rolling_only=True)
def get_cvar_historic(
    returns: pd.Series | pd.DataFrame, alpha: float, window: int | None = None
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the historical Conditional Value at Risk (CVaR) of returns: the average return
    in the worst alpha share of the observed periods, over the whole sample or within every
    rolling window.

    The formula is as follows:

    - CVaR = sum(t=1..n, I_t * Return_t) / sum(t=1..n, I_t)
    - I_t = 1 if Return_t <= VaR
    - I_t = 0 if Return_t > VaR

    Where VaR is the alpha quantile of the n returns, so the CVaR is the average of the returns at or below it.

    Shares similar logic:
    - PerformanceAnalytics (R), ES: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ES.R#L245
    - empyrical, conditional_value_at_risk: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2115
    - quantstats, conditional_value_at_risk: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2086
    - Riskfolio-Lib, CVaR_Hist: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.CVaR_Hist
    - skfolio, cvar: https://skfolio.org/generated/skfolio.measures.cvar.html

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).
        window (int | None, optional): The number of observations of a rolling window, at least 1. Defaults
            to None, which calculates the CVaR over all returns (per period for a 'within
            period' index).

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    validate_window("window", window, 1)
    if window is not None:
        columns = 1 if returns.ndim == 1 else returns.shape[1]
        values = returns.to_numpy(dtype=float).reshape(len(returns), columns)
        rolling_values = np.full(values.shape, np.nan)
        n_rows = len(returns)

        if n_rows >= window and columns > 0:
            n_windows = n_rows - window + 1
            chunk = _CVAR_WINDOW_CHUNK
            m_max = min(chunk, n_windows)
            w_buf = np.empty((m_max, window), dtype=np.float64)
            complete_buf = np.empty(m_max, dtype=bool)
            count_buf = np.empty(m_max, dtype=np.int64)
            nan_mask = np.isnan(values)
            valid_prefix = np.zeros((columns, n_rows + 1), dtype=np.int64)
            if columns == 1:
                np.cumsum(~nan_mask[:, 0], out=valid_prefix[0, 1:])
            else:
                np.cumsum(~nan_mask, axis=0, out=valid_prefix[:, 1:].T)

            for column in range(columns):
                vp = valid_prefix[column]
                if vp[-1] < window:
                    continue
                cvals = values[:, column]
                for start in range(0, n_windows, chunk):
                    end = min(start + chunk, n_windows)
                    m = end - start
                    counts = count_buf[:m]
                    np.subtract(
                        vp[start + window : end + window],
                        vp[start:end],
                        out=counts,
                    )
                    complete = complete_buf[:m]
                    np.equal(counts, window, out=complete)
                    if not complete.any():
                        continue

                    win = sliding_window_view(cvals[start : end + window - 1], window)
                    w = w_buf[:m]
                    np.copyto(w, win)
                    if 0.0 < alpha < 1.0:
                        hi = int(np.ceil(alpha * (window - 1)))
                        if hi > 0:
                            w.partition(hi, axis=1)
                    res = _cvar_tail_mean_from_partitioned(w, alpha)
                    target = rolling_values[
                        window - 1 + start : window - 1 + end, column
                    ]
                    if complete.all():
                        target[:] = res
                    else:
                        target[complete] = res[complete]

        if isinstance(returns, pd.Series):
            return pd.Series(
                rolling_values[:, 0], index=returns.index, name=returns.name
            )

        return pd.DataFrame(
            rolling_values, index=returns.index, columns=returns.columns
        )

    if isinstance(returns, pd.DataFrame):
        if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
            value_at_risk = returns.groupby(level=0, sort=False).quantile(alpha)
            value_at_risk = value_at_risk.reindex(
                returns.index.get_level_values(0)
            ).set_axis(returns.index)
            # A period with a single return has no tail to average, see risk_model.get_quantile.
            result = (
                returns.where(returns <= value_at_risk)
                .groupby(level=0, sort=False)
                .mean()
                .where(
                    returns.groupby(level=0, sort=False).count()
                    >= risk_model.MINIMUM_QUANTILE_OBSERVATIONS
                )
            )
            result.index.name = None

            return result

        value_at_risk = returns.quantile(alpha)

        return returns.where(returns <= value_at_risk).mean()
    if isinstance(returns, pd.Series):
        return returns[
            returns <= var_model.get_var_historic(returns, alpha)
        ].mean()  # The actual calculation without data wrangling

    raise TypeError("Expects pd.DataFrame or pd.Series, no other value.")


def get_cvar_gaussian(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the gaussian Conditional Value at Risk (CVaR) of returns: the average return
    below the alpha quantile of a normal distribution with the mean and standard deviation of
    the returns.

    The formula is as follows:

    - CVaR = mean - std * phi(z_alpha) / alpha

    Where `phi` is the standard normal density, `z_alpha` the standard normal quantile at
    `alpha` and `std` the sample standard deviation (with $$n - 1$$ in the denominator).

    Shares similar logic:
    - PerformanceAnalytics (R), ES: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ES.R#L245

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns. A rolling
            window of them (`returns.rolling(window_size)`) works too and gives the CVaR of
            every window, as the out-of-sample estimate of the risk module uses.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_gaussian(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    za = stats.norm.ppf(alpha, 0, 1)
    return returns.std(ddof=1) * -stats.norm.pdf(za) / alpha + returns.mean()


def _cvar_kernel_ragged(
    samples: np.ndarray, counts: np.ndarray, alpha: float
) -> np.ndarray:
    """Batched kernel CVaR over NaN-padded per-(period, column) observations."""
    n_rows, max_cols = samples.shape
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0 or max_cols == 0:
        return out

    value_at_risk = var_model._var_kernel_ragged(samples, counts, alpha)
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
    out[constant] = row_min[constant]

    active = np.flatnonzero(
        (counts >= _MIN_KERNEL_OBS) & (stds > 0.0) & np.isfinite(value_at_risk)
    )
    if active.size == 0:
        return out

    bandwidth = stds[active] * ((4.0 / (3.0 * safe_counts[active])) ** 0.2)
    chunk = var_model._KERNEL_CHUNK_ROWS
    m_max = min(chunk, active.size)
    z_buf = np.empty((m_max, max_cols), dtype=np.float64)
    e_buf = np.empty((m_max, max_cols), dtype=np.float64)
    pmask_buf = np.empty((m_max, max_cols), dtype=bool)
    inv_alpha = 1.0 / alpha

    for start in range(0, active.size, chunk):
        idx = active[start : start + chunk]
        m = len(idx)
        z = z_buf[:m]
        e = e_buf[:m]
        pmask = pmask_buf[:m]
        np.logical_not(valid_mask[idx], out=pmask)
        sp = bandwidth[start : start + m, None]
        vals = np.where(valid_mask[idx], samples[idx], 0.0)
        np.subtract(value_at_risk[idx, None], vals, out=z)
        np.divide(z, sp, out=z)
        ndtr(z, out=e)
        np.multiply(e, vals, out=e)
        np.putmask(e, pmask, 0.0)
        np.multiply(z, z, out=z)
        np.multiply(z, -_HALF, out=z)
        np.exp(z, out=z)
        np.multiply(z, sp * _INV_SQRT_2PI, out=z)
        np.putmask(z, pmask, 0.0)
        np.subtract(e, z, out=e)
        out[idx] = (e.sum(axis=1) / safe_counts[idx]) * inv_alpha

    return out


def _cvar_kernel_from_var_and_bw(
    samples: np.ndarray,
    value_at_risk: np.ndarray,
    bandwidth: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Evaluate closed-form Gaussian kernel CVaR in L2-resident chunks from VaR and bandwidth."""
    spread = np.where(bandwidth > 0, bandwidth, 1.0)
    n_rows, n_cols = samples.shape
    out = np.empty(n_rows, dtype=np.float64)
    chunk = var_model._KERNEL_CHUNK_ROWS
    m_max = min(chunk, n_rows)
    z_buf = np.empty((m_max, n_cols), dtype=np.float64)
    e_buf = np.empty((m_max, n_cols), dtype=np.float64)
    inv_alpha = 1.0 / alpha

    for start in range(0, n_rows, chunk):
        end = min(start + chunk, n_rows)
        m = end - start
        z = z_buf[:m]
        e = e_buf[:m]
        sp = spread[start:end, None]
        np.subtract(value_at_risk[start:end, None], samples[start:end], out=z)
        np.divide(z, sp, out=z)
        ndtr(z, out=e)
        np.multiply(e, samples[start:end], out=e)
        np.multiply(z, z, out=z)
        np.multiply(z, -_HALF, out=z)
        np.exp(z, out=z)
        np.multiply(z, sp * _INV_SQRT_2PI, out=z)
        np.subtract(e, z, out=e)
        np.mean(e, axis=1, out=out[start:end])

    out *= inv_alpha
    return np.where(bandwidth > 0, out, samples[:, 0])


def get_cvar_kernel(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the kernel Conditional Value at Risk (CVaR) of returns: the average return below
    the kernel VaR under a smoothed estimate of the return distribution.

    The distribution is a Gaussian kernel density estimate with Silverman's bandwidth
    (Scaillet 2004), which gives a closed form given the VaR:

    - CVaR = mean(Return_i * Φ(u_i) - h * φ(u_i)) / alpha
    - u_i = (VaR - Return_i) / h

    Where VaR is the kernel VaR of `var_model.get_var_kernel`, h the bandwidth of
    `var_model.get_kernel_bandwidth` and Φ and φ the standard normal distribution and density.

    For more information see:

    - Scaillet, O. (2004). "Nonparametric Estimation and Sensitivity Analysis of Expected
    Shortfall." Mathematical Finance, 14(1), 115-129.

    Referenced against:
    - scipy, gaussian_kde: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html

    Args:
        returns (pd.Series | pd.DataFrame): A Series or DataFrame of returns, optionally with
            a (period, date) index.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame | float: The CVaR as a return, negative for a loss.
    """
    validate_alpha(alpha)

    if isinstance(returns, pd.DataFrame):
        if returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
            periods, packed, cell_counts = var_model._pack_period_observations(returns)
            flat = _cvar_kernel_ragged(packed, cell_counts, alpha)
            return var_model._unpack_period_series(
                flat, len(periods), returns.columns, periods
            )

        n_cols = returns.shape[1]
        out = np.full(n_cols, np.nan, dtype=np.float64)
        chunk = var_model._KERNEL_CHUNK_ROWS
        if n_cols > 0:
            vals = returns.to_numpy(dtype=float)
            n_rows = vals.shape[0]
            if n_rows >= _MIN_KERNEL_OBS:
                valid_mask = ~np.isnan(vals)
                counts = valid_mask.sum(axis=0)
                complete = np.flatnonzero(counts == n_rows)
                bw_factor = (4.0 / (3.0 * n_rows)) ** 0.2
                for start in range(0, complete.size, chunk):
                    idx = complete[start : start + chunk]
                    blk = np.ascontiguousarray(vals[:, idx].T)
                    bw = blk.std(axis=1, ddof=1) * bw_factor
                    vk = var_model._var_kernel_solve_with_bw(blk, bw, alpha)
                    out[idx] = _cvar_kernel_from_var_and_bw(blk, vk, bw, alpha)
                for col in np.flatnonzero(
                    (counts >= _MIN_KERNEL_OBS) & (counts < n_rows)
                ):
                    row = vals[valid_mask[:, col], col][None, :]
                    bw = var_model.get_kernel_bandwidth(row)
                    vk = var_model._var_kernel_solve_with_bw(row, bw, alpha)
                    out[col] = _cvar_kernel_from_var_and_bw(row, vk, bw, alpha)[0]
        return pd.Series(out, index=returns.columns)

    values = returns.dropna().to_numpy(dtype=float)
    if len(values) < _MIN_KERNEL_OBS:
        return np.nan
    row = values[None, :]
    bw = var_model.get_kernel_bandwidth(row)
    vk = var_model._var_kernel_solve_with_bw(row, bw, alpha)
    return float(_cvar_kernel_from_var_and_bw(row, vk, bw, alpha)[0])


def get_weighted_cvar(
    conditional_values_at_risk: list[pd.Series | pd.DataFrame], weights: list[float]
) -> pd.Series | pd.DataFrame:
    """
    Combine the Conditional Value at Risk at several tail probabilities into the Weighted
    (spectral) Conditional Value at Risk: one tail loss that weighs the deeper tails as chosen.

    It is the weighted sum of the CVaRs (Acerbi 2002, Cajas 2021):

    - Weighted CVaR = Σ_k Weight_k * CVaR(alpha_k)

    With non-negative weights that sum to 1 it is a spectral risk measure: a weighted average
    of the returns that weighs every return at least as much as any better return.

    Args:
        conditional_values_at_risk (list[pd.Series | pd.DataFrame]): The CVaR at every tail
            probability, on the same index.
        weights (list[float]): The weight of each, non-negative and summing to 1.

    Returns:
        pd.Series | pd.DataFrame: The Weighted CVaR as a return, negative for a loss.
    """
    if len(weights) != len(conditional_values_at_risk):
        raise InvalidArgumentError("Give one weight per alpha.")
    if min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise InvalidArgumentError("The weights must be non-negative and sum to 1.")

    return sum(
        weight * conditional_value_at_risk
        for weight, conditional_value_at_risk in zip(
            weights, conditional_values_at_risk, strict=True
        )
    )


def get_cvar_studentt(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Student-T Conditional Value at Risk (CVaR) of returns: the average return
    below the alpha quantile of a fat-tailed Student-T distribution fitted to the returns.

    The degrees of freedom `v`, the location and the scale are fitted by maximum likelihood
    (see `var_model.fit_student_t`, the same fit as `var_model.get_var_studentt`), and the
    Expected Shortfall of the fitted distribution is:

    - CVaR = location - scale * (v + t^2) / (v - 1) * f_v(t) / alpha

    Where $$t = Q_v(1 - alpha)$$, with $$Q_v$$ the Student-T quantile function, and `f_v` is the
    Student-T density. The Expected
    Shortfall only exists when the mean does, i.e. for $$v > 1$$; NaN is returned for a
    column whose fitted degrees of freedom are 1 or lower (or that has fewer than three
    observations).

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_studentt(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    returns = pd.DataFrame(returns)

    v, location, scale = var_model.fit_student_t(returns)
    za = stats.t.ppf(1 - alpha, v)

    # The tail mean diverges for v <= 1 (no finite mean), where the formula would flip sign.
    conditional_value_at_risk = np.where(
        v > 1,
        location - scale * (v + za**2) / (v - 1) * stats.t.pdf(za, v) / alpha,
        np.nan,
    )

    return pd.Series(conditional_value_at_risk, index=returns.columns)


def get_cvar_laplace(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Laplace Conditional Value at Risk (CVaR) of returns: the average return below
    the alpha quantile of a Laplace (double exponential) distribution with the mean and spread
    of the returns.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level). Note that `alpha` needs to be
        0.5 or below, since the closed-form Laplace Expected Shortfall below is only defined on the lower
        half of the distribution. NaN is returned (with a warning) for any higher `alpha`.

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_laplace(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    # Closed form of the Expected Shortfall of the Laplace distribution: Nadarajah, S., Zhang, B. and Chan, S. (2014).
    # "Estimation Methods for Expected Shortfall." Quantitative Finance, 14(2), 271-291.

    # Laplace variance is 2*b**2, so b is fitted to the data's (sample) variance.
    b = np.sqrt(returns.std(ddof=1) ** 2 / 2)

    if alpha > ALPHA_CONSTRAINT:
        # NaN rather than 0, which would read as "no tail risk at all" downstream.
        logger.warning(
            "The Laplace Conditional Value at Risk is only defined for an alpha of "
            "0.5 or below, %s was given. Returning NaN instead.",
            alpha,
        )

        return returns.mean() * np.nan

    return -b * (1 - np.log(2 * alpha)) + returns.mean()


def get_cvar_logistic(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame:
    """
    Calculate the logistic Conditional Value at Risk (CVaR) of returns: the average return below
    the alpha quantile of a logistic distribution with the mean and standard deviation of the
    returns.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_logistic(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    # Closed form of the Expected Shortfall of the logistic distribution: Nadarajah, Zhang and Chan (2014), as above.

    # Logistic variance is b**2*pi**2/3, so the scale is fitted to the (sample) variance.
    scale = np.sqrt(3 * returns.std(ddof=1) ** 2 / np.pi**2)

    return -scale * np.log(((1 - alpha) ** (1 - 1 / alpha)) / alpha) + returns.mean()


def get_cvar_cornish_fisher(
    returns: pd.Series | pd.DataFrame, alpha: float
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Cornish-Fisher (modified) Conditional Value at Risk (CVaR) of returns: the
    average return below the Cornish-Fisher quantile, which corrects the gaussian quantile for
    the skewness and fat tails of the returns.

    The modified Expected Shortfall of Boudt, Peterson and Croux (2008) takes the Cornish-Fisher
    quantile h of the standardized returns (the one behind `var_model.get_var_cornish_fisher`)
    and averages the standardized returns below it under the second order Edgeworth expansion
    of their density, the density that belongs to the same skewness and excess kurtosis. The
    integral has a closed form, so no numerical integration is needed. Since a loss beyond the
    VaR can never be smaller than the VaR itself, the CVaR is capped at the Cornish-Fisher VaR
    where the expansion would give a smaller tail loss, which can happen for strongly skewed or
    very fat-tailed returns, where the expansion is no longer a valid distribution (Maillard,
    2012).

    The formula is as follows:

    - h = z + (z^2 - 1) * S / 6 + (z^3 - 3 * z) * K / 24 - (2 * z^3 - 5 * z) * S^2 / 36
    - E = phi(h) * (1 + h^3 * S / 6 + (h^6 - 9 * h^4 + 9 * h^2 + 3) * S^2 / 72 + (h^4 - 2 * h^2 - 1) * K / 24) / alpha
    - CVaR = Mean - Std * max(E, -h)

    Where z is the gaussian quantile at `alpha`, phi the standard normal density, S the
    skewness, K the excess (Fisher) kurtosis and Mean and Std the mean and the sample standard
    deviation (with $$n - 1$$ in the denominator) of `returns`. E is the expected standardized
    loss below h under the Edgeworth density, and -h the standardized Cornish-Fisher VaR. With
    S = K = 0 the CVaR is the gaussian CVaR (`get_cvar_gaussian`), and for negatively skewed,
    fat-tailed returns it shows more tail risk (a more negative CVaR).

    Also known as: modified CVaR, modified Expected Shortfall, mES.

    For more information about the method, see the following papers:

    - Boudt, K., Peterson, B.G., & Croux, C. (2008). "Estimation and decomposition of downside
    risk for portfolios with non-normal returns." Journal of Risk, 11(2), 79-103.
    - Cornish, E.A., & Fisher, R.A. (1938). "Moments and Cumulants in the Specification
    of Distributions." Revue de l'Institut International de Statistique, 5(4), 307-320.
    - Maillard, D. (2012). "A User's Guide to the Cornish Fisher Expansion." SSRN
    Working Paper 1997178.

    Referenced against:
    - PerformanceAnalytics (R), ES: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/PortfolioRisk.R#L156

    Args:
        returns (pd.Series | pd.DataFrame): A Series or Dataframe of returns.
        alpha (float): The tail probability (e.g., 0.05 for the 95% confidence level).

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
        otherwise as pd.Series or pd.DataFrame with time as index.

    Notes:
        PerformanceAnalytics' ES (method "modified", operational) computes the same formula
        with the moment estimators: the standard deviation with n in the denominator and the
        skewness and kurtosis from the population moments. This function uses the sample
        standard deviation and the bias-corrected skewness and excess kurtosis, the same
        estimators as `var_model.get_var_cornish_fisher`, so the two differ slightly on short
        samples and agree as the sample grows.
    """
    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_cornish_fisher(returns.loc[sub_period], alpha)
            period_data.name = sub_period

            if not period_data.empty:
                period_data_list.append(period_data)

        value_at_risk = concat_periods(
            period_data_list, returns.columns, periods[:0], axis=1
        )

        return value_at_risk.T

    z = stats.norm.ppf(alpha)
    skewness = risk_model.get_skewness(returns)
    excess_kurtosis = risk_model.get_kurtosis(returns, fisher=True)

    h = (
        z
        + (z**2 - 1) * skewness / 6
        + (z**3 - 3 * z) * excess_kurtosis / 24
        - (2 * z**3 - 5 * z) * (skewness**2) / 36
    )

    # Closed form of -INTEGRAL(-inf, h) x * f(x) dx with f the Edgeworth density phi(x) * (1 + S/6 He3 + K/24 He4 + S^2/72 He6), Boudt, Peterson and Croux (2008).  # noqa: E501
    expected_loss = (
        stats.norm.pdf(h)
        * (
            1
            + h**3 * skewness / 6
            + (h**6 - 9 * h**4 + 9 * h**2 + 3) * skewness**2 / 72
            + (h**4 - 2 * h**2 - 1) * excess_kurtosis / 24
        )
        / alpha
    )

    # The tail loss is at least the VaR (-h), as in PerformanceAnalytics' operational ES.
    standardized_loss = np.maximum(expected_loss, -h)

    conditional_value_at_risk = returns.mean() - returns.std(ddof=1) * standardized_loss

    if isinstance(returns, pd.DataFrame):
        return pd.Series(conditional_value_at_risk, index=returns.columns)

    return float(conditional_value_at_risk)


def get_cvar_evt(
    returns: pd.Series | pd.DataFrame,
    alpha: float,
    threshold_percentile: float = 0.90,
    warn: bool = True,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Conditional Value at Risk (CVaR) of returns based on Extreme Value Theory
    (EVT): the average loss beyond the VaR under a distribution fitted to the extreme losses.

    It uses the same Generalized Pareto Distribution (GPD) Peak-over-Threshold fit as
    `var_model.get_var_evt`.

    Because the GPD has a closed-form mean above the threshold, the Expected Shortfall can be
    derived analytically from the same fitted shape ($$xi$$), scale ($$sigma$$) and threshold (u) used
    for the EVT VaR, rather than needing a separate simulation or numerical integration step:

    - ES = VaR / (1 - xi) + (sigma - xi * u) / (1 - xi)

    Where VaR is the EVT VaR as a positive loss (`var_model.get_gpd_tail_loss`, with the
    exponential limit at $$xi = 0$$, where the ES is VaR + sigma). This is only valid for a shape
    parameter $$xi < 1$$; for $$xi >= 1$$ the GPD's mean (and hence its Expected Shortfall) is
    infinite, so NaN is returned for that column instead, with a logged warning.
    Since the Expected Shortfall averages over all losses beyond the VaR threshold, `abs(CVaR)`
    is always at least as large as `abs(VaR)` for the same `alpha`.

    For more information about the method, see the following paper:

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
        above the threshold, for which the CVaR is NaN (see `var_model.fit_gpd_tail`).
        Defaults to True.

    Returns:
        pd.Series | pd.DataFrame: CVaR values as float if returns is a pd.Series,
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
        var_model.warn_too_few_exceedances(returns, threshold_percentile)

    if (
        isinstance(returns, pd.DataFrame)
        and returns.index.nlevels == MULTI_PERIOD_INDEX_LEVELS
    ):
        periods = returns.index.get_level_values(0).unique()
        period_data_list = []

        for sub_period in periods:
            period_data = get_cvar_evt(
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

    shape, scale, threshold, exceedance_probability = var_model.fit_gpd_tail(
        returns, threshold_percentile
    )
    var_model.validate_evt_alpha(
        alpha,
        threshold_percentile,
        exceedance_probability,
        var_model.get_tail_share(returns, threshold),
    )

    value_at_risk_loss = var_model.get_gpd_tail_loss(
        threshold, shape, scale, exceedance_probability, alpha
    )

    # Closed-form GPD Expected Shortfall (McNeil & Frey, 2000), undefined at shape >= 1.
    with np.errstate(invalid="ignore", divide="ignore"):
        expected_shortfall_loss = np.where(
            shape < 1,
            value_at_risk_loss / (1 - shape)
            + (scale - shape * threshold) / (1 - shape),
            np.nan,
        )

    infinite_mean = returns.columns[shape >= 1]
    if warn and not infinite_mean.empty:
        logger.warning(
            "The Generalized Pareto shape of %s is 1 or more, so the tail has no mean and the Extreme Value "  # noqa: E501
            "Theory CVaR is NaN. The EVT VaR still exists.",
            ", ".join(map(str, infinite_mean)),
        )

    conditional_value_at_risk = -expected_shortfall_loss

    return pd.Series(conditional_value_at_risk, index=returns.columns)


def get_cvar_garch(
    returns: pd.Series | pd.DataFrame,
    alpha: float,
    window_size: int | None = None,
    refit_every: int = 21,
    method: str = "garch",
    distribution: str = "normal",
    filtered: bool = False,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the conditional Conditional Value at Risk (CVaR, expected shortfall) of returns
    from a GARCH-family model: the average of the model's distribution of the next return
    below its alpha quantile, given today's volatility.

    The formula is as follows:

    - CVaR(t+1) = Mu + Volatility(t+1) * ES_F(alpha)

    Where $$ES_F(alpha)$$, the expected value of z given that z is at most the alpha quantile of F, is
    the expected shortfall of the standardized innovations z, Mu and $$Volatility(t+1)$$ are the
    constant mean and the one-step volatility forecast of the fitted model and F the
    distribution function of its standardized innovations (see
    `var_model.get_var_garch`, which also describes `window_size` and `refit_every`). The
    filtered historical simulation replaces $$ES_F(alpha)$$ with the mean of the standardized
    residuals at or below their empirical alpha quantile (Barone-Adesi, Giannopoulos and Vosper
    1999).

    For more information, see the following paper:

    - McNeil, A.J. and Frey, R. (2000). "Estimation of Tail-Related Risk Measures for
    Heteroscedastic Financial Time Series: An Extreme Value Approach." Journal of Empirical
    Finance, 7(3-4), 271-300.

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
        filtered (bool, optional): Whether to use the empirical tail of the standardized
            residuals (filtered historical simulation). Defaults to False.

    Returns:
        pd.Series | pd.DataFrame | float: The CVaR of the next period, shaped as the VaR of
        `var_model.get_var_garch`.
    """
    return var_model.get_var_garch(
        returns,
        alpha,
        window_size,
        refit_every,
        method,
        distribution,
        expected_shortfall=True,
        filtered=filtered,
    )


# The halvings of the bisection of the higher moment coherent risk: the bracket shrinks below
# the spacing of floats long before, see get_higher_moment_coherent_risk_samples.
HIGHER_MOMENT_BISECTIONS = 200


def get_higher_moment_coherent_risk_samples(
    samples: np.ndarray, order: float, alpha: float
) -> np.ndarray:
    """
    Calculate the Higher Moment Coherent Risk (HMCR) of every row of an array of returns
    without missing values: the tail loss that weighs the deepest losses more, as
    `get_higher_moment_coherent_risk` reports it.

    With the losses L = -Return, X = L - ζ and the mean over the n returns of a row:

    - HMCR = min over ζ of ζ + (1 / alpha) * (mean(max(X, 0)^order))^(1 / order)
    - dHMCR / dζ = 1 - (1 / alpha) * mean(max(X, 0)^(order - 1)) / mean(max(X, 0)^order)^((order - 1) / order)

    The objective is convex in ζ, so its derivative rises with ζ and the minimum is where it
    changes sign, found by bisection on all rows at once. Above the largest loss the objective is
    ζ itself, so the minimum is at most the largest loss. As the norm is at least the mean
    (Lyapunov), the objective lies above mean(L) / alpha + ζ * (1 - 1 / alpha), which exceeds the
    largest loss below ζ = (mean(L) - alpha * max(L)) / (1 - alpha): the bracket starts at the
    lower of that and the smallest loss. Just below the largest loss (a single one) the derivative
    is 1 - n^(-1 / order) / alpha, so with n^(-1 / order) >= alpha the minimum is the largest loss.

    Args:
        samples (np.ndarray): The returns, one sample per row.
        order (float): The order p of the moment, at least 1 (1 gives the Conditional Value at
            Risk of Rockafellar and Uryasev, 2 the coherent second moment).
        alpha (float): The tail probability, between 0 and 1.

    Returns:
        np.ndarray: The HMCR of every row as a return, negative for a loss.
    """
    losses = -samples
    largest = losses.max(axis=1)
    lower = np.minimum(
        losses.min(axis=1), (losses.mean(axis=1) - alpha * largest) / (1 - alpha)
    )
    upper = largest.astype(float)

    def objective(threshold: np.ndarray) -> np.ndarray:
        excess = np.maximum(losses - threshold[:, None], 0)

        return threshold + np.mean(excess**order, axis=1) ** (1 / order) / alpha

    for _ in range(HIGHER_MOMENT_BISECTIONS):
        middle = (lower + upper) / 2

        # Every bracket is down to neighbouring floats.
        if np.all((middle == lower) | (middle == upper)):
            break

        excess = np.maximum(losses - middle[:, None], 0)
        moment = np.mean(excess**order, axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            lower_moment = (
                np.mean(excess > 0, axis=1)
                if order == 1
                else np.mean(excess ** (order - 1), axis=1)
            )
            slope = 1 - lower_moment / moment ** ((order - 1) / order) / alpha

        # No loss above the threshold: the objective is the threshold itself, rising.
        slope = np.where(moment > 0, slope, 1.0)
        falling = slope < 0
        lower = np.where(falling, middle, lower)
        upper = np.where(falling, upper, middle)

    return -np.minimum(objective(lower), objective(upper))


def get_higher_moment_coherent_risk(
    returns: pd.Series | pd.DataFrame,
    order: float = 2,
    alpha: float = 0.05,
    window_size: int | None = None,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Higher Moment Coherent Risk (HMCR) of returns (Krokhmal 2007): a tail loss
    like the Conditional Value at Risk that weighs the deepest losses more.

    The coherent risk measure extends the Conditional Value at Risk from the first to a higher
    moment of the losses beyond a threshold:

    - HMCR = min over ζ of ζ + (1 / alpha) * (mean(max(-Return - ζ, 0)^order))^(1 / order)

    With an order of 1 it is the Conditional Value at Risk of Rockafellar and Uryasev (2002),
    with an order of 2 the coherent second moment (CSM). A higher order weighs the deepest losses more, so
    the HMCR rises with the order towards the worst loss. The mean runs over the n returns, so
    the measure does not depend on the length of the sample, see
    `get_higher_moment_coherent_risk_samples` for the minimization.

    For more information see:

    - Krokhmal, P.A. (2007). "Higher Moment Coherent Risk Measures." Quantitative Finance,
    7(4), 373-387.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or DataFrame of returns, optionally with
            a (period, date) index.
        order (float, optional): The order p of the moment, at least 1. Defaults to 2.
        alpha (float, optional): The tail probability. Defaults to 0.05.
        window_size (int | None, optional): The size of the rolling window. Defaults to None.

    Returns:
        pd.Series | pd.DataFrame | float: The HMCR as a return, negative for a loss.
    """
    validate_alpha(alpha)
    if order < 1:
        raise InvalidArgumentError("The order must be at least 1.")

    return risk_model.apply_to_observations(
        returns,
        lambda samples: get_higher_moment_coherent_risk_samples(samples, order, alpha),
        window_size,
    )


def get_expected_quadratic_shortfall_samples(
    samples: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Calculate the Expected Quadratic Shortfall (EQS) of every row of an array of returns
    without missing values: the average squared loss in the tail, as
    `get_expected_quadratic_shortfall` reports it.

    The minimum of the Rockafellar and Uryasev (2002) form over ζ is the average of the alpha
    share of the largest squared losses, counting the squared loss at the boundary with the
    fraction of it inside the tail:

    - EQS = (Σ_{i <= k} S_(i) + (n * alpha - k) * S_(k + 1)) / (n * alpha)

    Where $$S_1$$, $$S_2$$ and onwards are the squared losses $$max(-Return, 0)^2$$ in descending
    order and $$k = floor(n * alpha)$$.

    Args:
        samples (np.ndarray): The returns, one sample per row.
        alpha (float): The tail probability, between 0 and 1.

    Returns:
        np.ndarray: The EQS of every row, in squared returns and positive.
    """
    squared_losses = -np.sort(-np.maximum(-samples, 0) ** 2, axis=1)
    tail = samples.shape[1] * alpha
    whole = int(np.floor(tail))
    boundary = squared_losses[:, min(whole, samples.shape[1] - 1)]

    return (squared_losses[:, :whole].sum(axis=1) + (tail - whole) * boundary) / tail


def get_expected_quadratic_shortfall(
    returns: pd.Series | pd.DataFrame,
    alpha: float = 0.05,
    window_size: int | None = None,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the Expected Quadratic Shortfall (EQS) of returns: the average squared loss in
    the worst alpha share of the periods, the Conditional Value at Risk of the squared losses.

    It takes the Rockafellar and Uryasev (2002) form:

    - EQS = min over ζ of ζ + (1 / (n * alpha)) * Σ max(max(-Return, 0)^2 - ζ, 0)

    It is the average of the alpha share of the largest squared losses, so it weighs a loss by
    its square, as a semi-variance does, but only in the tail. Gains count as no loss. It is
    convex and monotone in the losses, so it suits a portfolio objective, but it is not a
    coherent measure: it scales with the square of the position and does not shift with cash.
    Its square root is a tail root mean square loss on the scale of the returns.

    Args:
        returns (pd.Series | pd.DataFrame): A Series or DataFrame of returns, optionally with
            a (period, date) index.
        alpha (float, optional): The tail probability. Defaults to 0.05.
        window_size (int | None, optional): The size of the rolling window. Defaults to None.

    Returns:
        pd.Series | pd.DataFrame | float: The EQS in squared returns, positive.
    """
    validate_alpha(alpha)

    return risk_model.apply_to_observations(
        returns,
        lambda samples: get_expected_quadratic_shortfall_samples(samples, alpha),
        window_size,
    )
