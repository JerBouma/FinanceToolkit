"""Time Series Transform Module"""

__docformat__ = "google"

import functools
import inspect
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import (
    apply_over_trading_days,
    get_days_without_values,
)
from financetoolkit.utilities.error_model import InvalidArgumentError, join_options

logger = logger_model.get_logger()

# Each step with whether its window is required, optional (with its default) or not taken.
REQUIRED = "required"
NO_WINDOW = "none"
TRANSFORM_STEPS: dict[str, object] = {
    "sma": REQUIRED,
    "ema": REQUIRED,
    "wma": REQUIRED,
    "median": REQUIRED,
    "sum": REQUIRED,
    "std": REQUIRED,
    "min": REQUIRED,
    "max": REQUIRED,
    "zscore": REQUIRED,
    "percentile": REQUIRED,
    "minmax": REQUIRED,
    "skew": REQUIRED,
    "kurt": REQUIRED,
    "annualize": REQUIRED,
    "diff": 1,
    "pct_change": 1,
    "log_diff": 1,
    "yoy": NO_WINDOW,
    "yoy_diff": NO_WINDOW,
    "shift": 1,
    "log": NO_WINDOW,
    "reciprocal": NO_WINDOW,
    "cumsum": NO_WINDOW,
    "compound": NO_WINDOW,
    "drawdown": NO_WINDOW,
    "deseasonalize": NO_WINDOW,
    "stl_trend": NO_WINDOW,
    "stl_seasonal": NO_WINDOW,
    "hp_trend": None,
    "hp_cycle": None,
    "hamilton_trend": None,
    "hamilton_cycle": None,
    "bn_trend": None,
    "bn_cycle": None,
    "bk_cycle": NO_WINDOW,
    "cf_cycle": NO_WINDOW,
}

# Ravn and Uhlig (2002): the smoothing of 1,600 for quarterly data scaled by the fourth power
# of the number of periods per quarter, which gives 6.25 for yearly and 129,600 for monthly data.
HP_QUARTERLY_LAMBDA = 1600

# Hamilton (2018): the cycle is the error of a forecast two years ahead from the last year of
# values (8 and 4 quarters, 24 and 12 months), in periods per year.
HAMILTON_YEARS_AHEAD = 2

# Kamber, Morley and Wong (2018): the BN filter imposes a signal-to-noise ratio of 0.25 (trend
# shocks explain a quarter of the forecast error variance of quarterly growth) on an AR(12);
# yearly data takes three years of lags.
BEVERIDGE_NELSON_SIGNAL_TO_NOISE = 0.25
BEVERIDGE_NELSON_LAGS = 12
BEVERIDGE_NELSON_YEARS = 3

# Baxter and King (1999): business cycles last 1.5 to 8 years (6 to 32 quarters), filtered with
# 3 years of values on each side (12 quarters); yearly data keeps a band of 2 to 8 years.
BAND_PASS_SHORTEST_YEARS = 1.5
BAND_PASS_LONGEST_YEARS = 8
BAXTER_KING_YEARS_EACH_SIDE = 3
BAND_PASS_SHORTEST_PERIODS = 2


def parse_transform(
    transform: str | list[str] | None,
) -> list[tuple[str, float | None]]:
    """
    Read the steps of a transform: "sma:12", ["log", "diff"] or "`pct_change`:3,annualize:3".

    Args:
        transform (str | list[str] | None): The steps, as a list or one text separated by
            commas, each a step name optionally followed by a colon and its window.

    Returns:
        list[tuple[str, float | None]]: Each step with its window, or None where the step
        takes none or uses its default.

    Raises:
        InvalidArgumentError: When a step is unknown, misses its window or has an invalid one.
    """
    if transform is None:
        return []

    texts = transform.split(",") if isinstance(transform, str) else list(transform)
    steps: list[tuple[str, float | None]] = []

    for text in texts:
        name, _, window_text = str(text).strip().partition(":")
        name = name.strip().lower()

        if not name:
            continue

        if name not in TRANSFORM_STEPS:
            raise InvalidArgumentError(
                f"Unknown transform step {name!r}. Options are: "
                f"{join_options(TRANSFORM_STEPS)}, each optionally followed by a window, "
                "such as 'sma:12'."
            )

        rule = TRANSFORM_STEPS[name]
        window: float | None = None

        if window_text.strip():
            if rule == NO_WINDOW:
                raise InvalidArgumentError(
                    f"The transform step {name!r} takes no window, so pass it as {name!r}."
                )
            try:
                window = float(window_text)
            except ValueError as error:
                raise InvalidArgumentError(
                    f"The window of the transform step {name!r} must be a number, "
                    f"not {window_text.strip()!r}."
                ) from error
            # The Hodrick-Prescott smoothing and the Beveridge-Nelson signal-to-noise ratio are
            # positive numbers; every other window counts periods.
            fractional = name.startswith(("hp_", "bn_"))
            if window <= 0 or (not fractional and window != int(window)):
                raise InvalidArgumentError(
                    f"The window of the transform step {name!r} must be a positive "
                    f"{'number' if fractional else 'whole number'}, not {window_text.strip()}."
                )
        elif rule == REQUIRED:
            raise InvalidArgumentError(
                f"The transform step {name!r} needs a window, such as '{name}:12'."
            )
        elif isinstance(rule, int):
            window = rule

        steps.append((name, window))

    return steps


def get_hodrick_prescott_trend(series: pd.Series, smoothing: float) -> pd.Series:
    """
    Calculate the Hodrick-Prescott trend: the smooth path that trades closeness to the series
    against changes in its slope.

    The trend τ minimises Σ(yₜ - τₜ)² + λ Σ((τₜ₊₁ - τₜ) - (τₜ - τₜ₋₁))², which is the solution
    of a linear system with a banded matrix. The filter is two-sided: every value of the trend
    uses observations after it, so the last values change as new data arrives.

    The formula is as follows, with τ the trend, y the series, I the identity and D the
    ($$n - 2$$) by n second-difference matrix:

    - (I + lambda * D' * D) * tau = y

    Reference: Hodrick, R. J., & Prescott, E. C. (1997). "Postwar U.S. Business Cycles: An
    Empirical Investigation." Journal of Money, Credit and Banking, 29(1), 1-16. The smoothing
    per frequency follows Ravn, M. O., & Uhlig, H. (2002). "On Adjusting the Hodrick-Prescott
    Filter for the Frequency of Observations." The Review of Economics and Statistics, 84(2),
    371-376.

    Referenced against:
    - statsmodels, hpfilter: https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/tsa/filters/hp_filter.py#L10

    Args:
        series (pd.Series): The values, in time order.
        smoothing (float): The smoothing λ (1,600 for quarterly data).

    Returns:
        pd.Series: The trend on the dates with a value; dates without a value stay missing,
        and the values around a gap are filtered as if they were adjacent.

    As an example:

    ```python
    import pandas as pd

    from financetoolkit.utilities import transform_model

    series = pd.Series([1.0, 2.0, 4.0, 3.0, 5.0, 6.0, 8.0, 7.0])

    transform_model.get_hodrick_prescott_trend(series, 1600).round(4)
    ```

    Which returns:

    |    |      0 |
    |---:|-------:|
    |  0 | 1.1662 |
    |  1 | 2.119  |
    |  2 | 3.0716 |
    |  3 | 4.024  |
    |  4 | 4.9766 |
    |  5 | 5.929  |
    |  6 | 6.881  |
    |  7 | 7.8326 |
    """
    values = series.dropna()
    trend = pd.Series(np.nan, index=series.index, dtype=float)

    # Fewer than three values have no second difference to penalise, so the trend is the data.
    if len(values) < 3:  # noqa: PLR2004
        trend.loc[values.index] = values.to_numpy(dtype=float)
        return trend

    count = len(values)
    second_difference = sparse.diags(
        [np.ones(count - 2), -2 * np.ones(count - 2), np.ones(count - 2)],
        [0, 1, 2],
        shape=(count - 2, count),
    )
    system = sparse.eye(count) + smoothing * (second_difference.T @ second_difference)
    trend.loc[values.index] = spsolve(system.tocsc(), values.to_numpy(dtype=float))

    return trend


def get_hamilton_trend(series: pd.Series, horizon: int, lags: int) -> pd.Series:
    """
    Calculate the Hamilton trend: the value of a series that its last values predicted
    `horizon` periods earlier, so the cycle (the series minus it) is the part that could not
    have been foreseen.

    Hamilton (2018) proposes it instead of the Hodrick-Prescott filter, which creates cycles
    that are not in the data and revises its end points as data arrives. The regression only
    looks back, so the trend at a date uses no later values, apart from the coefficients that
    every new observation re-estimates.

    The formula is as follows, with h = `horizon` and p = `lags`:

    - y_{t+h} = beta_0 + sum(j=1..p, beta_j * y_{t-j+1}) + v_{t+h}
    - Trend_{t+h} = hat(y_{t+h})
    - Cycle_{t+h} = v_{t+h}

    The first line is fitted by least squares, the trend is its fitted value and the cycle
    its residual; the first $$h + p - 1$$ dates have none. For quarterly data $$h = 8$$ and $$p = 4$$,
    two years ahead from the last year of values.

    Reference: Hamilton, J.D. (2018). "Why You Should Never Use the Hodrick-Prescott Filter."
    The Review of Economics and Statistics, 100(5), 831-843.

    Referenced against:
    - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        series (pd.Series): The values, in time order.
        horizon (int): The periods ahead h.
        lags (int): The number of values p the prediction uses.

    Returns:
        pd.Series: The trend on the dates with a value and a prediction.
    """
    values = series.dropna()
    trend = pd.Series(np.nan, index=series.index, dtype=float)
    data = values.to_numpy(dtype=float)
    dates = np.arange(lags - 1, len(data) - horizon)

    # The regression needs more observations than its p + 1 coefficients.
    if len(dates) <= lags + 1:
        return trend

    design = np.column_stack(
        [np.ones(len(dates))] + [data[dates - lag] for lag in range(lags)]
    )
    coefficients, *_ = np.linalg.lstsq(design, data[dates + horizon], rcond=None)
    trend.loc[values.index[dates + horizon]] = design @ coefficients

    return trend


def get_beveridge_nelson_trend(
    series: pd.Series, signal_to_noise: float | None, lags: int
) -> pd.Series:
    """
    Calculate the Beveridge-Nelson trend: the level the series is expected to reach once the
    expected growth above or below its average has played out, so the cycle (the series minus
    it) is the part expected to disappear.

    Beveridge and Nelson (1981) define the trend as the long-horizon forecast of the series
    minus the drift; with an autoregression of the growth the forecast follows in closed form.
    Kamber, Morley and Wong (2018) impose a signal-to-noise ratio $$delta$$, the share of the variance
    of one-period forecast errors that is a shock to the trend, through the sum of the
    autoregressive coefficients, which turns the small and noisy cycle of a freely estimated
    autoregression into a persistent one of business cycle size (the "BN filter").

    The formula is as follows, with $$mu$$ the average growth, $$delta$$ the signal-to-noise ratio,
    $$X_t$$ the vector of $$x_t$$ and its lags down to $$x(t-p+1)$$, $$e_1$$ the first unit vector and F
    the companion matrix of the autoregression:

    - x_t = Delta y_t - mu
    - x_t = sum(j=1..p, phi_j * x_{t-j}) + e_t
    - x_t - rho * x_{t-1} = sum(j=1..p-1, psi_j * Delta x_{t-j}) + e_t
    - rho = 1 - 1 / sqrt(delta)
    - rho = sum(j=1..p, phi_j)
    - psi_j = -sum(i=j+1..p, phi_i)
    - Cycle_t = -e_1' * F * (I - F)^(-1) * X_t
    - Trend_t = y_t - Cycle_t

    The values of x before the first one are backcast at the average ($$x_t = 0$$), as Kamber,
    Morley and Wong (2018) do. Without δ the second line is fitted by least squares; with δ
    the third (the Dickey-Fuller form) is, with ρ set by the fourth line, and the fifth and
    sixth lines give the coefficients φ_j back. The cycle is minus the expected growth above
    average over every later period, and the trend is missing on the first date, which has
    no growth.

    References:
    - Beveridge, S. and Nelson, C.R. (1981). "A New Approach to Decomposition of Economic Time
      Series into Permanent and Transitory Components with Particular Attention to Measurement
      of the 'Business Cycle'." Journal of Monetary Economics, 7(2), 151-174.
    - Kamber, G., Morley, J. and Wong, B. (2018). "Intuitive and Reliable Estimates of the
      Output Gap from a Beveridge-Nelson Filter." The Review of Economics and Statistics,
      100(3), 550-566.

    Kamber, Morley and Wong (2018) estimate the coefficients with a shrinkage prior
    φ*ⱼ ~ N(0, 0.5 / j²) on the second and later lags; this fit is the least squares (conditional
    maximum likelihood) estimate the paper names as the alternative, so with many lags on a
    short series the cycle can be somewhat noisier.

    Args:
        series (pd.Series): The values, in time order, such as the log of real GDP.
        signal_to_noise (float | None): The signal-to-noise ratio δ, or None for the
            autoregression without a restriction.
        lags (int): The order p of the autoregression of the growth.

    Returns:
        pd.Series: The trend on the dates with a value.
    """
    values = series.dropna()
    trend = pd.Series(np.nan, index=series.index, dtype=float)
    growth = np.diff(values.to_numpy(dtype=float))

    # The regression needs more observations than its p coefficients.
    if len(growth) <= 2 * lags + 1:
        return trend

    deviations = np.concatenate([np.zeros(lags), growth - growth.mean()])
    dates = np.arange(lags, len(deviations))
    lagged = np.column_stack([deviations[dates - lag] for lag in range(1, lags + 1)])

    if signal_to_noise is None:
        coefficients, *_ = np.linalg.lstsq(lagged, deviations[dates], rcond=None)
    else:
        persistence = 1 - 1 / np.sqrt(signal_to_noise)
        # Δxₜ₋ⱼ = xₜ₋ⱼ - xₜ₋ⱼ₋₁ for j = 1, ..., p - 1, from the lagged columns.
        changes = lagged[:, :-1] - lagged[:, 1:]
        differenced, *_ = np.linalg.lstsq(
            changes, deviations[dates] - persistence * lagged[:, 0], rcond=None
        )
        # Back from the Dickey-Fuller form: φ₁ = ρ + φ*₁, φⱼ = φ*ⱼ - φ*ⱼ₋₁ and φₚ = -φ*ₚ₋₁.
        padded = np.concatenate([[0.0], differenced, [0.0]])
        coefficients = padded[1:] - padded[:-1]
        coefficients[0] += persistence

    companion = np.zeros((lags, lags))
    companion[0] = coefficients
    companion[1:, :-1] = np.eye(lags - 1)
    loading = (companion @ np.linalg.inv(np.eye(lags) - companion))[0]

    # Xₜ for every date with a growth value: the current deviation and the p - 1 before it.
    states = np.column_stack(
        [deviations[lags - lag : len(deviations) - lag] for lag in range(lags)]
    )
    trend.loc[values.index[1:]] = values.to_numpy(dtype=float)[1:] + states @ loading

    return trend


def get_band_pass_weights(count: int, shortest: float, longest: float) -> np.ndarray:
    """
    The weights of the ideal band-pass filter, which keeps the cycles between `shortest` and
    `longest` periods: B₀ = (b - a) / π and Bⱼ = (sin(jb) - sin(ja)) / (πj), with a = 2π / longest
    and b = 2π / shortest.

    Args:
        count (int): The number of weights, B₀ to B₍count - 1₎.
        shortest (float): The shortest cycle kept, in periods.
        longest (float): The longest cycle kept, in periods.

    Returns:
        np.ndarray: The weights B₀ to B₍count - 1₎.
    """
    low_frequency, high_frequency = 2 * np.pi / longest, 2 * np.pi / shortest
    lags = np.arange(1, count)

    return np.r_[
        (high_frequency - low_frequency) / np.pi,
        (np.sin(high_frequency * lags) - np.sin(low_frequency * lags)) / (np.pi * lags),
    ]


def get_baxter_king_cycle(
    series: pd.Series, shortest: float, longest: float, each_side: int
) -> pd.Series:
    """
    Calculate the Baxter-King cycle: the part of a series that moves in cycles between a
    shortest and longest length, by a symmetric moving average that approximates the ideal
    band-pass filter.

    The weights are those of the ideal filter cut off at `each_side` values on each side and
    shifted so they add up to zero, which removes a trend up to a quadratic one. The first and
    last `each_side` dates have no cycle.

    The formula is as follows, with K = `each_side` and $$B_j$$ the ideal band-pass weights (see
    `get_band_pass_weights`):

    - Cycle_t = sum(j=-K..K, a_j * y_{t-j})
    - a_j = B_j - theta
    - theta = sum(j=-K..K, B_j) / (2 * K + 1)
    - B_{-j} = B_j

    For quarterly data the cycles kept are 6 to 32 quarters with $$K = 12$$.

    Reference: Baxter, M. and King, R.G. (1999). "Measuring Business Cycles: Approximate
    Band-Pass Filters for Economic Time Series." The Review of Economics and Statistics,
    81(4), 575-593.

    Referenced against:
    - statsmodels, bkfilter: https://www.statsmodels.org/stable/generated/statsmodels.tsa.filters.bk_filter.bkfilter.html

    Args:
        series (pd.Series): The values, in time order.
        shortest (float): The shortest cycle kept, in periods.
        longest (float): The longest cycle kept, in periods.
        each_side (int): The values K on each side of the moving average.

    Returns:
        pd.Series: The cycle on the dates with K values on each side.
    """
    values = series.dropna()
    cycle = pd.Series(np.nan, index=series.index, dtype=float)

    if len(values) <= 2 * each_side:
        return cycle

    weights = get_band_pass_weights(each_side + 1, shortest, longest)
    weights = np.r_[weights[:0:-1], weights]
    weights -= weights.mean()
    filtered = np.convolve(values.to_numpy(dtype=float), weights, mode="valid")
    cycle.loc[values.index[each_side : len(values) - each_side]] = filtered

    return cycle


def get_christiano_fitzgerald_cycle(
    series: pd.Series, shortest: float, longest: float
) -> pd.Series:
    """
    Calculate the Christiano-Fitzgerald cycle: the part of a series that moves in cycles
    between a shortest and longest length, by the asymmetric filter that best approximates the
    ideal band-pass filter when the series is a random walk.

    Every date uses all observations, with the weights of the ideal filter for the nearby
    ones and the rest of the weight on the first and last observation, so it has a cycle at
    every date (unlike Baxter-King) at the cost of revisions to the last values. The drift is
    removed first, as Christiano and Fitzgerald recommend for a random walk with drift.

    The formula is as follows, for $$t = 1$$ to T, with z the series without its drift, $$B_j$$ the
    ideal band-pass weights (see `get_band_pass_weights`) and C the weights of the first and
    last values:

    - z_t = y_t - (t - 1) * (y_T - y_1) / (T - 1)
    - Cycle_t = B_0 * z_t + sum(j=1..T-t-1, B_j * z_{t+j}) + C_{T-t} * z_T + sum(j=1..t-2, B_j * z_{t-j}) +
      C_{t-1} * z_1
    - C_{T-t} = -B_0 / 2 - sum(j=1..T-t-1, B_j)
    - C_{t-1} = -(B_0 + sum(j=1..T-t-1, B_j) + C_{T-t} + sum(j=1..t-2, B_j))

    The last line makes all weights add up to zero. For quarterly data the cycles kept are 6
    to 32 quarters.

    Reference: Christiano, L.J. and Fitzgerald, T.J. (2003). "The Band Pass Filter."
    International Economic Review, 44(2), 435-465.

    Referenced against:
    - statsmodels, cffilter: https://www.statsmodels.org/stable/generated/statsmodels.tsa.filters.cf_filter.cffilter.html

    Args:
        series (pd.Series): The values, in time order.
        shortest (float): The shortest cycle kept, in periods.
        longest (float): The longest cycle kept, in periods.

    Returns:
        pd.Series: The cycle on the dates with a value.
    """
    values = series.dropna()
    cycle = pd.Series(np.nan, index=series.index, dtype=float)
    count = len(values)

    if count < 3:  # noqa: PLR2004
        return cycle

    data = values.to_numpy(dtype=float)
    data = data - np.arange(count) * (data[-1] - data[0]) / (count - 1)
    weights = get_band_pass_weights(count, shortest, longest)
    # Partial sums S(k) = B₁ + ... + Bₖ, with S(0) = 0.
    partial = np.r_[0.0, np.cumsum(weights[1:])]
    filtered = np.empty(count)

    for t in range(count):
        ahead = max(count - 2 - t, 0)
        behind = max(t - 1, 0)
        last_weight = -weights[0] / 2 - partial[ahead]
        first_weight = -(weights[0] + partial[ahead] + last_weight + partial[behind])
        filtered[t] = (
            weights[0] * data[t]
            + weights[1 : ahead + 1] @ data[t + 1 : t + 1 + ahead]
            + last_weight * data[-1]
            + weights[1 : behind + 1] @ data[1:t][::-1]
            + first_weight * data[0]
        )

    cycle.loc[values.index] = filtered

    return cycle


def default_hp_smoothing(dataset: pd.Series | pd.DataFrame) -> float:
    """
    The Hodrick-Prescott smoothing for the frequency of a dataset's periods (Ravn and Uhlig).

    Args:
        dataset (pd.Series | pd.DataFrame): The dataset with periods as its index.

    Returns:
        float: 6.25 for yearly, 1,600 for quarterly, 129,600 for monthly and 45,697,600 for
        weekly periods.

    Raises:
        InvalidArgumentError: For daily or other periods, which need the smoothing given.
    """
    return HP_QUARTERLY_LAMBDA * (periods_in_a_year(dataset, "hp_trend") / 4) ** 4


def periods_in_a_year(dataset: pd.Series | pd.DataFrame, step: str) -> int:
    """
    The number of periods in a year of a dataset indexed by yearly, quarterly, monthly or
    weekly periods.

    Args:
        dataset (pd.Series | pd.DataFrame): The dataset with periods as its index.
        step (str): The transform step that needs it, named in the error.

    Returns:
        int: 1, 4, 12 or 52.

    Raises:
        InvalidArgumentError: For daily or other periods.
    """
    frequency = str(getattr(dataset.index, "freqstr", "") or "")

    for prefix, count in (("Y", 1), ("A", 1), ("Q", 4), ("M", 12), ("W", 52)):
        if frequency.startswith(prefix):
            return count

    window_hint = (
        f" Pass the smoothing as '{step}:<lambda>'."
        if step.startswith("hp_")
        else (
            " Pass the number of periods instead, such as 'pct_change:252' for daily data."
            if step == "yoy"
            else ""
        )
    )
    raise InvalidArgumentError(
        f"The transform step {step!r} needs yearly, quarterly, monthly or weekly periods, "
        f"not {frequency or 'dates without a frequency'}.{window_hint}"
    )


ROLLING_STEPS = (
    "sma",
    "ema",
    "wma",
    "median",
    "sum",
    "std",
    "min",
    "max",
    "zscore",
    "percentile",
    "minmax",
    "skew",
    "kurt",
)
GAPS_SHOWN = 3


def beveridge_nelson_lags(dataset: pd.Series | pd.DataFrame, step: str) -> int:
    """
    The autoregressive order of the Beveridge-Nelson filter: 12 periods as in Kamber, Morley and
    Wong (2018), or three years of periods when that is less (3 for yearly data).
    """
    return min(
        BEVERIDGE_NELSON_LAGS,
        BEVERIDGE_NELSON_YEARS * periods_in_a_year(dataset, step),
    )


def log_interior_gaps(
    dataset: pd.DataFrame, name: str, size: int, reported: list | None = None
) -> None:
    """
    Say which series miss a value inside their history, as every window of a rolling step that
    covers it is then missing too (a month a statistics office skipped empties a 12-month
    average for a year).

    Args:
        dataset (pd.DataFrame): The values the step is applied to, dates as the index.
        name (str): The step.
        size (int): Its window.
        reported (list | None): The columns to name; None names every column.
    """
    # A day the series' ticker did not trade is no gap in its own history.
    days_without_values = get_days_without_values(dataset)

    for column in dataset.columns:
        if reported is not None and column not in reported:
            continue

        values = dataset[column]
        if not days_without_values.empty:
            ticker = column[-1] if isinstance(column, tuple) else column
            values = values[~days_without_values[ticker].to_numpy()]
        valid = values.notna().to_numpy()

        if not valid.any():
            continue

        first, last = valid.argmax(), len(valid) - valid[::-1].argmax()
        gaps = values.index[first:last][~valid[first:last]]

        if len(gaps):
            shown = ", ".join(str(gap) for gap in gaps[:GAPS_SHOWN])
            more = (
                f" and {len(gaps) - GAPS_SHOWN} more" if len(gaps) > GAPS_SHOWN else ""
            )
            logger.warning(
                "%s has no value for %s%s, so every %s-period window of '%s:%s' that includes it "
                "is missing.",
                column,
                shown,
                more,
                size,
                name,
                size,
            )


FREQUENCY_NAMES = {
    "Y": "yearly",
    "A": "yearly",
    "Q": "quarterly",
    "M": "monthly",
    "W": "weekly",
    "D": "daily",
    "B": "daily",
}


def periods_needed(dataset: pd.DataFrame, steps: list[tuple[str, float | None]]) -> int:
    """
    The number of consecutive periods a series needs for the steps to give their first value:
    a rolling step of n periods needs $$n - 1$$ before the current one, a change over n periods n
    and the yoy a year, each step on top of the ones before it.

    Args:
        dataset (pd.DataFrame): The values, dates as the index.
        steps (list[tuple[str, float | None]]): The steps, see parse_transform.

    Returns:
        int: The periods needed, 1 when no step looks back.
    """
    needed = 1

    for name, window in steps:
        if name in ROLLING_STEPS or name == "ema":
            needed += int(window or 1) - 1
        elif name in ("diff", "pct_change", "log_diff", "shift"):
            needed += int(window or 1)
        elif name in ("yoy", "yoy_diff"):
            needed += periods_in_a_year(dataset, name)
        elif name in ("deseasonalize", "stl_trend", "stl_seasonal"):
            needed += 2 * periods_in_a_year(dataset, name) - 1
        elif name.startswith("hamilton_"):
            per_year = periods_in_a_year(dataset, name)
            needed += int(window or HAMILTON_YEARS_AHEAD * per_year) + per_year - 1
        elif name.startswith("bn_"):
            needed += 2 * beveridge_nelson_lags(dataset, name) + 2
        elif name == "bk_cycle":
            needed += 2 * BAXTER_KING_YEARS_EACH_SIDE * periods_in_a_year(dataset, name)

    return needed


def log_short_history(
    dataset: pd.DataFrame,
    transformed: pd.DataFrame,
    transform: str | list[str],
    start_date: str | None,
    end_date: str | None,
    reported: list | None = None,
) -> list:
    """
    Say which series have values in the date range that the transform empties entirely
    because its windows are longer than the history the series has up to the end of the range:
    an empty answer otherwise reads as if the source has no data.

    Args:
        dataset (pd.DataFrame): The values before the transform, dates as the index.
        transformed (pd.DataFrame): The values after it, on the same dates and columns.
        transform (str | list[str]): The steps, as given.
        start_date (str | None): The start of the date range.
        end_date (str | None): The end of the date range.
        reported (list | None, optional): The columns to name; None names every column.

    Returns:
        list: The columns named.
    """
    if isinstance(dataset.columns, pd.MultiIndex) or not isinstance(
        dataset.index, pd.PeriodIndex | pd.DatetimeIndex
    ):
        return []

    needed = periods_needed(dataset, parse_transform(transform))
    steps = transform if isinstance(transform, str) else ",".join(map(str, transform))
    frequency = str(getattr(dataset.index, "freqstr", "") or "")[:1]
    unit = (
        f"{FREQUENCY_NAMES[frequency]} periods"
        if frequency in FREQUENCY_NAMES
        else "periods"
    )
    named = []

    for column in dataset.columns:
        if reported is not None and column not in reported:
            continue

        shown = dataset[column].loc[start_date:end_date].dropna()
        history = dataset[column].loc[: shown.index[-1]] if len(shown) else shown
        first = history.first_valid_index()

        if (
            shown.empty
            or transformed[column].loc[start_date:end_date].notna().any()
            or len(history.loc[first:]) >= needed
        ):
            continue

        last = shown.index[-1]
        earliest = (
            f"Set start_date to {last - (needed - 1)} or earlier"
            if isinstance(last, pd.Period)
            else "Set an earlier start_date"
        )
        logger.warning(
            "transform='%s' needs %s %s of %s, and the data from %s to %s has %s, so every "
            "value between %s and %s is empty. %s, or use a shorter window.",
            steps,
            needed,
            unit,
            column,
            first,
            last,
            len(history.loc[first:]),
            start_date,
            end_date,
            earliest,
        )
        named.append(column)

    return named


def get_seasonal_decomposition(series: pd.Series, period: int) -> pd.DataFrame:
    """
    Decompose a series into its trend, seasonal and remainder parts with STL (Seasonal and
    Trend decomposition using Loess) and give the seasonally adjusted series, the series
    without its seasonal part.

    - Cleveland, R.B., Cleveland, W.S., McRae, J.E. and Terpenning, I. (1990). "STL: A
      Seasonal-Trend Decomposition Procedure Based on Loess." Journal of Official
      Statistics, 6(1), 3-73.

    The formula is as follows:

    - x(t) = Trend(t) + Seasonal(t) + Remainder(t)
    - Seasonally Adjusted(t) = x(t) - Seasonal(t)

    The fit is robust (outliers such as the 2020 lockdown months are down-weighted instead
    of bending the seasonal pattern) with statsmodels' default windows. The values around a
    gap are decomposed as if they were adjacent, as in the Hodrick-Prescott filter, and a
    series with fewer than two years of values has no season to estimate, so it is missing.

    Args:
        series (pd.Series): The values, in time order.
        period (int): The number of periods in a year (4 for quarterly, 12 for monthly data).

    Returns:
        pd.DataFrame: The Trend, Seasonal, Remainder and Seasonally Adjusted parts on the
        dates of the series.
    """
    # Imported here: statsmodels takes a second to import and most transforms don't need it.
    from statsmodels.tsa.seasonal import STL  # noqa: PLC0415

    columns = ["Trend", "Seasonal", "Remainder", "Seasonally Adjusted"]
    decomposition = pd.DataFrame(np.nan, index=series.index, columns=columns)
    values = series.dropna()

    if len(values) < 2 * period:
        return decomposition

    fit = STL(values.to_numpy(dtype=float), period=period, robust=True).fit()
    decomposition.loc[values.index, "Trend"] = fit.trend
    decomposition.loc[values.index, "Seasonal"] = fit.seasonal
    decomposition.loc[values.index, "Remainder"] = fit.resid
    decomposition.loc[values.index, "Seasonally Adjusted"] = (
        values.to_numpy(dtype=float) - fit.seasonal
    )

    return decomposition


def apply_step(dataset: pd.DataFrame, name: str, window: float | None) -> pd.DataFrame:
    """
    Apply one transform step to every column of a dataset indexed by date.

    Args:
        dataset (pd.DataFrame): The values, dates as the index, a series per column.
        name (str): The step (see TRANSFORM_STEPS).
        window (float | None): Its window, smoothing or default.

    Returns:
        pd.DataFrame: The transformed values, on the same dates and columns.
    """
    size = int(window) if window is not None and not name.startswith("hp_") else 0

    if name == "sma":
        return dataset.rolling(size).mean()
    if name == "ema":
        # Imported here: the technicals package imports the helpers, which import this module.
        from financetoolkit.technicals.overlap.overlap_model import (  # noqa: PLC0415
            get_exponential_moving_average,
        )

        return get_exponential_moving_average(dataset, size)
    if name == "wma":
        from financetoolkit.technicals.overlap.overlap_model import (  # noqa: PLC0415
            get_weighted_moving_average,
        )

        return get_weighted_moving_average(dataset, size)
    if name == "median":
        return dataset.rolling(size).median()
    if name == "sum":
        return dataset.rolling(size).sum()
    if name == "std":
        return dataset.rolling(size).std(ddof=1)
    if name == "min":
        return dataset.rolling(size).min()
    if name == "max":
        return dataset.rolling(size).max()
    if name == "zscore":
        rolling = dataset.rolling(size)
        return (dataset - rolling.mean()) / rolling.std(ddof=1)
    if name == "percentile":
        return dataset.rolling(size).rank(pct=True)
    if name == "minmax":
        rolling = dataset.rolling(size)
        lowest = rolling.min()
        # A window without a range (every value equal) has no position in it.
        return (dataset - lowest) / (rolling.max() - lowest).where(
            lambda span: span > 0
        )
    if name == "skew":
        return dataset.rolling(size).skew()
    if name == "kurt":
        return dataset.rolling(size).kurt()
    if name in ("shift", "diff", "yoy_diff", "pct_change", "yoy", "log_diff"):
        # Imported here: statistics_model imports this module.
        from financetoolkit.utilities.statistics_model import (  # noqa: PLC0415
            shift_periods,
        )

        # As for growth, a period missing from the data still counts as a period.
        lag = periods_in_a_year(dataset, name) if name.startswith("yoy") else size
        values = np.log(dataset.where(dataset > 0)) if name == "log_diff" else dataset
        previous = shift_periods(values, lag, "rows")
        if name == "shift":
            return previous
        change = values - previous
        return change / previous.abs() if name in ("pct_change", "yoy") else change
    if name == "annualize":
        return (1 + dataset) ** (periods_in_a_year(dataset, name) / size) - 1
    if name == "log":
        return np.log(dataset.where(dataset > 0))
    if name == "reciprocal":
        return 1 / dataset.where(dataset != 0)
    if name == "cumsum":
        return dataset.cumsum(skipna=True).where(dataset.notna())
    if name == "compound":
        return ((1 + dataset).cumprod(skipna=True) - 1).where(dataset.notna())
    if name == "drawdown":
        levels = dataset.where(dataset > 0)
        return levels / levels.cummax(skipna=True) - 1
    if name in ("deseasonalize", "stl_trend", "stl_seasonal"):
        per_year = periods_in_a_year(dataset, name)
        if per_year == 1:
            raise InvalidArgumentError(
                f"The transform step {name!r} needs quarterly, monthly or weekly periods: "
                "yearly data has no season to remove."
            )
        parts = {
            column: get_seasonal_decomposition(dataset[column], per_year)
            for column in dataset.columns
        }
        part = {
            "deseasonalize": "Seasonally Adjusted",
            "stl_trend": "Trend",
            "stl_seasonal": "Seasonal",
        }[name]
        return pd.DataFrame(
            {column: decomposition[part] for column, decomposition in parts.items()},
            index=dataset.index,
        )
    if name.startswith("hamilton_"):
        per_year = periods_in_a_year(dataset, name)
        horizon = size if window is not None else HAMILTON_YEARS_AHEAD * per_year
        trend = dataset.apply(get_hamilton_trend, horizon=horizon, lags=per_year)
        return trend if name == "hamilton_trend" else dataset - trend
    if name.startswith("bn_"):
        trend = dataset.apply(
            get_beveridge_nelson_trend,
            signal_to_noise=(
                window if window is not None else BEVERIDGE_NELSON_SIGNAL_TO_NOISE
            ),
            lags=beveridge_nelson_lags(dataset, name),
        )
        return trend if name == "bn_trend" else dataset - trend
    if name in ("bk_cycle", "cf_cycle"):
        per_year = periods_in_a_year(dataset, name)
        shortest = max(BAND_PASS_SHORTEST_YEARS * per_year, BAND_PASS_SHORTEST_PERIODS)
        longest = BAND_PASS_LONGEST_YEARS * per_year
        if name == "bk_cycle":
            return dataset.apply(
                get_baxter_king_cycle,
                shortest=shortest,
                longest=longest,
                each_side=BAXTER_KING_YEARS_EACH_SIDE * per_year,
            )
        return dataset.apply(
            get_christiano_fitzgerald_cycle, shortest=shortest, longest=longest
        )

    smoothing = window if window is not None else default_hp_smoothing(dataset)
    trend = dataset.apply(get_hodrick_prescott_trend, smoothing=smoothing)

    return trend if name == "hp_trend" else dataset - trend


def apply_transform(
    dataset: pd.Series | pd.DataFrame,
    transform: str | list[str] | None,
    axis: str = "rows",
    reported: list | None = None,
) -> pd.Series | pd.DataFrame:
    """
    Apply a sequence of time series steps to every series of a dataset, in the order given:
    smoothing (moving averages), rolling statistics, changes, logs, cumulation and the
    Hodrick-Prescott, Hamilton and band-pass trends and cycles.

    Each series keeps its own history: a rolling step needs a full window of its own values,
    so the first window - 1 periods and the periods after a gap are missing, as are logs of
    values that are not positive.

    The steps are:

    - sma:n, ema:n, wma:n, median:n: the simple (equally weighted), exponential (seeded with
      the simple average of the first n values), weighted (linear weights n for the latest
      value down to 1 for the oldest) and median moving average over n periods
    - sum:n, std:n, min:n, max:n: the rolling sum, standard deviation (with $$n - 1$$ in the denominator), minimum and
      maximum over n periods
    - zscore:n: (x - rolling mean) / rolling standard deviation over n periods
    - percentile:n: the share of the last n values at or below the current one (0 to 1)
    - minmax:n: (x - rolling minimum) / (rolling maximum - rolling minimum) over n periods,
      where the value stands in its range (0 at the low, 1 at the high)
    - skew:n, kurt:n: the rolling skewness and excess kurtosis over n periods (both
      corrected for the sample size, as Excel's SKEW and KURT)
    - shift:n: the value of n periods earlier, with $$n = 1$$ by default
    - diff:n: $$x(t) - x(t - n)$$, with $$n = 1$$ by default
    - `pct_change`:n: (x(t) - x(t - n)) / |x(t - n)|, with $$n = 1$$ by default
    - yoy: the `pct_change` over the number of periods in a year (12 for monthly data)
    - `yoy_diff`: x(t) - x(t - periods in a year), the change in points over a year (for rates)
    - `log_diff`:n: ln x(t) - ln $$x(t - n)$$, with $$n = 1$$ by default
    - annualize:n: (1 + x)^(periods per year / n) - 1, for a change over n periods
    - log: ln x
    - reciprocal: $$1 / x$$ (an earnings yield from a P/E), missing where x is 0
    - cumsum: the running total
    - compound: (1 + x(1)) * ... * (1 + x(t)) - 1, the cumulative return of returns
    - drawdown: x / the highest x so far - 1, the fall from the running peak of a level
    - deseasonalize, `stl_trend`, `stl_seasonal`: the series without its seasonal part, its trend
      and its seasonal part from the STL decomposition (Cleveland et al., 1990) with a year of
      periods as the season (4 quarters, 12 months, 52 weeks), robust to outliers
    - `hp_trend`:lambda, `hp_cycle`:lambda: the Hodrick-Prescott trend and the series minus it, with
      $$lambda$$ by default 6.25, 1,600, 129,600 or 45,697,600 for yearly, quarterly, monthly or weekly data
    - `hamilton_trend`:h, `hamilton_cycle`:h: the Hamilton (2018) trend, the prediction of the value
      h periods ahead from the last year of values (4 quarters, 12 months), and the series minus
      it, with h by default two years of periods (8 quarters, 24 months)
    - `bn_trend`:delta, `bn_cycle`:delta: the Beveridge-Nelson trend, the long-run forecast of the
      level without its drift, and the series minus it (Beveridge and Nelson, 1981), from an
      autoregression of the growth of 12 lags (3 for yearly data) whose coefficients sum to
      $$1 - 1 / sqrt(delta)$$, the BN filter of Kamber, Morley and Wong (2018) with the
      signal-to-noise ratio $$delta$$ by default 0.25; for the output gap, apply it to the log of
      the level
    - `bk_cycle`, `cf_cycle`: the Baxter-King (1999) and Christiano-Fitzgerald (2003) band-pass
      cycles of 1.5 to 8 years (6 to 32 quarters; 2 to 8 years for yearly data), Baxter-King
      with 3 years of values on each side

    Reference: Hodrick, R. J., & Prescott, E. C. (1997). "Postwar U.S. Business Cycles: An
    Empirical Investigation." Journal of Money, Credit and Banking, 29(1), 1-16; Ravn, M. O.,
    & Uhlig, H. (2002). "On Adjusting the Hodrick-Prescott Filter for the Frequency of
    Observations." The Review of Economics and Statistics, 84(2), 371-376; Hamilton, J.D.
    (2018). "Why You Should Never Use the Hodrick-Prescott Filter." The Review of Economics
    and Statistics, 100(5), 831-843; Baxter, M. and King, R.G. (1999). "Measuring Business
    Cycles: Approximate Band-Pass Filters for Economic Time Series." The Review of Economics
    and Statistics, 81(4), 575-593; Christiano, L.J. and Fitzgerald, T.J. (2003). "The Band
    Pass Filter." International Economic Review, 44(2), 435-465; Beveridge, S. and Nelson,
    C.R. (1981). "A New Approach to Decomposition of Economic Time Series into Permanent and
    Transitory Components with Particular Attention to Measurement of the 'Business Cycle'."
    Journal of Monetary Economics, 7(2), 151-174; Kamber, G., Morley, J. and Wong, B. (2018).
    "Intuitive and Reliable Estimates of the Output Gap from a Beveridge-Nelson Filter." The
    Review of Economics and Statistics, 100(3), 550-566.

    Args:
        dataset (pd.Series | pd.DataFrame): The values.
        transform (str | list[str] | None): The steps, such as "sma:12", ["log", "diff"] or
            "pct_change:3,annualize:3", or None, which returns the dataset as it is.
        axis (str, optional): Where the dates are: "rows" (dates as the index, the default) or
            "columns" (periods as the columns, as in the ratios). Defaults to "rows".
        reported (list | None, optional): The series to name when a gap empties their rolling
            windows, such as the countries asked for. Defaults to None, which names every one.

    Returns:
        pd.Series | pd.DataFrame: The transformed values, in the shape of the dataset.

    Raises:
        InvalidArgumentError: For an unknown step or a missing or invalid window.

    As an example:

    ```python
    import pandas as pd

    from financetoolkit.utilities import transform_model

    index = pd.period_range("2024-01", periods=6, freq="M")
    dataset = pd.DataFrame({"United States": [3.0, 3.2, 3.1, 3.5, 3.4, 3.8]}, index=index)

    transform_model.apply_transform(dataset, "sma:3,diff").round(4)
    ```

    Which returns:

    |         |   United States |
    |:--------|----------------:|
    | 2024-01 |                 |
    | 2024-02 |                 |
    | 2024-03 |                 |
    | 2024-04 |          0.1667 |
    | 2024-05 |          0.0667 |
    | 2024-06 |          0.2333 |
    """
    steps = parse_transform(transform)

    if not steps:
        return dataset

    by_columns = isinstance(dataset, pd.DataFrame) and axis == "columns"
    frame = dataset.T if by_columns else dataset
    is_series = isinstance(frame, pd.Series)
    frame = frame.to_frame() if is_series else frame

    # Each ticker of a daily table that mixes calendars runs the steps over its own trading
    # days, so a holiday of its exchange is neither a move nor a gap in its windows.
    for name, window in steps:
        if name in ROLLING_STEPS and window is not None:
            log_interior_gaps(frame, name, int(window), reported)
        frame = apply_over_trading_days(frame, apply_step, name, window)

    frame = frame.replace([np.inf, -np.inf], np.nan)

    if is_series:
        return frame.iloc[:, 0].rename(dataset.name)

    return frame.T if by_columns else frame


# Labels that are dates or periods: 2024, 2024Q3, 2024-05, 2024-05-31 (with a time), or a
# week such as 2024-05-27/2024-06-02.
DATE_LABEL = re.compile(
    r"^\d{4}(Q[1-4]|-\d{2}(-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?)?)?(/\d{4}-\d{2}-\d{2})?$"
)


def is_date_index(index: pd.Index) -> bool:
    """
    Whether every label of an index is a date or period, as a datetime or period index or as
    labels such as 2024, 2024Q3 or 2024-05-31.

    Args:
        index (pd.Index): The index, not a MultiIndex.

    Returns:
        bool: True when it has labels and all of them are dates.
    """
    if isinstance(index, pd.DatetimeIndex | pd.PeriodIndex):
        return len(index) > 0

    return len(index) > 0 and all(DATE_LABEL.match(str(label)) for label in index)


def transform_by_date_level(
    dataset: pd.DataFrame, transform: str | list[str], level: int
) -> pd.DataFrame:
    """
    Apply the transform to a dataset whose rows combine dates with another label, such as a
    period and a ticker, along the dates of each label on its own.

    Args:
        dataset (pd.DataFrame): The numeric values, a MultiIndex as the rows.
        transform (str | list[str]): The steps.
        level (int): The position of the date level.

    Returns:
        pd.DataFrame: The transformed values, in the order of the dataset.
    """
    others = [
        position for position in range(dataset.index.nlevels) if position != level
    ]
    wide = dataset.unstack(others)
    transformed = apply_transform(wide, transform).stack(
        list(range(wide.columns.nlevels))[-len(others) :], future_stack=True
    )
    # The stacked rows are the date and then the other labels; put the date back in place.
    transformed = transformed.reorder_levels(
        [
            0 if position == level else 1 + others.index(position)
            for position in range(dataset.index.nlevels)
        ]
    )

    return transformed.reindex(dataset.index)[dataset.columns]


def transform_time_series(
    result: pd.Series | pd.DataFrame, transform: str | list[str] | None
) -> pd.Series | pd.DataFrame:
    """
    Apply the transform to the dates of a result, wherever they are: the rows (prices), a level
    of the rows (a period and a ticker) or the columns (the periods of a financial statement).
    Only the numeric columns change; text and dates stay as they are.

    Args:
        result (pd.Series | pd.DataFrame): The result of a method.
        transform (str | list[str] | None): The steps, see apply_transform.

    Returns:
        pd.Series | pd.DataFrame: The transformed result.

    Raises:
        InvalidArgumentError: When the result has no dates to run the steps along.
    """
    if not parse_transform(transform) or not isinstance(
        result, pd.Series | pd.DataFrame
    ):
        return result
    if result.empty:
        return result

    frame = result.to_frame() if isinstance(result, pd.Series) else result.copy()
    rows = frame.index
    date_levels = (
        [level for level in range(rows.nlevels) if is_date_index(rows.levels[level])]
        if isinstance(rows, pd.MultiIndex)
        else []
    )
    by_columns = not isinstance(frame.columns, pd.MultiIndex) and is_date_index(
        frame.columns
    )

    if not isinstance(rows, pd.MultiIndex) and is_date_index(rows):
        numeric = frame.select_dtypes("number").columns
        frame[numeric] = apply_transform(frame[numeric], transform)
    elif date_levels:
        numeric = frame.select_dtypes("number").columns
        frame[numeric] = transform_by_date_level(
            frame[numeric], transform, date_levels[0]
        )
    elif by_columns:
        frame = apply_transform(
            frame.apply(pd.to_numeric, errors="coerce"), transform, "columns"
        )
    else:
        raise InvalidArgumentError(
            "transform runs along dates, and this result has none in its rows or columns. "
            "Leave transform out for it."
        )

    return (
        frame.iloc[:, 0].rename(result.name) if isinstance(result, pd.Series) else frame
    )


def transform_result(function: Callable) -> Callable:
    """
    Wrap a method so that its transform argument is applied to its result, see
    `transform_time_series`, rounded to the method's rounding (or that of its class).

    Args:
        function (Callable): The method, with a transform parameter.

    Returns:
        Callable: The wrapped method.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        arguments = signature.bind_partial(*args, **kwargs).arguments
        result = function(*args, **kwargs)
        if not parse_transform(arguments.get("transform")):
            return result
        transformed = transform_time_series(result, arguments["transform"])
        rounding = arguments.get("rounding")
        if rounding is None:
            rounding = getattr(arguments.get("self"), "_rounding", None)
        return transformed.round(rounding) if rounding is not None else transformed

    return wrapper
