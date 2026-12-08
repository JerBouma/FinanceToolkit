"""Exponential Smoothing and Seasonal Decomposition Model"""

__docformat__ = "google"

import warnings

import numpy as np
import pandas as pd

from financetoolkit.econometrics.helpers import import_optional
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

SMOOTHING_METHODS = ["simple", "holt", "damped", "holt_winters", "theta"]
DECOMPOSITION_METHODS = ["stl", "mstl", "classical"]

# The trend and season of each exponential smoothing method in the ETS state space form of
# Hyndman et al. (2008): additive errors, and an additive (damped) trend and season.
ETS_SPECIFICATIONS = {
    "simple": {"trend": None, "damped_trend": False, "seasonal": None},
    "holt": {"trend": "add", "damped_trend": False, "seasonal": None},
    "damped": {"trend": "add", "damped_trend": True, "seasonal": None},
    "holt_winters": {"trend": "add", "damped_trend": False, "seasonal": "add"},
}


def get_exponential_smoothing_forecast(
    series: pd.Series,
    method: str = "simple",
    seasonal_periods: int | None = None,
    forecast_steps: int = 5,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Forecast a series with exponential smoothing or the Theta method: a weighted average of its
    past values, with weights that fall off exponentially, extended with a trend and a season.

    The exponential smoothing methods are fitted as ETS state space models with additive
    errors (Hyndman, Koehler, Ord and Snyder, 2008) by Maximum Likelihood (statsmodels
    ETSModel), which gives the prediction intervals of the forecast:

    - Simple: ŷₜ₊ₕ = ℓₜ, with ℓₜ = α·yₜ + (1 - α)·ℓₜ₋₁
    - Holt: ŷₜ₊ₕ = ℓₜ + h·bₜ, with ℓₜ = α·yₜ + (1 - α)·(ℓₜ₋₁ + bₜ₋₁) and
      bₜ = β·(ℓₜ - ℓₜ₋₁) + (1 - β)·bₜ₋₁
    - Damped: ŷₜ₊ₕ = ℓₜ + (φ + φ² + ... + φʰ)·bₜ, the trend fading by φ per period
      (Gardner and McKenzie, 1985)
    - Holt-Winters: ŷₜ₊ₕ = ℓₜ + h·bₜ + sₜ₊ₕ₋ₘ, with an additive season s of m periods
    - Theta (Assimakopoulos and Nikolopoulos, 2000): the simple exponential smoothing forecast
      plus half the slope b₀ of a linear trend, ŷₜ₊ₕ = ℓₜ + b₀·(h - 1 + 1 / α - (1 - α)ᵗ / α) / 2,
      which Hyndman and Billah (2003) showed to be simple exponential smoothing with drift;
      the series is deseasonalized first (multiplicatively for positive data) when a test finds a season
      (statsmodels ThetaModel)

    Args:
        series (pd.Series): The values, in time order.
        method (str, optional): The method. Options are: "simple" (simple exponential smoothing),
            "holt" (Holt's linear trend), "damped" (damped trend), "holt_winters" (Holt-Winters additive
            season), "theta" (Theta method). Defaults to "simple".
        seasonal_periods (int | None, optional): The number of periods in a season, for the
            Holt-Winters and Theta methods. Defaults to None, which gives Holt-Winters no season
            (an error) and the Theta method none.
        forecast_steps (int, optional): The number of periods ahead. Defaults to 5.
        confidence (float, optional): The confidence of the prediction interval. Defaults to 0.95.

    Returns:
        pd.DataFrame: The Forecast and the Lower and Upper Bound of its prediction interval per
        step ahead, indexed 1 to forecast_steps.
    """
    check_option("method", method, SMOOTHING_METHODS)
    values = series.dropna().to_numpy(dtype=float)
    seasonal = method == "holt_winters" or (
        method == "theta" and seasonal_periods is not None and seasonal_periods > 1
    )

    if method == "holt_winters" and (seasonal_periods or 0) <= 1:
        raise InvalidArgumentError(
            "The Holt-Winters method needs seasonal_periods of at least 2, such as 12 for monthly data."
        )

    # Two full seasons are needed to start the seasonal states, and ten values at least for a fit.
    minimum = max(10, 2 * seasonal_periods if seasonal and seasonal_periods else 10)
    if len(values) < minimum:
        raise ValueError(f"At least {minimum} values are needed, not {len(values)}.")

    steps = np.arange(1, forecast_steps + 1)

    with warnings.catch_warnings():
        # The optimizer warns about convergence of parameters at their bounds (α = 1 for a
        # random walk), which is a valid fit.
        warnings.simplefilter("ignore")

        if method == "theta":
            theta = import_optional(
                "statsmodels.tsa.forecasting.theta", "The Theta method"
            )
            fit = theta.ThetaModel(
                values,
                period=seasonal_periods if seasonal else 1,
                deseasonalize=seasonal,
            ).fit()
            forecast = np.asarray(fit.forecast(forecast_steps))
            interval = np.asarray(
                fit.prediction_intervals(forecast_steps, alpha=1 - confidence)
            )
            return pd.DataFrame(
                {
                    "Forecast": forecast,
                    "Lower Bound": interval[:, 0],
                    "Upper Bound": interval[:, 1],
                },
                index=pd.Index(steps, name="Step"),
            )

        ets = import_optional(
            "statsmodels.tsa.exponential_smoothing.ets", "Exponential smoothing"
        )
        # A Series with a plain index, as the prediction of statsmodels' ETSModel needs an index.
        fit = ets.ETSModel(
            pd.Series(values),
            error="add",
            seasonal_periods=seasonal_periods if seasonal else None,
            # A season of many periods (252 trading days) would add as many initial states to
            # the likelihood, so the seasonal states start from the heuristic of Hyndman et al.
            # (2008), a classical decomposition of the first years, and the others are estimated.
            initialization_method="heuristic" if seasonal else "estimated",
            **ETS_SPECIFICATIONS[method],
        ).fit(disp=False)
        frame = fit.get_prediction(
            start=len(values), end=len(values) + forecast_steps - 1
        ).summary_frame(alpha=1 - confidence)

    return pd.DataFrame(
        {
            "Forecast": frame["mean"].to_numpy(),
            "Lower Bound": frame["pi_lower"].to_numpy(),
            "Upper Bound": frame["pi_upper"].to_numpy(),
        },
        index=pd.Index(steps, name="Step"),
    )


def get_seasonal_decomposition(
    series: pd.Series,
    seasonal_periods: int | list[int],
    method: str = "stl",
    robust: bool = True,
) -> pd.DataFrame:
    """
    Decompose a series into its trend, its seasonal pattern and the remainder: x = Trend +
    Seasonal + Remainder.

    The methods are as follows:

    - STL (Cleveland, Cleveland, McRae and Terpenning, 1990): the season and trend are
      smoothed in turn by local regression (Loess) in an inner loop, and an outer loop
      down-weights outliers when robust (statsmodels STL)
    - MSTL (Bandara, Hyndman and Bergmeir, 2021): STL applied for several seasons in turn,
      the shortest first, each on the series without the other seasons (statsmodels MSTL)
    - Classical: the trend is the centred moving average over a season (a 2 x m average for
      an even m), the season the average of the detrended values per position in the
      season, centred to sum to zero, and the remainder what is left; the first and last
      $$m / 2$$ values have no trend (statsmodels `seasonal_decompose`)

    Args:
        series (pd.Series): The values, in time order.
        seasonal_periods (int | list[int]): The periods of the season, or of each season for
            MSTL (such as [5, 21] for a week and a month of trading days).
        method (str, optional): The method. Options are: "stl" (STL), "mstl" (MSTL), "classical"
            (classical moving average). Defaults to "stl".
        robust (bool, optional): Whether STL and MSTL down-weight outliers. Defaults to True.

    Returns:
        pd.DataFrame: The Trend, Seasonal (a column per season with MSTL, named after its
        periods), Remainder and Seasonally Adjusted series on the dates of the series.
    """
    check_option("method", method, DECOMPOSITION_METHODS)
    periods = (
        sorted(seasonal_periods)
        if isinstance(seasonal_periods, list)
        else [seasonal_periods]
    )
    if method != "mstl":
        periods = periods[:1]
    if any(period < 2 for period in periods):  # noqa: PLR2004
        raise InvalidArgumentError(
            f"seasonal_periods must be at least 2, not {seasonal_periods}."
        )

    values = series.dropna()
    if len(values) < 2 * max(periods):
        raise ValueError(
            f"At least two seasons ({2 * max(periods)} values) are needed, not {len(values)}."
        )
    data = values.to_numpy(dtype=float)
    seasonal_module = import_optional(
        "statsmodels.tsa.seasonal", "The seasonal decomposition"
    )

    if method == "stl":
        fit = seasonal_module.STL(data, period=periods[0], robust=robust).fit()
        seasons = {"Seasonal": np.asarray(fit.seasonal)}
    elif method == "mstl":
        fit = seasonal_module.MSTL(
            data, periods=periods, stl_kwargs={"robust": robust}
        ).fit()
        seasonal_parts = np.asarray(fit.seasonal).reshape(len(data), -1)
        seasons = (
            {"Seasonal": seasonal_parts[:, 0]}
            if len(periods) == 1
            else {
                f"Seasonal {period}": seasonal_parts[:, number]
                for number, period in enumerate(periods)
            }
        )
    else:
        fit = seasonal_module.seasonal_decompose(
            data, model="additive", period=periods[0]
        )
        seasons = {"Seasonal": np.asarray(fit.seasonal)}

    seasonal_total = np.sum(list(seasons.values()), axis=0)
    decomposition = pd.DataFrame(
        {
            "Trend": np.asarray(fit.trend),
            **seasons,
            "Remainder": np.asarray(fit.resid),
            "Seasonally Adjusted": data - seasonal_total,
        },
        index=values.index,
    )

    return decomposition.reindex(series.index)
