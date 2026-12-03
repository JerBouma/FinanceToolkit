"""Exponential Smoothing and Seasonal Decomposition Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.forecasting import smoothing_model
from financetoolkit.utilities.error_model import InvalidArgumentError

INDEX = pd.period_range("2010-01", periods=120, freq="M")


def seasonal_series() -> pd.Series:
    rng = np.random.default_rng(0)
    months = np.arange(len(INDEX))
    return pd.Series(
        100
        + 0.5 * months
        + 5 * np.sin(2 * np.pi * months / 12)
        + rng.normal(0, 1, 120),
        INDEX,
    )


@pytest.mark.parametrize("method", smoothing_model.SMOOTHING_METHODS)
def test_every_forecast_lies_within_its_interval(method):
    forecast = smoothing_model.get_exponential_smoothing_forecast(
        seasonal_series(), method=method, seasonal_periods=12, forecast_steps=6
    )

    assert list(forecast.index) == [1, 2, 3, 4, 5, 6]
    assert (forecast["Lower Bound"] < forecast["Forecast"]).all()
    assert (forecast["Forecast"] < forecast["Upper Bound"]).all()


def test_simple_exponential_smoothing_is_flat_with_a_widening_interval():
    # ŷₜ₊ₕ = ℓₜ for every h, and the variance of the error h steps ahead is
    # σ²·(1 + (h - 1)·α²) (Hyndman et al., 2008, Table 6.1): the half width grows with it.
    forecast = smoothing_model.get_exponential_smoothing_forecast(
        seasonal_series(), method="simple", forecast_steps=4
    )
    half_width = forecast["Upper Bound"] - forecast["Forecast"]

    assert np.ptp(forecast["Forecast"]) == pytest.approx(0, abs=1e-9)
    ratios = (half_width / half_width.iloc[0]) ** 2 - 1
    # (1 + (h - 1)·α²) - 1 grows linearly in h - 1, with the same α² per step.
    steps = np.arange(4)
    assert ratios.to_numpy() == pytest.approx(steps * ratios.iloc[1], rel=1e-9)


def test_the_holt_winters_forecast_follows_the_season():
    # The season of the series peaks in April (sin at a quarter of the year): the
    # forecast of April lies above that of the October after it.
    forecast = smoothing_model.get_exponential_smoothing_forecast(
        seasonal_series(), method="holt_winters", seasonal_periods=12, forecast_steps=12
    )["Forecast"]

    assert forecast.loc[4] > forecast.loc[10]


def test_holt_winters_needs_a_season():
    with pytest.raises(InvalidArgumentError, match="seasonal_periods"):
        smoothing_model.get_exponential_smoothing_forecast(
            seasonal_series(), method="holt_winters"
        )


def test_the_classical_decomposition_is_a_centred_moving_average():
    series = seasonal_series()
    decomposition = smoothing_model.get_seasonal_decomposition(
        series, 12, method="classical"
    )

    # The 2 x 12 moving average: half weights on the two ends of 13 months.
    weights = np.r_[0.5, np.ones(11), 0.5] / 12
    trend = np.convolve(series.to_numpy(), weights, mode="valid")
    assert decomposition["Trend"].iloc[6:-6].to_numpy() == pytest.approx(trend)
    assert decomposition["Trend"].iloc[:6].isna().all()

    detrended = (series - decomposition["Trend"]).to_numpy()
    averages = np.array([np.nanmean(detrended[month::12]) for month in range(12)])
    season = averages - averages.mean()
    assert decomposition["Seasonal"].to_numpy()[:12] == pytest.approx(season)

    parts = decomposition[["Trend", "Seasonal", "Remainder"]].sum(axis=1, min_count=3)
    assert parts.dropna().to_numpy() == pytest.approx(series[parts.notna()].to_numpy())


@pytest.mark.parametrize("method", ["stl", "mstl"])
def test_the_parts_add_up_to_the_series(method):
    series = seasonal_series()
    decomposition = smoothing_model.get_seasonal_decomposition(
        series, [6, 12] if method == "mstl" else 12, method=method
    )

    seasonal = decomposition.drop(
        columns=["Trend", "Remainder", "Seasonally Adjusted"]
    ).sum(axis=1)
    parts = decomposition["Trend"] + seasonal + decomposition["Remainder"]
    assert parts.to_numpy() == pytest.approx(series.to_numpy())
    assert (series - seasonal).to_numpy() == pytest.approx(
        decomposition["Seasonally Adjusted"].to_numpy()
    )
    assert list(decomposition.columns) == (
        ["Trend", "Seasonal 6", "Seasonal 12", "Remainder", "Seasonally Adjusted"]
        if method == "mstl"
        else ["Trend", "Seasonal", "Remainder", "Seasonally Adjusted"]
    )
    # The season of the series has an amplitude of 5.
    assert seasonal.max() == pytest.approx(5, abs=1)


def test_a_decomposition_needs_two_seasons():
    with pytest.raises(ValueError, match="two seasons"):
        smoothing_model.get_seasonal_decomposition(seasonal_series().iloc[:20], 12)
