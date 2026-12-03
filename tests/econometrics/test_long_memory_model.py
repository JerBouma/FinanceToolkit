"""Long Memory Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.stationarity import long_memory_model


def fractionally_integrated(d: float, count: int, seed: int = 0) -> pd.Series:
    # xₜ = (1 - L)^(-d)·εₜ = Σ ψₖ·εₜ₋ₖ with ψ₀ = 1 and ψₖ = ψₖ₋₁·(k - 1 + d) / k, from a burn-in
    # as long as the sample.
    rng = np.random.default_rng(seed)
    steps = np.arange(1, count)
    weights = np.concatenate([[1.0], np.cumprod((steps - 1 + d) / steps)])
    shocks = rng.normal(size=2 * count)
    return pd.Series(np.convolve(shocks, weights)[count : 2 * count])


def test_lo_distribution_matches_his_table():
    # Lo (1991), Table II: the 2.5%, 5%, 95% and 97.5% fractiles of V.
    for statistic, probability in [
        (0.809, 0.025),
        (0.861, 0.05),
        (1.747, 0.95),
        (1.862, 0.975),
    ]:
        assert long_memory_model.get_modified_rescaled_range_probability(
            statistic
        ) == pytest.approx(probability, abs=5e-4)


@pytest.mark.parametrize("method", ["gph", "local_whittle"])
def test_the_estimates_find_the_memory_of_a_fractional_series(method):
    result = long_memory_model.get_long_memory_test(
        fractionally_integrated(0.3, 20000), method=method, power=0.65
    )

    assert result["d"] == pytest.approx(0.3, abs=0.05)
    assert result["Hurst Exponent"] == pytest.approx(result["d"] + 0.5)
    assert result["Frequencies"] == int(20000**0.65)
    assert result["P-Value"] < 0.001  # noqa: PLR2004


def test_the_gph_estimate_is_the_log_periodogram_slope():
    series = fractionally_integrated(0.2, 1000, seed=3)
    values = series.to_numpy() - series.mean()
    frequencies = int(1000**0.5)
    angular = 2 * np.pi * np.arange(1, frequencies + 1) / 1000
    periodogram = np.array(
        [
            np.abs(np.sum(values * np.exp(-1j * frequency * np.arange(1, 1001)))) ** 2
            / (2 * np.pi * 1000)
            for frequency in angular
        ]
    )
    regressor = -np.log(4 * np.sin(angular / 2) ** 2)
    slope = np.cov(regressor, np.log(periodogram))[0, 1] / np.var(regressor, ddof=1)

    result = long_memory_model.get_long_memory_test(series, method="gph")
    assert result["d"] == pytest.approx(slope)
    assert result["Standard Error"] == pytest.approx(np.pi / np.sqrt(24 * frequencies))


def test_white_noise_has_no_long_memory():
    noise = pd.Series(np.random.default_rng(4).normal(size=5000))

    for method in long_memory_model.LONG_MEMORY_METHODS:
        result = long_memory_model.get_long_memory_test(noise, method=method)
        assert result["P-Value"] > 0.05  # noqa: PLR2004


def test_the_modified_rescaled_range_by_hand():
    series = fractionally_integrated(0.0, 200, seed=5)
    values = series.to_numpy()
    deviations = values - values.mean()
    autocovariances = [
        np.sum(deviations[lag:] * deviations[: 200 - lag]) / 200 for lag in range(4)
    ]
    variance = autocovariances[0] + 2 * sum(
        (1 - lag / 4) * autocovariances[lag] for lag in range(1, 4)
    )
    cumulative = np.cumsum(deviations)
    statistic = (cumulative.max() - cumulative.min()) / np.sqrt(variance * 200)

    result = long_memory_model.get_long_memory_test(
        series, method="modified_rescaled_range", lags=3
    )
    assert result["Statistic"] == pytest.approx(statistic)
    assert result["Lags"] == 3  # noqa: PLR2004
