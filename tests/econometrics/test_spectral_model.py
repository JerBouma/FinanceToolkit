"""Spectral Density and Coherence Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from financetoolkit.econometrics.statistics import spectral_model
from financetoolkit.utilities.error_model import InvalidArgumentError


def two_series(count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    first = rng.normal(size=count)
    second = np.roll(first, 2) + 0.5 * rng.normal(size=count)
    return first, second


@pytest.mark.parametrize("count", [101, 500])
def test_the_periodogram_matches_scipy(count):
    first, _ = two_series(count)
    frequencies, density = spectral_model.get_periodogram(first)
    scipy_frequencies, scipy_density = signal.periodogram(first)

    assert frequencies == pytest.approx(scipy_frequencies)
    assert density == pytest.approx(scipy_density, abs=1e-12)


@pytest.mark.parametrize("count", [101, 500])
def test_the_welch_estimates_match_scipy(count):
    first, second = two_series(count)
    _, first_density, _, cross = spectral_model.get_cross_spectrum(first, second, 64)

    assert first_density == pytest.approx(signal.welch(first, nperseg=64)[1], abs=1e-12)
    assert cross == pytest.approx(signal.csd(first, second, nperseg=64)[1], abs=1e-12)

    coherence = spectral_model.get_coherence(
        pd.Series(first), pd.Series(second), segment_length=64
    )
    assert coherence["Coherence"].to_numpy() == pytest.approx(
        signal.coherence(first, second, nperseg=64)[1], abs=1e-12
    )


def test_the_periodogram_sums_to_the_variance():
    first, _ = two_series(101)
    density = spectral_model.get_spectral_density(pd.Series(first))

    assert density.sum() / len(first) == pytest.approx(np.var(first))
    assert density.index.name == "Frequency"


def test_a_cycle_is_the_peak_of_the_density():
    rng = np.random.default_rng(1)
    dates = np.arange(512)
    series = pd.Series(np.sin(2 * np.pi * dates / 16) + 0.3 * rng.normal(size=512))

    for method in ["periodogram", "welch"]:
        density = spectral_model.get_spectral_density(series, method=method)
        assert density.idxmax() == pytest.approx(1 / 16)


def test_the_phase_shows_the_lag():
    # The second series is the first two periods later: Sxy = |X|²·e^(-2πif·2), so the phase
    # of a frequency f is -4πf.
    rng = np.random.default_rng(2)
    first = rng.normal(size=4000)
    second = np.roll(first, 2)
    coherence = spectral_model.get_coherence(pd.Series(first), pd.Series(second), 64)
    low = coherence.loc[0.01:0.2]

    assert low["Coherence"].min() > 0.9  # noqa: PLR2004
    assert low["Phase"].to_numpy() == pytest.approx(
        -4 * np.pi * low.index.to_numpy(), abs=0.05
    )


def test_a_segment_longer_than_the_series_is_refused():
    first, _ = two_series(50)
    with pytest.raises(InvalidArgumentError, match="segment_length"):
        spectral_model.get_spectral_density(
            pd.Series(first), method="welch", segment_length=60
        )
