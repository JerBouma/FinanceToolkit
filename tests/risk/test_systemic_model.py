"""Absorption Ratio and Financial Turbulence Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import mahalanobis

from financetoolkit.risk.dependence import systemic_model

ASSETS = 5


@pytest.fixture(name="returns")
def fixture_returns():
    rng = np.random.default_rng(1)
    correlation = np.eye(ASSETS) * 0.6 + 0.4
    values = rng.multivariate_normal(np.zeros(ASSETS), 0.0001 * correlation, 1200)

    return pd.DataFrame(
        values,
        index=pd.period_range("2018-01-01", periods=1200, freq="D"),
        columns=list("ABCDE"),
    )


def test_absorption_ratio_is_the_share_of_the_largest_eigenvalue(returns):
    absorption_ratio = systemic_model.get_absorption_ratio(returns)

    # The weighted covariance of numpy with weights that halve every 250 days.
    weights = 0.5 ** (np.arange(500)[::-1] / 250)
    covariance = np.cov(returns.to_numpy()[-500:], rowvar=False, aweights=weights)
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]

    # One fifth of five assets is one eigenvector.
    assert np.isclose(absorption_ratio.iloc[-1], eigenvalues[0] / eigenvalues.sum())
    assert absorption_ratio.iloc[:499].isna().all()
    assert absorption_ratio.iloc[499:].between(0, 1).all()


def test_absorption_ratio_uses_a_fifth_of_the_assets_as_eigenvectors(returns):
    wide = pd.concat([returns, returns.add_suffix("2") * 1.5], axis=1)
    absorption_ratio = systemic_model.get_absorption_ratio(wide, window=200)

    covariance = np.cov(
        wide.to_numpy()[-200:],
        rowvar=False,
        aweights=0.5 ** (np.arange(200)[::-1] / 250),
    )
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]

    assert np.isclose(
        absorption_ratio.iloc[-1], eigenvalues[:2].sum() / eigenvalues.sum()
    )


def test_absorption_ratio_shift_standardizes_the_recent_average(returns):
    absorption_ratio = systemic_model.get_absorption_ratio(returns, window=100)
    shift = systemic_model.get_absorption_ratio_shift(absorption_ratio)

    last_year = absorption_ratio.iloc[-252:]
    expected = (absorption_ratio.iloc[-15:].mean() - last_year.mean()) / last_year.std(
        ddof=1
    )

    assert np.isclose(shift.iloc[-1], expected)


def test_financial_turbulence_is_the_mahalanobis_distance_per_asset(returns):
    turbulence = systemic_model.get_financial_turbulence(
        returns, window=1000, minimum_periods=300
    )

    history = returns.to_numpy()[-1001:-1]
    mean = history.mean(axis=0)
    covariance = np.cov(history, rowvar=False)
    today = returns.to_numpy()[-1]

    distance = mahalanobis(today, mean, np.linalg.inv(covariance)) ** 2 / ASSETS
    magnitude = ((today - mean) ** 2 / np.diag(covariance)).sum() / ASSETS

    assert np.isclose(turbulence["Turbulence"].iloc[-1], distance)
    assert np.isclose(turbulence["Magnitude Surprise"].iloc[-1], magnitude)
    assert np.isclose(turbulence["Correlation Surprise"].iloc[-1], distance / magnitude)
    # Out of sample: the first `minimum_periods` dates have no history.
    assert turbulence.iloc[:300].isna().all().all()
    # The Turbulence of normal returns averages about 1 after the division by the number of assets.
    assert 0.8 < turbulence["Turbulence"].mean() < 1.2  # noqa: PLR2004


def test_financial_turbulence_grows_the_history_to_the_window(returns):
    turbulence = systemic_model.get_financial_turbulence(
        returns, window=500, minimum_periods=300
    )

    # The 400th date uses all 400 returns before it, the last one only the last 500.
    for end, start in ((400, 0), (1199, 699)):
        history = returns.to_numpy()[start:end]
        deviation = returns.to_numpy()[end] - history.mean(axis=0)
        expected = (
            deviation
            @ np.linalg.inv(np.cov(history, rowvar=False))
            @ deviation
            / ASSETS
        )

        assert np.isclose(turbulence["Turbulence"].iloc[end], expected)


def test_systemic_measures_need_two_assets(returns):
    with pytest.raises(ValueError, match="at least 2 assets"):
        systemic_model.get_absorption_ratio(returns[["A"]])
    with pytest.raises(ValueError, match="at least 2 assets"):
        systemic_model.get_financial_turbulence(returns[["A"]])


def test_financial_turbulence_by_hand():
    # Kinlaw and Turkington (2014): the Mahalanobis distance from the history before the
    # date, per asset; the correlation surprise is its ratio to the magnitude surprise.
    returns = pd.DataFrame(
        np.random.default_rng(4).normal(0, 0.01, (40, 3)),
        index=pd.period_range("2024-01-01", periods=40, freq="D"),
    )
    history, today = returns.iloc[:-1], returns.iloc[-1]
    deviation = (today - history.mean()).to_numpy()
    turbulence = deviation @ np.linalg.inv(history.cov()) @ deviation / 3
    magnitude = np.sum(deviation**2 / history.var().to_numpy()) / 3

    result = systemic_model.get_financial_turbulence(
        returns, window=100, minimum_periods=30
    ).iloc[-1]

    np.testing.assert_allclose(
        result, [turbulence, magnitude, turbulence / magnitude], rtol=1e-8
    )
