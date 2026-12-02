"""Independence Tests Model Tests"""

import numpy as np
import pandas as pd
import pytest
from statsmodels.sandbox.stats.runs import runstest_1samp
from statsmodels.tsa.stattools import bds

from financetoolkit.econometrics.diagnostics import independence_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# ruff: noqa: PLR2004


def garch_returns(count, seed):
    rng = np.random.default_rng(seed)
    returns, variance = np.zeros(count), np.ones(count)
    shocks = rng.standard_normal(count)
    for t in range(1, count):
        variance[t] = 0.1 + 0.3 * returns[t - 1] ** 2 + 0.6 * variance[t - 1]
        returns[t] = np.sqrt(variance[t]) * shocks[t]
    return returns


@pytest.mark.parametrize("cutoff", ["mean", "median"])
def test_the_runs_test_matches_statsmodels(cutoff):
    rng = np.random.default_rng(3)
    for values in [rng.standard_normal(400), np.cumsum(rng.standard_normal(60))]:
        result = independence_model.get_runs_test_statistics(values, cutoff)
        statistic, p_value = runstest_1samp(values, cutoff, correction=False)

        assert result["Z-Statistic"] == pytest.approx(statistic, rel=1e-12)
        assert result["P-Value"] == pytest.approx(p_value, rel=1e-12)


def test_the_runs_test_counts_the_runs_and_leaves_out_the_cutoff():
    values = np.array([0.01, 0.02, 0.0, -0.01, -0.03, 0.02, -0.01, 0.0, 0.01])
    result = independence_model.get_runs_test_statistics(values, "zero")

    # + + | - - | + | - | + without the two zero returns: 5 runs of 4 up and 3 down moves.
    assert result["Runs"] == 5
    assert result["Observations Above"] == 4
    assert result["Observations Below"] == 3
    assert result["Expected Runs"] == pytest.approx(2 * 4 * 3 / 7 + 1)
    assert independence_model.get_runs_test_statistics(np.ones(10), "zero").isna()[
        "Z-Statistic"
    ]


@pytest.mark.parametrize("dimension", [2, 3, 5])
@pytest.mark.parametrize("distance", [0.5, 1.5])
def test_the_bds_test_matches_statsmodels(dimension, distance):
    for values in [np.random.default_rng(7).standard_t(4, 500), garch_returns(500, 8)]:
        result = independence_model.get_bds_test_statistics(values, dimension, distance)
        statistic, p_value = bds(values, max_dim=dimension, distance=distance)

        assert result["BDS Statistic"] == pytest.approx(
            np.atleast_1d(statistic)[-1], rel=1e-10
        )
        assert result["P-Value"] == pytest.approx(np.atleast_1d(p_value)[-1], abs=1e-12)


def test_the_bds_test_finds_volatility_clustering():
    frame = pd.DataFrame(
        {
            "IID": np.random.default_rng(1).standard_normal(600),
            "GARCH": garch_returns(600, 2),
        }
    )
    result = independence_model.get_bds_test(frame)

    assert result.loc["P-Value", "IID"] > 0.05
    assert result.loc["P-Value", "GARCH"] < 0.001


def test_the_independence_tests_check_their_arguments():
    returns = pd.Series(np.arange(50.0))
    with pytest.raises(InvalidArgumentError, match="cutoff"):
        independence_model.get_runs_test(returns, cutoff="mode")
    with pytest.raises(InvalidArgumentError, match="dimension"):
        independence_model.get_bds_test(returns, dimension=1)
    with pytest.raises(InvalidArgumentError, match="distance"):
        independence_model.get_bds_test(returns, distance=0)
    assert independence_model.get_bds_test(pd.Series(np.arange(10.0))).isna().all()
