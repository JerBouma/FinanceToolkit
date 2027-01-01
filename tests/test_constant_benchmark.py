"""Tests of the measures against a benchmark whose returns never change."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.etf import etf_model
from financetoolkit.performance import performance_model
from financetoolkit.portfolio.construction.optimization import optimization_model
from financetoolkit.risk.dependence import covar_model
from financetoolkit.risk.value_at_risk import var_model

# The variance pandas gives 20 returns of 0.01 is not 0 but 1e-35, made of rounding.
DATES = pd.period_range("2024-01-01", periods=20, freq="D")
ASSETS = pd.DataFrame(
    np.random.default_rng(1).normal(0, 0.01, (20, 2)), index=DATES, columns=["A", "B"]
)
BENCHMARK = pd.Series(0.01, index=DATES)


@pytest.mark.parametrize(
    "measure",
    [
        lambda: covar_model.get_market_beta(ASSETS["A"], BENCHMARK, "yearly").iloc[0],
        lambda: performance_model.get_regression_epsilon(
            ASSETS["A"], BENCHMARK, 0.1, 0.1
        ),
        lambda: list(
            performance_model.get_risk_decomposition(ASSETS["A"], BENCHMARK).values()
        ),
        lambda: list(
            performance_model.get_capital_market_line(
                ASSETS["A"], BENCHMARK, BENCHMARK * 0
            ).values()
        ),
        lambda: list(
            performance_model.get_bull_bear_beta(ASSETS["A"], BENCHMARK).values()
        ),
        lambda: var_model.get_marginal_var(
            pd.DataFrame({"A": BENCHMARK, "B": BENCHMARK}),
            pd.Series({"A": 0.5, "B": 0.5}),
            0.05,
        ),
    ],
)
def test_a_benchmark_that_never_changes_gives_no_measure(measure):
    assert BENCHMARK.var() > 0
    assert np.isnan(np.asarray(measure(), dtype=float)).all()


@pytest.mark.parametrize(
    "calculate",
    [
        lambda: optimization_model.get_expected_returns(
            ASSETS, periods_per_year=252, method="capm", benchmark_returns=BENCHMARK
        ),
        lambda: optimization_model.get_ledoit_wolf_single_factor_covariance(
            ASSETS, BENCHMARK
        ),
        lambda: optimization_model.get_market_implied_risk_aversion(
            BENCHMARK, periods_per_year=252, risk_free_rate=0.02
        ),
    ],
)
def test_the_optimization_names_a_benchmark_that_never_changes(calculate):
    with pytest.raises(ValueError, match="have no variance"):
        calculate()


def test_a_fund_has_a_tracking_error_but_no_beta_to_such_a_benchmark():
    tracking = etf_model.get_tracking(ASSETS["A"], BENCHMARK)

    assert tracking[["Correlation", "Beta", "R Squared"]].isna().all()
    assert tracking[["Tracking Difference", "Tracking Error"]].notna().all()
