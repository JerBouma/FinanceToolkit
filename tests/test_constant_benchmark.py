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


@pytest.mark.parametrize(
    "benchmark",
    [
        BENCHMARK,
        # Price-ratio rounding noise (ptp = 1e-15) on an otherwise flat benchmark.
        pd.Series(
            [0.01, 0.01 + 1e-15] * 10,
            index=DATES,
        ),
    ],
)
def test_rolling_beta_correlation_r_squared_and_estimators_leave_constant_benchmark_empty(
    benchmark,
):
    assert performance_model.get_beta(ASSETS, benchmark, window=5).isna().all().all()
    assert (
        performance_model.get_frazzini_pedersen_beta(
            ASSETS,
            benchmark,
            volatility_window=5,
            correlation_window=6,
            minimum_volatility_observations=5,
            minimum_correlation_observations=6,
        )
        .isna()
        .all()
        .all()
    )
    assert (
        performance_model.get_correlation(ASSETS, benchmark, window=5)
        .isna()
        .all()
        .all()
    )
    assert (
        performance_model.get_r_squared(ASSETS, benchmark, window=5).isna().all().all()
    )
    assert performance_model.get_correlation(ASSETS, benchmark).isna().all()
    assert performance_model.get_r_squared(ASSETS, benchmark).isna().all()
    assert (
        performance_model.get_beta_estimate(ASSETS, benchmark, method="dimson")
        .isna()
        .all()
    )


def test_constant_asset_with_rounding_noise_leaves_correlation_and_r_squared_empty():
    noisy_constant = pd.DataFrame(
        {
            "Flat": np.full(len(DATES), 0.002),
            "NoisyFlat": np.where(np.arange(len(DATES)) % 2 == 0, 100.0, 100.0 + 1e-13)
            / 50_000.0,
        },
        index=DATES,
    )
    varying = pd.Series(
        np.random.default_rng(7).normal(0.0, 0.01, len(DATES)), index=DATES
    )

    assert performance_model.get_correlation(noisy_constant, varying).isna().all()
    assert (
        performance_model.get_correlation(noisy_constant, varying, window=5)
        .isna()
        .all()
        .all()
    )
    assert performance_model.get_r_squared(noisy_constant, varying).isna().all()
    assert (
        performance_model.get_r_squared(noisy_constant, varying, window=5)
        .isna()
        .all()
        .all()
    )

    # Within-period MultiIndex should leave only the constant period empty.
    multi_index = pd.MultiIndex.from_product(
        [[2024, 2025], pd.period_range("2024-01-01", periods=6, freq="D")]
    )
    period_asset = pd.DataFrame(
        {
            "Always": np.concatenate([np.full(6, 0.01), varying.iloc[:6].to_numpy()]),
            "NoisyThenVarying": np.concatenate(
                [
                    np.where(np.arange(6) % 2 == 0, 100.0, 100.0 + 1e-13) / 50_000.0,
                    varying.iloc[6:12].to_numpy(),
                ]
            ),
        },
        index=multi_index,
    )
    period_benchmark = pd.Series(
        np.random.default_rng(9).normal(0.0, 0.01, len(multi_index)),
        index=multi_index,
    )
    corr_within = performance_model.get_correlation(period_asset, period_benchmark)
    r2_within = performance_model.get_r_squared(period_asset, period_benchmark)
    assert corr_within.loc[2024].isna().all()
    assert corr_within.loc[2025].notna().all()
    assert r2_within.loc[2024].isna().all()
    assert r2_within.loc[2025].notna().all()


def test_r_squared_rolling_requires_three_observations_and_stays_bounded_by_one():
    rng = np.random.default_rng(11)
    benchmark = pd.Series(rng.normal(0.0, 0.01, len(DATES)), index=DATES)
    # Perfectly collinear series where floating-point correlation can slightly exceed 1.0.
    collinear = pd.DataFrame({"Exact": 2.0 * benchmark, "Shifted": -0.5 * benchmark})

    r2_window_2 = performance_model.get_r_squared(collinear, benchmark, window=2)
    assert r2_window_2.isna().all().all()

    r2_window_5 = performance_model.get_r_squared(collinear, benchmark, window=5)
    valid = r2_window_5.dropna()
    assert not valid.empty
    assert (valid >= 0.0).all().all()
    assert (valid <= 1.0).all().all()
    np.testing.assert_allclose(valid.to_numpy(), 1.0, atol=1e-12)


@pytest.mark.parametrize("window", [2, 5])
def test_rolling_r_squared_of_one_asset_is_a_series(window):
    benchmark = ASSETS["B"]
    result = performance_model.get_r_squared(ASSETS["A"], benchmark, window=window)
    frame = performance_model.get_r_squared(ASSETS[["A"]], benchmark, window=window)

    assert isinstance(result, pd.Series)
    pd.testing.assert_series_equal(result, frame["A"], check_names=False)
    assert result.notna().any() == (window >= 3)
