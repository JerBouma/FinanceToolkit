"""Cointegration Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.stationarity import (
    cointegration_model,
    unitroot_model,
)


def test_get_engle_granger_cointegration_independent(recorder):
    rng = np.random.default_rng(2)
    series_a = pd.Series(np.cumsum(rng.standard_normal(500)))
    series_b = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(
        cointegration_model.get_engle_granger_cointegration(series_a, series_b).round(4)
    )


def test_get_engle_granger_cointegration_cointegrated(recorder):
    rng = np.random.default_rng(2)
    common_trend = np.cumsum(rng.standard_normal(500))
    series_a = pd.Series(common_trend + rng.standard_normal(500) * 0.1)
    series_b = pd.Series(common_trend * 2 + 5 + rng.standard_normal(500) * 0.1)
    recorder.capture(
        cointegration_model.get_engle_granger_cointegration(series_a, series_b).round(4)
    )


def test_get_johansen_cointegration_independent(recorder):
    # Three independent random walks, so Johansen should fail to reject rank 0.
    rng = np.random.default_rng(3)
    data = pd.DataFrame(
        np.column_stack([np.cumsum(rng.standard_normal(500)) for _ in range(3)]),
        columns=["A", "B", "C"],
    )
    result = cointegration_model.get_johansen_cointegration(data).round(4)

    assert not result.loc["r <= 0", "Reject (Trace, 5%)"]

    recorder.capture(result)


def test_get_johansen_cointegration_one_cointegrating_relation(recorder):
    # A and B share a trend, C does not, so exactly one relation should be found.
    rng = np.random.default_rng(7)
    common_trend = np.cumsum(rng.standard_normal(500))
    series_a = common_trend + rng.standard_normal(500) * 0.1
    series_b = 2 * common_trend + 5 + rng.standard_normal(500) * 0.1
    series_c = np.cumsum(rng.standard_normal(500))
    data = pd.DataFrame({"A": series_a, "B": series_b, "C": series_c})

    result = cointegration_model.get_johansen_cointegration(data).round(4)

    assert result.loc["r <= 0", "Reject (Trace, 5%)"]
    assert not result.loc["r <= 1", "Reject (Trace, 5%)"]

    recorder.capture(result)


def test_get_johansen_cointegration_bivariate(recorder):
    rng = np.random.default_rng(2)
    common_trend = np.cumsum(rng.standard_normal(500))
    series_a = pd.Series(common_trend + rng.standard_normal(500) * 0.1)
    series_b = pd.Series(common_trend * 2 + 5 + rng.standard_normal(500) * 0.1)
    data = pd.DataFrame({"A": series_a, "B": series_b})

    result = cointegration_model.get_johansen_cointegration(data).round(4)

    assert result.loc["r <= 0", "Reject (Trace, 5%)"]

    recorder.capture(result)


def test_get_johansen_cointegration_lags(recorder):
    rng = np.random.default_rng(7)
    common_trend = np.cumsum(rng.standard_normal(500))
    series_a = common_trend + rng.standard_normal(500) * 0.1
    series_b = 2 * common_trend + 5 + rng.standard_normal(500) * 0.1
    series_c = np.cumsum(rng.standard_normal(500))
    data = pd.DataFrame({"A": series_a, "B": series_b, "C": series_c})

    recorder.capture(
        cointegration_model.get_johansen_cointegration(data, lags=2).round(4)
    )


def test_get_johansen_cointegration_too_few_observations(recorder):
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})
    recorder.capture(cointegration_model.get_johansen_cointegration(data))


def test_get_johansen_cointegration_invalid_det_order():
    data = pd.DataFrame(
        {"A": np.arange(20, dtype=float), "B": np.arange(20, dtype=float) * 2}
    )
    try:
        cointegration_model.get_johansen_cointegration(data, det_order=2)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_johansen_cointegration_invalid_number_of_series():
    data = pd.DataFrame({"A": np.arange(20, dtype=float)})
    try:
        cointegration_model.get_johansen_cointegration(data)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_johansen_cointegration_invalid_lags():
    data = pd.DataFrame(
        {"A": np.arange(20, dtype=float), "B": np.arange(20, dtype=float) * 2}
    )
    try:
        cointegration_model.get_johansen_cointegration(data, lags=-1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_engle_granger_cointegration_short_sample():
    # With 16 observations the uncapped default lag search leaves the residual ADF regression
    # without degrees of freedom and returns a statistic of 0 with a p-value of 0.9859.
    rng = np.random.default_rng(0)
    common_trend = np.cumsum(rng.standard_normal(16))
    series_a = pd.Series(common_trend + rng.standard_normal(16) * 0.5)
    series_b = pd.Series(common_trend * 2 + 5 + rng.standard_normal(16) * 0.5)

    result = cointegration_model.get_engle_granger_cointegration(series_a, series_b)

    assert result["Engle-Granger Statistic"] < -1
    assert result["P-Value"] < 0.5  # noqa: PLR2004


def test_cointegration_tests_need_enough_observations():
    rng = np.random.default_rng(0)
    walk = pd.Series(np.cumsum(rng.normal(size=4)))
    other = walk + rng.normal(scale=0.1, size=4)

    engle_granger = cointegration_model.get_engle_granger_cointegration(walk, other)
    johansen = cointegration_model.get_johansen_cointegration(
        pd.concat([walk, other], axis=1)
    )

    # Four points used to report cointegration at p = 0.0015.
    assert np.isnan(engle_granger["P-Value"])
    assert not engle_granger["Cointegrated (5%)"]
    assert johansen["Trace Statistic"].isna().all()


def test_get_engle_granger_cointegration_matches_statsmodels_coint():
    # The residual-based test with the lag search from one decomposition gives statsmodels' coint statistic, p-value and critical values.  # noqa: E501
    stattools = pytest.importorskip("statsmodels.tsa.stattools")
    rng = np.random.default_rng(11)

    for observations in [30, 250, 1000]:
        common = np.cumsum(rng.standard_normal(observations))
        independent = common + rng.standard_normal(observations)
        for dependent in [
            2 * common + rng.standard_normal(observations),
            np.cumsum(rng.standard_normal(observations)),
        ]:
            result = cointegration_model.get_engle_granger_cointegration(
                pd.Series(dependent), pd.Series(independent)
            )
            statistic, p_value, critical_values = stattools.coint(
                dependent,
                independent,
                trend="c",
                maxlag=unitroot_model.default_max_lag(observations),
                autolag="aic",
            )

            np.testing.assert_allclose(
                result["Engle-Granger Statistic"], statistic, rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(result["P-Value"], p_value, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                result[
                    ["Critical Value 1%", "Critical Value 5%", "Critical Value 10%"]
                ].to_numpy(dtype=float),
                critical_values,
            )


def test_the_tests_run_without_the_mackinnon_functions_in_stattools(monkeypatch):
    # statsmodels 0.15 no longer has mackinnonp and mackinnoncrit in stattools, only in
    # adfvalues; without them the ADF and Engle-Granger tests give the same results.
    from statsmodels.tsa import stattools

    rng = np.random.default_rng(2)
    series_a = pd.Series(np.cumsum(rng.standard_normal(500)))
    series_b = series_a + rng.standard_normal(500)
    expected_adf = unitroot_model.get_augmented_dickey_fuller(series_a)
    expected_engle_granger = cointegration_model.get_engle_granger_cointegration(
        series_a, series_b
    )

    monkeypatch.delattr(stattools, "mackinnonp", raising=False)
    monkeypatch.delattr(stattools, "mackinnoncrit", raising=False)

    pd.testing.assert_series_equal(
        unitroot_model.get_augmented_dickey_fuller(series_a), expected_adf
    )
    pd.testing.assert_series_equal(
        cointegration_model.get_engle_granger_cointegration(series_a, series_b),
        expected_engle_granger,
    )


def simulated_cointegrated_pair(seed: int = 2, observations: int = 400):
    rng = np.random.default_rng(seed)
    shocks = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=observations)
    independent = np.cumsum(shocks[:, 1])
    errors = np.zeros(observations)
    for t in range(1, observations):
        errors[t] = 0.6 * errors[t - 1] + shocks[t, 0]
    return pd.Series(1 + 2 * independent + errors), pd.Series(independent)


def test_get_phillips_ouliaris_cointegration_matches_arch():
    # Ẑt, P̂u and P̂z equal arch's; arch scales ρ̂ - 1 in Ẑα by T where Phillips and Ouliaris (1990)
    # use T - 1, so its Ẑα is lower by exactly ρ̂ - 1.
    cointegration = pytest.importorskip("arch.unitroot.cointegration")
    dependent, independent = simulated_cointegrated_pair()
    result = cointegration_model.get_phillips_ouliaris_cointegration(
        dependent, independent, lags=5
    )
    for name, test_type in [
        ("Phillips-Ouliaris Statistic", "Zt"),
        ("Pu Statistic", "Pu"),
        ("Pz Statistic", "Pz"),
    ]:
        reference = cointegration.phillips_ouliaris(
            dependent, independent, trend="c", test_type=test_type, bandwidth=5
        )
        assert result[name] == pytest.approx(reference.stat, rel=1e-10)
    assert result["Cointegrated (5%)"]

    design = np.column_stack([np.ones(len(independent)), independent])
    target = dependent.to_numpy()
    residuals = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    rho = residuals[:-1] @ residuals[1:] / (residuals[:-1] @ residuals[:-1])
    reference = cointegration.phillips_ouliaris(
        dependent, independent, trend="c", test_type="Za", bandwidth=5
    )
    assert result["Z-Alpha Statistic"] + (rho - 1) == pytest.approx(
        reference.stat, rel=1e-10
    )


def test_get_phillips_ouliaris_residual_statistics_short_sample_matches_arch():
    # On 20 observations the divisor matters: Ẑt equals arch's (-2.37759), Ẑα follows the paper's
    # (T - 1)(ρ̂ - 1) and is -8.79622, where arch's T(ρ̂ - 1) gives -9.26044.
    cointegration = pytest.importorskip("arch.unitroot.cointegration")
    rng = np.random.default_rng(2)
    trend = np.cumsum(rng.standard_normal(300))
    errors = np.zeros(300)
    shocks = rng.standard_normal(300)
    for t in range(1, 300):
        errors[t] = 0.6 * errors[t - 1] + shocks[t]
    dependent = pd.Series((1 + 0.8 * trend + errors)[:20])
    independent = pd.Series(trend[:20])
    design = np.column_stack([np.ones(20), independent])
    residuals = dependent - design @ np.linalg.lstsq(design, dependent, rcond=None)[0]

    z_alpha, z_t = cointegration_model.get_phillips_ouliaris_residual_statistics(
        residuals.to_numpy(), 3
    )

    reference_z_t = cointegration.phillips_ouliaris(
        dependent, independent, trend="c", test_type="Zt", bandwidth=3
    ).stat
    reference_z_alpha = cointegration.phillips_ouliaris(
        dependent, independent, trend="c", test_type="Za", bandwidth=3
    ).stat
    assert z_t == pytest.approx(reference_z_t, rel=1e-10)
    assert z_t == pytest.approx(-2.37759, abs=1e-5)
    assert z_alpha == pytest.approx(-8.79622, abs=1e-5)
    assert reference_z_alpha == pytest.approx(-9.26044, abs=1e-5)


def test_get_phillips_ouliaris_cointegration_null_quantiles():
    # Two independent random walks give the 5% critical values of Phillips and Ouliaris (1990) for
    # Ẑα, P̂u and P̂z within the simulation error.
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(300):
        result = cointegration_model.get_phillips_ouliaris_cointegration(
            pd.Series(np.cumsum(rng.standard_normal(400))),
            pd.Series(np.cumsum(rng.standard_normal(400))),
            lags=4,
        )
        draws.append(
            [
                result["Z-Alpha Statistic"],
                result["Pu Statistic"],
                result["Pz Statistic"],
            ]
        )
    draws = np.array(draws)
    assert np.quantile(draws[:, 0], 0.05) == pytest.approx(-20.4935, rel=0.12)
    assert np.quantile(draws[:, 1], 0.95) == pytest.approx(33.7130, rel=0.12)
    assert np.quantile(draws[:, 2], 0.95) == pytest.approx(55.2202, rel=0.12)


def test_get_gregory_hansen_cointegration_finds_a_shifted_relation(recorder):
    # A cointegrated pair whose level shifts halfway: the Engle-Granger test misses it, the
    # Gregory-Hansen level-shift test finds it with the break at the shift.
    rng = np.random.default_rng(4)
    observations = 300
    independent = np.cumsum(rng.standard_normal(observations))
    shift = np.where(np.arange(observations) >= 150, 8.0, 0.0)
    dependent = 1 + independent + shift + 0.5 * rng.standard_normal(observations)
    index = pd.date_range("2020-01-01", periods=observations, freq="D")
    dependent, independent = pd.Series(dependent, index), pd.Series(independent, index)

    engle_granger = cointegration_model.get_engle_granger_cointegration(
        dependent, independent
    )
    result = cointegration_model.get_gregory_hansen_cointegration(
        dependent, independent
    )
    assert not engle_granger["Cointegrated (5%)"]
    assert result["Cointegrated (5%)"]
    assert abs(index.get_loc(result["Break Date"]) - 150) <= 2  # noqa: PLR2004
    recorder.capture(result.drop("Break Date").astype(float).round(4))
    for regression in ["ct", "cs"]:
        recorder.capture(
            cointegration_model.get_gregory_hansen_cointegration(
                dependent, independent, regression=regression
            )
            .drop("Break Date")
            .astype(float)
            .round(4)
        )


def test_get_gregory_hansen_cointegration_invalid_arguments():
    dependent, independent = simulated_cointegrated_pair()
    with pytest.raises(ValueError, match="regression"):
        cointegration_model.get_gregory_hansen_cointegration(
            dependent, independent, regression="t"
        )
    with pytest.raises(ValueError, match="trim"):
        cointegration_model.get_gregory_hansen_cointegration(
            dependent, independent, trim=0.6
        )


def test_cointegrating_regressions_match_arch():
    cointegration = pytest.importorskip("arch.unitroot.cointegration")
    dependent, independent = simulated_cointegrated_pair()
    y, x = dependent.to_numpy(), independent.to_numpy()

    dynamic = cointegration_model.get_dynamic_ols(
        dependent, independent, leads_lags=2, bandwidth=6
    )
    reference = cointegration.DynamicOLS(y, x, trend="c", lags=2, leads=2).fit(
        kernel="bartlett", bandwidth=6
    )
    np.testing.assert_allclose(
        dynamic[["Slope", "Intercept"]].to_numpy(dtype=float),
        reference.params.to_numpy()[:2],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        dynamic[["Slope Standard Error", "Intercept Standard Error"]].to_numpy(
            dtype=float
        ),
        reference.std_errors.to_numpy()[:2],
        rtol=1e-8,
    )

    for method, estimator in [
        ("fully_modified_ols", cointegration.FullyModifiedOLS),
        ("canonical_cointegrating_regression", cointegration.CanonicalCointegratingReg),
    ]:
        result = cointegration_model.get_fully_modified_ols(
            dependent, independent, method=method, bandwidth=6
        )
        reference = estimator(y, x, trend="c").fit(kernel="bartlett", bandwidth=6)
        np.testing.assert_allclose(
            result[["Slope", "Intercept"]].to_numpy(dtype=float),
            reference.params.to_numpy(),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            result[["Slope Standard Error", "Intercept Standard Error"]].to_numpy(
                dtype=float
            ),
            reference.std_errors.to_numpy(),
            rtol=1e-8,
        )


def test_get_dynamic_ols_chooses_leads_and_lags(recorder):
    dependent, independent = simulated_cointegrated_pair()
    result = cointegration_model.get_dynamic_ols(dependent, independent)
    assert 0 <= result["Leads and Lags"] <= int(400 ** (1 / 3))
    assert result["Slope"] == pytest.approx(2, abs=0.05)
    recorder.capture(result.round(4))


def test_get_ardl_bounds_test_matches_statsmodels():
    ardl = pytest.importorskip("statsmodels.tsa.ardl")
    rng = np.random.default_rng(5)
    observations = 300
    x = np.cumsum(rng.standard_normal(observations))
    y = np.zeros(observations)
    for t in range(1, observations):
        y[t] = (
            y[t - 1]
            - 0.2 * (y[t - 1] - 1 - 0.8 * x[t - 1])
            + 0.3 * (x[t] - x[t - 1])
            + rng.standard_normal()
        )
    dependent, independent = pd.Series(y), pd.Series(x)
    for regression, case in [("c", 3), ("ct", 5)]:
        result = cointegration_model.get_ardl_bounds_test(
            dependent, independent, regression=regression, lags=3, exogenous_lags=2
        )
        model = ardl.UECM(
            dependent, 3, pd.DataFrame({"x": independent}), 2, trend=regression
        ).fit()
        assert result["F Statistic"] == pytest.approx(
            model.bounds_test(case=case).stat, rel=1e-10
        )
        assert result["Speed of Adjustment"] == pytest.approx(
            model.params["y.L1"], rel=1e-10
        )
        assert result["Long-Run Coefficient"] == pytest.approx(
            -model.params["x.L1"] / model.params["y.L1"], rel=1e-10
        )
        assert result["Bounds Decision (5%)"] == "Cointegrated"


def test_get_ardl_bounds_test_independent_walks(recorder):
    rng = np.random.default_rng(6)
    dependent = pd.Series(np.cumsum(rng.standard_normal(300)))
    independent = pd.Series(np.cumsum(rng.standard_normal(300)))
    result = cointegration_model.get_ardl_bounds_test(dependent, independent)
    assert result["Bounds Decision (5%)"] != "Cointegrated"
    recorder.capture(result.drop("Bounds Decision (5%)").astype(float).round(4))
    with pytest.raises(ValueError, match="regression"):
        cointegration_model.get_ardl_bounds_test(dependent, independent, regression="n")


def test_get_johansen_restriction_test_matches_the_restricted_likelihood(recorder):
    # The LR statistics equal twice the drop of the VECM log-likelihood, maximised numerically with
    # the row of β (exclusion) or α (weak exogeneity) set to zero.
    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(7)
    observations = 300
    leader = np.cumsum(rng.standard_normal(observations))
    follower = np.zeros(observations)
    unrelated = np.cumsum(rng.standard_normal(observations))
    for t in range(1, observations):
        follower[t] = (
            follower[t - 1]
            - 0.3 * (follower[t - 1] - leader[t - 1])
            + rng.standard_normal()
        )
    data = pd.DataFrame(
        {"leader": leader, "follower": follower, "unrelated": unrelated}
    )
    result = cointegration_model.get_johansen_restriction_test(data, rank=1)

    s00, s01, s11, n = cointegration_model.get_johansen_moments(data.to_numpy(), 0, 1)
    eigenvalues = cointegration_model.get_reduced_rank_eigenvalues(s00, s01, s11)
    unrestricted = np.linalg.slogdet(s00)[1] + np.log(1 - eigenvalues[0])

    def log_determinant(parameters, beta_mask, alpha_mask):
        alpha = parameters[:3].reshape(3, 1) * alpha_mask
        beta = parameters[3:].reshape(3, 1) * beta_mask
        covariance = (
            s00
            - alpha @ beta.T @ s01.T
            - s01 @ beta @ alpha.T
            + alpha @ beta.T @ s11 @ beta @ alpha.T
        )
        return np.linalg.slogdet(covariance)[1]

    for position, name in enumerate(data.columns):
        mask = np.ones((3, 1))
        mask[position] = 0
        for column, masks in [
            ("Exclusion Statistic", (mask, np.ones((3, 1)))),
            ("Weak Exogeneity Statistic", (np.ones((3, 1)), mask)),
        ]:
            best = min(
                optimize.minimize(
                    log_determinant, rng.standard_normal(6), args=masks, method="BFGS"
                ).fun
                for _ in range(5)
            )
            assert result.loc[name, column] == pytest.approx(
                n * (best - unrestricted), rel=1e-4, abs=1e-4
            )

    assert not result.loc["leader", "Reject Weak Exogeneity (5%)"]
    assert result.loc["follower", "Reject Weak Exogeneity (5%)"]
    assert not result.loc["unrelated", "Reject Exclusion (5%)"]
    recorder.capture(result.astype(float).round(4))


def test_get_johansen_moments_match_statsmodels_eigenvalues():
    vecm = pytest.importorskip("statsmodels.tsa.vector_ar.vecm")
    rng = np.random.default_rng(8)
    data = np.cumsum(rng.standard_normal((250, 3)), axis=0)
    for det_order in [-1, 0]:
        eigenvalues = cointegration_model.get_reduced_rank_eigenvalues(
            *cointegration_model.get_johansen_moments(data, det_order, 2)[:3]
        )
        np.testing.assert_allclose(
            eigenvalues, np.real(vecm.coint_johansen(data, det_order, 2).eig), rtol=1e-8
        )


def test_get_johansen_restriction_test_needs_a_rank():
    rng = np.random.default_rng(9)
    data = pd.DataFrame(np.cumsum(rng.standard_normal((200, 2)), axis=0))
    with pytest.raises(ValueError, match="rank"):
        cointegration_model.get_johansen_restriction_test(data, rank=0)
    with pytest.raises(ValueError, match="det_order"):
        cointegration_model.get_johansen_restriction_test(data, rank=1, det_order=2)


def test_a_rank_of_zero_from_the_trace_test_is_data_and_a_given_one_names_the_parameter():
    from financetoolkit.utilities.error_model import InvalidArgumentError

    rng = np.random.default_rng(9)
    # Two independent random walks: the trace test finds no cointegration.
    data = pd.DataFrame(np.cumsum(rng.standard_normal((200, 2)), axis=0))

    with pytest.raises(ValueError, match="finds a cointegration rank of 0") as found:
        cointegration_model.get_johansen_restriction_test(data)
    assert not isinstance(found.value, InvalidArgumentError)
    assert "pass rank=1" in str(found.value)
    with pytest.raises(InvalidArgumentError, match=r"^rank=2 cannot be tested"):
        cointegration_model.get_johansen_restriction_test(data, rank=2)


def degenerate_pairs():
    rng = np.random.default_rng(10)
    walk = pd.Series(np.cumsum(rng.standard_normal(60)))
    constant = pd.Series(np.ones(60))
    return {
        "both constant": (constant, constant * 2),
        "constant dependent": (constant, walk),
        "constant independent": (walk, constant),
        "exactly collinear": (walk, 2 * walk + 1),
    }


@pytest.mark.parametrize("case", list(degenerate_pairs()))
@pytest.mark.parametrize(
    "test, statistic, flag",
    [
        (
            cointegration_model.get_engle_granger_cointegration,
            "Engle-Granger Statistic",
            "Cointegrated (5%)",
        ),
        (
            cointegration_model.get_phillips_ouliaris_cointegration,
            "Phillips-Ouliaris Statistic",
            "Cointegrated (5%)",
        ),
        (
            cointegration_model.get_gregory_hansen_cointegration,
            "Gregory-Hansen ADF Statistic",
            "Cointegrated (5%)",
        ),
    ],
)
def test_residual_cointegration_tests_return_nan_without_a_spread(
    case, test, statistic, flag, caplog
):
    # A constant series or an exactly collinear pair leaves residuals of rounding errors, on
    # which the Engle-Granger statistic was -inf with p = 0 and "Cointegrated" True.
    series_a, series_b = degenerate_pairs()[case]
    result = test(series_a, series_b)
    assert np.isnan(result[statistic])
    assert not result[flag]
    assert "constant" in caplog.text or "collinear" in caplog.text


@pytest.mark.parametrize("case", list(degenerate_pairs()))
def test_get_ardl_bounds_test_returns_nan_without_a_spread(case, caplog):
    series_a, series_b = degenerate_pairs()[case]
    result = cointegration_model.get_ardl_bounds_test(series_a, series_b)
    assert np.isnan(result["F Statistic"])
    assert np.isnan(result["t Statistic"])
    assert pd.isna(result["Bounds Decision (5%)"])
    assert result["F Upper Bound 5%"] == 5.73  # noqa: PLR2004
    assert "No ARDL bounds test" in caplog.text


def test_ardl_bounds_case_three_one_percent_t_bound():
    # Pesaran, Shin and Smith (2001), Table CII(iii): with k = 1 the 1% I(0) t-bound is the
    # Dickey-Fuller 1% value with a constant, -3.43, and the I(1) bound -3.82.
    assert cointegration_model.ARDL_BOUNDS["c"]["t"][2] == (-3.43, -3.82)
