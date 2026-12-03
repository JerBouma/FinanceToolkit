"""Regression Model Tests"""

import warnings

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.regression import regression_model


def test_get_ols_recovers_known_coefficients(recorder):
    # y = 2 + 3*x + noise -- OLS on a large sample should recover ~[2, 3].
    rng = np.random.default_rng(1)
    x = pd.Series(rng.standard_normal(1000), name="X")
    y = 2 + 3 * x + rng.standard_normal(1000) * 0.1
    result = regression_model.get_ols(y, x)

    assert abs(result["coefficients"][0] - 2) < 0.05
    assert abs(result["coefficients"][1] - 3) < 0.05
    assert result["r_squared"] > 0.99

    recorder.capture(regression_model.regression_summary_table(result).round(4))


def test_get_ols_matches_hand_solved_two_point_case():
    # y = 1 + 2x through three collinear points, so the fit is perfect and R^2 = 1.
    x = pd.Series([0.0, 1.0, 2.0])
    y = pd.Series([1.0, 3.0, 5.0])
    result = regression_model.get_ols(y, x)

    assert np.allclose(result["coefficients"], [1.0, 2.0], atol=1e-8)
    assert abs(result["r_squared"] - 1.0) < 1e-8
    assert np.allclose(result["residuals"], 0, atol=1e-8)


def test_get_ols_no_constant():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([2.0, 4.0, 6.0, 8.0])
    result = regression_model.get_ols(y, x, add_constant=False)

    assert result["feature_names"] == ["X1"]
    assert abs(result["coefficients"][0] - 2.0) < 1e-8


def test_get_ols_r_squared_is_nan_when_there_is_nothing_to_explain():
    # A zero total sum of squares leaves R-squared undefined, and must not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = regression_model.get_ols(
            pd.Series([0.0, 0.0, 0.0]), pd.Series([1.0, 2.0, 3.0]), add_constant=False
        )

    assert np.isnan(result["r_squared"])
    assert np.isnan(result["adjusted_r_squared"])


def test_get_ols_multivariate(recorder):
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"A": rng.standard_normal(500), "B": rng.standard_normal(500)})
    y = 1 - 2 * x["A"] + 0.5 * x["B"] + rng.standard_normal(500) * 0.05
    result = regression_model.get_ols(y, x)

    assert np.allclose(result["coefficients"], [1, -2, 0.5], atol=0.05)
    recorder.capture(regression_model.regression_summary_table(result).round(4))


def test_get_ols_invalid_type():
    try:
        regression_model.get_ols([1, 2, 3], [1, 2, 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_ols_rank_deficient():
    x = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [2.0, 4.0, 6.0, 8.0]})
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    try:
        regression_model.get_ols(y, x)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_ols_too_few_observations():
    x = pd.Series([1.0, 2.0])
    y = pd.Series([1.0, 2.0])
    try:
        regression_model.get_ols(y, x)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_ols_hac_matches_nonrobust_coefficients():
    # HAC reweights only the standard errors, so the coefficients must be identical.
    rng = np.random.default_rng(6)
    x = pd.Series(rng.standard_normal(200), name="X")
    y = 1 + 2 * x + rng.standard_normal(200) * 0.1

    nonrobust_result = regression_model.get_ols(y, x)
    hac_result = regression_model.get_ols(y, x, cov_type="HAC", lags=4)

    assert np.allclose(
        nonrobust_result["coefficients"], hac_result["coefficients"], atol=1e-8
    )
    assert hac_result["cov_type"] == "HAC"


def test_get_ols_hac_reweights_standard_errors():
    # AR(1) errors with rho near 1, so HAC and nonrobust must disagree on the errors.
    rng = np.random.default_rng(7)
    n = 300
    errors = np.zeros(n)
    for i in range(1, n):
        errors[i] = 0.9 * errors[i - 1] + rng.standard_normal()

    x = pd.Series(rng.standard_normal(n), name="X")
    y = 1 + 0.5 * x + errors

    nonrobust_result = regression_model.get_ols(y, x)
    hac_result = regression_model.get_ols(y, x, cov_type="HAC", lags=10)

    assert not np.allclose(
        hac_result["standard_errors"], nonrobust_result["standard_errors"]
    )


def test_get_ols_hac_defaults_maxlags_to_newey_west_rule():
    # Without maxlags, HAC uses floor(4 * (n / 100)^(2/9)): 4 lags for 250 observations.
    import statsmodels.api as sm

    rng = np.random.default_rng(7)
    x = pd.Series(rng.standard_normal(250), name="X")
    y = 0.5 * x + pd.Series(rng.standard_normal(250))

    assert regression_model.default_hac_maxlags(100) == 4  # noqa: PLR2004
    assert regression_model.default_hac_maxlags(250) == 4  # noqa: PLR2004
    assert regression_model.default_hac_maxlags(1000) == 6  # noqa: PLR2004

    hac_result = regression_model.get_ols(y, x, cov_type="HAC")
    reference = sm.OLS(y.to_numpy(), sm.add_constant(x.to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4}
    )
    np.testing.assert_allclose(hac_result["standard_errors"], reference.bse, rtol=1e-10)

    weights = pd.Series(np.ones(250))
    wls_result = regression_model.get_wls(y, x, weights, cov_type="HAC")
    np.testing.assert_allclose(wls_result["standard_errors"], reference.bse, rtol=1e-10)


def test_get_ols_hac_negative_maxlags():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([2.0, 4.0, 6.0, 8.0])
    try:
        regression_model.get_ols(y, x, cov_type="HAC", lags=-1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_wls_hac_matches_nonrobust_coefficients():
    rng = np.random.default_rng(8)
    x = pd.Series(rng.standard_normal(200), name="X")
    y = 1 + 2 * x + rng.standard_normal(200) * 0.1
    weights = pd.Series(np.ones(200))

    nonrobust_result = regression_model.get_wls(y, x, weights)
    hac_result = regression_model.get_wls(y, x, weights, cov_type="HAC", lags=4)

    assert np.allclose(
        nonrobust_result["coefficients"], hac_result["coefficients"], atol=1e-8
    )
    assert hac_result["cov_type"] == "HAC"


def test_get_wls_downweights_noisy_observations():
    # Weighting the precise group heavily should pull the fit toward its relationship.
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 15.0, -5.0, 20.0, -10.0])
    weights = pd.Series([100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 1.0, 1.0])

    result = regression_model.get_wls(y, x, weights)
    ols_result = regression_model.get_ols(y, x)

    # WLS should be much closer to the true slope (1.0) than unweighted OLS.
    assert abs(result["coefficients"][1] - 1.0) < abs(
        ols_result["coefficients"][1] - 1.0
    )


def test_get_wls_invalid_weights():
    x = pd.Series([1.0, 2.0, 3.0])
    y = pd.Series([1.0, 2.0, 3.0])
    weights = pd.Series([1.0, -1.0, 1.0])
    try:
        regression_model.get_wls(y, x, weights)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_gls_identity_omega_matches_ols():
    rng = np.random.default_rng(3)
    n = 200
    x = pd.Series(rng.standard_normal(n))
    y = 1 + 2 * x + rng.standard_normal(n) * 0.2

    ols_result = regression_model.get_ols(y, x)
    gls_result = regression_model.get_gls(y, x, np.eye(n))

    assert np.allclose(
        ols_result["coefficients"], gls_result["coefficients"], atol=1e-6
    )


def test_get_gls_invalid_omega_shape():
    x = pd.Series([1.0, 2.0, 3.0])
    y = pd.Series([1.0, 2.0, 3.0])
    try:
        regression_model.get_gls(y, x, np.eye(2))
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_gls_non_positive_definite_omega():
    x = pd.Series([1.0, 2.0, 3.0])
    y = pd.Series([1.0, 2.0, 3.0])
    bad_omega = np.zeros((3, 3))
    try:
        regression_model.get_gls(y, x, bad_omega)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_logistic_regression_separates_classes(recorder):
    rng = np.random.default_rng(4)
    n = 1000
    x = pd.Series(rng.standard_normal(n), name="X")
    linear = 3 * x
    prob = 1 / (1 + np.exp(-linear))
    y = pd.Series((rng.uniform(size=n) < prob).astype(float))

    result = regression_model.get_logistic_regression(y, x)

    # Recovered slope should be close to the true value of 3, and positive.
    assert result["coefficients"][1] > 2.0
    assert result["converged"]
    recorder.capture(regression_model.binary_regression_summary_table(result).round(4))


def test_get_logistic_regression_invalid_y():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([0.0, 1.0, 2.0, 1.0])
    try:
        regression_model.get_logistic_regression(y, x)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_probit_regression_separates_classes(recorder):
    rng = np.random.default_rng(5)
    n = 1000
    x = pd.Series(rng.standard_normal(n), name="X")
    linear = 2 * x
    from scipy import stats as spstats

    prob = spstats.norm.cdf(linear)
    y = pd.Series((rng.uniform(size=n) < prob).astype(float))

    result = regression_model.get_probit_regression(y, x)

    assert result["coefficients"][1] > 1.0
    assert result["converged"]
    recorder.capture(regression_model.binary_regression_summary_table(result).round(4))


def test_get_quantile_regression_median_close_to_ols_for_symmetric_noise(recorder):
    rng = np.random.default_rng(6)
    n = 1000
    x = pd.Series(rng.standard_normal(n), name="X")
    y = 1 + 2 * x + rng.standard_normal(n) * 0.3

    ols_result = regression_model.get_ols(y, x)
    qr_result = regression_model.get_quantile_regression(y, x, tau=0.5)

    # For Gaussian noise the median and mean regression coincide asymptotically.
    assert np.allclose(ols_result["coefficients"], qr_result["coefficients"], atol=0.1)
    recorder.capture(
        regression_model.quantile_regression_summary_table(qr_result).round(4)
    )


def test_get_quantile_regression_upper_tail_shifted():
    # Spread grows with x, so the 0.9 quantile line should be steeper than the 0.1.
    rng = np.random.default_rng(7)
    n = 2000
    x = pd.Series(rng.uniform(0, 10, n), name="X")
    y = 1 + x + rng.standard_normal(n) * (0.1 + 0.5 * x)

    low = regression_model.get_quantile_regression(y, x, tau=0.1)
    high = regression_model.get_quantile_regression(y, x, tau=0.9)

    assert high["coefficients"][1] > low["coefficients"][1]


def test_get_quantile_regression_with_bootstrap_standard_errors():
    rng = np.random.default_rng(8)
    n = 300
    x = pd.Series(rng.standard_normal(n), name="X")
    y = 1 + 2 * x + rng.standard_normal(n) * 0.3

    result = regression_model.get_quantile_regression(y, x, n_bootstrap=50, seed=1)

    assert result["standard_errors"] is not None
    assert len(result["standard_errors"]) == 2
    assert np.all(result["standard_errors"] > 0)


def test_get_quantile_regression_bootstrap_rejects_unconverged_replicates(monkeypatch):
    # A replicate that runs out of iterations is dropped, not folded into the SE.
    rng = np.random.default_rng(8)
    n = 300
    x = pd.Series(rng.standard_normal(n), name="X")
    y = 1 + 2 * x + rng.standard_normal(n) * 0.3

    monkeypatch.setattr(regression_model, "BOOTSTRAP_MAX_ITERATIONS", 1)

    try:
        regression_model.get_quantile_regression(y, x, n_bootstrap=50, seed=1)
        raise AssertionError("Expected ValueError")
    except ValueError as error:
        assert "converged" in str(error)


def test_get_quantile_regression_invalid_tau():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    try:
        regression_model.get_quantile_regression(y, x, tau=1.5)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_feasible_weights_follows_the_wooldridge_procedure():
    # Error variance grows with |x|, so the weights must fall as |x| grows.
    rng = np.random.default_rng(7)
    x = pd.Series(rng.standard_normal(500), name="X")
    y = 1 + 2 * x + rng.standard_normal(500) * np.exp(0.8 * x)

    weights = regression_model.get_feasible_weights(y, x)

    design = np.column_stack([np.ones(500), x])
    residuals = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    log_squared = np.log(residuals**2)
    fitted = design @ np.linalg.lstsq(design, log_squared, rcond=None)[0]
    assert np.allclose(weights, np.exp(-fitted))
    assert (weights > 0).all()
    assert weights[x.to_numpy().argmax()] < weights[x.to_numpy().argmin()]


def test_get_ar1_covariance_gives_the_prais_winsten_estimate():
    # GLS with the AR(1) structure equals OLS on the Prais-Winsten transformed data.
    rng = np.random.default_rng(3)
    n = 400
    x = pd.Series(rng.standard_normal(n), name="X")
    errors = np.zeros(n)
    for t in range(1, n):
        errors[t] = 0.6 * errors[t - 1] + rng.standard_normal()
    y = 0.5 + 1.5 * x + errors

    omega = regression_model.get_ar1_covariance(y, x)

    design = np.column_stack([np.ones(n), x])
    residuals = (y - design @ np.linalg.lstsq(design, y, rcond=None)[0]).to_numpy()
    rho = (residuals[1:] @ residuals[:-1]) / (residuals[:-1] @ residuals[:-1])
    assert np.isclose(omega[0, 1], rho)
    assert np.isclose(omega[0, 3], rho**3)
    assert 0.5 < rho < 0.7

    transform = np.eye(n) - np.diag(np.full(n - 1, rho), k=-1)
    transform[0, 0] = np.sqrt(1 - rho**2)
    expected = np.linalg.lstsq(transform @ design, transform @ y, rcond=None)[0]
    result = regression_model.get_gls(y, x, omega)
    assert np.allclose(result["coefficients"], expected)


def test_perfect_separation_is_reported_once(caplog):
    # The outcome follows the sign of x exactly: statsmodels warns on every iteration and its
    # logistic function overflows, which is collected into one message.
    x = np.linspace(-1, 1, 20)
    y = (x > 0).astype(float)

    for regression in (
        regression_model.get_logistic_regression,
        regression_model.get_probit_regression,
    ):
        caplog.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with caplog.at_level("WARNING", logger="financetoolkit"):
                regression(y, x)
        assert caplog.text.count("separates the outcomes perfectly") == 1


def test_robust_regression_matches_statsmodels():
    statsmodels_api = pytest.importorskip("statsmodels.api")
    generator = np.random.default_rng(0)
    x = generator.standard_normal((1000, 2)) * 0.01
    y = 0.0005 + x @ np.array([1.2, -0.4]) + generator.standard_t(3, 1000) * 0.01
    for method, norm in (
        ("huber", statsmodels_api.robust.norms.HuberT()),
        ("bisquare", statsmodels_api.robust.norms.TukeyBiweight()),
    ):
        ours = regression_model.get_robust_regression(y, x, method=method)
        reference = statsmodels_api.RLM(
            y, statsmodels_api.add_constant(x), M=norm
        ).fit()
        np.testing.assert_allclose(ours["coefficients"], reference.params, rtol=1e-8)
        np.testing.assert_allclose(ours["standard_errors"], reference.bse, rtol=1e-8)
        np.testing.assert_allclose(ours["p_values"], reference.pvalues, rtol=1e-6)


def test_rolling_and_expanding_ols_match_statsmodels():
    statsmodels_api = pytest.importorskip("statsmodels.api")
    rolling = pytest.importorskip("statsmodels.regression.rolling")
    generator = np.random.default_rng(1)
    x = pd.DataFrame({"B": generator.standard_normal(400) * 0.01})
    y = pd.Series(
        0.001
        + np.linspace(0.5, 1.5, 400) * x["B"]
        + generator.standard_normal(400) * 0.01
    )
    design = statsmodels_api.add_constant(x)

    ours = regression_model.get_rolling_ols(y, x, window=60)
    reference = rolling.RollingOLS(y, design, window=60).fit()
    np.testing.assert_allclose(ours.iloc[:, :2], reference.params, rtol=1e-8)
    np.testing.assert_allclose(ours.iloc[:, 2:], reference.bse, rtol=1e-8)

    # An expanding window from the 60th observation is statsmodels' window over the whole
    # sample with 60 observations at least.
    ours = regression_model.get_rolling_ols(y, x, window=60, expanding=True)
    reference = rolling.RollingOLS(
        y, design, window=400, min_nobs=60, expanding=True
    ).fit()
    np.testing.assert_allclose(ours.iloc[:, :2], reference.params, rtol=1e-8)
    assert ours.iloc[:59].isna().all().all()
