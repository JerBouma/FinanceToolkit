"""Time Series Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.forecasting import time_series_model


def test_get_arima_forecast_recovers_ar1_coefficients(recorder):
    # y_t = 0.5 + 0.6 * y_(t-1) + e_t, so phi is near 0.6 and forecasts decay to 1.25.
    rng = np.random.default_rng(1)
    n = 3000
    phi_true, const_true = 0.6, 0.5
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = const_true + phi_true * y[t - 1] + rng.standard_normal()

    result = time_series_model.get_arima_forecast(
        pd.Series(y), p=1, d=0, q=0, forecast_steps=20
    )

    assert abs(result["ar_coefficients"][0] - phi_true) < 0.05
    assert result["converged"]

    # For d=0 the reported coefficient is the unconditional mean, not the recursion intercept.
    unconditional_mean = result["mean"]
    assert abs(unconditional_mean - const_true / (1 - phi_true)) < 0.1
    # The distance to the mean decays geometrically, so it converges by step 20.
    distance_first_step = abs(result["forecast"].iloc[0] - unconditional_mean)
    distance_last_step = abs(result["forecast"].iloc[-1] - unconditional_mean)
    assert distance_last_step < distance_first_step
    assert distance_last_step < 1e-3

    recorder.capture(time_series_model.arima_summary_table(result).round(4))


def test_get_arima_forecast_recovers_arma11_coefficients():
    # y_t = 0.5 * y_(t-1) + 0.3 * e_(t-1) + e_t
    rng = np.random.default_rng(42)
    n = 2000
    phi_true, theta_true = 0.5, 0.3
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi_true * y[t - 1] + theta_true * e[t - 1] + e[t]

    result = time_series_model.get_arima_forecast(
        pd.Series(y), p=1, d=0, q=1, forecast_steps=5, add_constant=False
    )

    assert abs(result["ar_coefficients"][0] - phi_true) < 0.1
    assert abs(result["ma_coefficients"][0] - theta_true) < 0.1
    assert result["mean"] == 0.0


def test_get_arima_forecast_differencing_undoes_correctly():
    # A pure random walk, so the forecast should stay near the last observed level.
    rng = np.random.default_rng(3)
    n = 500
    y = np.cumsum(rng.standard_normal(n)) + 50

    result = time_series_model.get_arima_forecast(
        pd.Series(y), p=1, d=1, q=0, forecast_steps=10, add_constant=False
    )

    assert abs(result["ar_coefficients"][0]) < 0.15
    # A driftless random walk's best forecast is roughly the last observed level.
    assert abs(result["forecast"].iloc[-1] - y[-1]) < 5 * np.std(np.diff(y))


def test_get_arima_forecast_invalid_type():
    try:
        time_series_model.get_arima_forecast([1, 2, 3], p=1, d=0, q=0)
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_arima_forecast_negative_order():
    try:
        time_series_model.get_arima_forecast(pd.Series([1.0, 2.0, 3.0]), p=-1, d=0, q=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_arima_forecast_p_and_q_both_zero():
    try:
        time_series_model.get_arima_forecast(pd.Series(np.arange(20.0)), p=0, d=1, q=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_arima_forecast_invalid_forecast_steps():
    try:
        time_series_model.get_arima_forecast(
            pd.Series(np.arange(20.0)), p=1, d=0, q=0, forecast_steps=0
        )
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_arima_forecast_too_few_observations():
    try:
        time_series_model.get_arima_forecast(pd.Series([1.0, 2.0, 3.0]), p=1, d=0, q=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_var_forecast_recovers_known_coefficients(recorder):
    rng = np.random.default_rng(5)
    n = 5000
    phi = np.array([[0.5, 0.2], [0.1, 0.6]])
    const = np.array([0.1, -0.2])
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = const + phi @ y[t - 1] + rng.standard_normal(2) * 0.3

    data = pd.DataFrame(y, columns=["Y1", "Y2"])
    result = time_series_model.get_var_forecast(data, lags=1, forecast_steps=5)

    fitted_phi = (
        result["coefficient_matrices"][1].loc[["Y1", "Y2"], ["Y1", "Y2"]].to_numpy()
    )
    assert np.allclose(fitted_phi, phi, atol=0.05)
    assert np.allclose(result["intercept"][["Y1", "Y2"]].to_numpy(), const, atol=0.05)

    recorder.capture(result["coefficient_matrices"][1].round(4))
    recorder.capture(result["forecast"].round(4))


def test_get_var_forecast_one_step_matches_hand_computed_recursion():
    # An exact, noiseless VAR(1), so the fit and one-step forecast should match it.
    n = 30
    y1 = [0.0]
    y2 = [0.0]
    for _ in range(1, n):
        y1.append(1 + 0.5 * y1[-1])
        y2.append(2 - 0.3 * y2[-1])
    data = pd.DataFrame({"Y1": y1, "Y2": y2})

    result = time_series_model.get_var_forecast(data, lags=1, forecast_steps=1)

    expected_y1 = 1 + 0.5 * y1[-1]
    expected_y2 = 2 - 0.3 * y2[-1]
    assert abs(result["forecast"]["Y1"].iloc[0] - expected_y1) < 1e-6
    assert abs(result["forecast"]["Y2"].iloc[0] - expected_y2) < 1e-6


def test_get_var_forecast_invalid_type():
    try:
        time_series_model.get_var_forecast([1, 2, 3], lags=1)
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_var_forecast_invalid_lags():
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})
    try:
        time_series_model.get_var_forecast(data, lags=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_var_forecast_single_column():
    data = pd.DataFrame({"A": np.arange(20.0)})
    try:
        time_series_model.get_var_forecast(data, lags=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_var_forecast_too_few_observations():
    data = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})
    try:
        time_series_model.get_var_forecast(data, lags=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_var_forecast_invalid_forecast_steps():
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.standard_normal((50, 2)), columns=["A", "B"])
    try:
        time_series_model.get_var_forecast(data, lags=1, forecast_steps=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def _fit_bivariate_var(seed: int = 5, n: int = 5000) -> dict:
    rng = np.random.default_rng(seed)
    phi = np.array([[0.5, 0.2], [0.1, 0.6]])
    const = np.array([0.1, -0.2])
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = const + phi @ y[t - 1] + rng.standard_normal(2) * 0.3

    data = pd.DataFrame(y, columns=["Y1", "Y2"])
    return time_series_model.get_var_forecast(data, lags=1, forecast_steps=1)


def test_get_impulse_response_function_impact_response_matches_shock_std(recorder):
    # At impact, the own-shock response is the Cholesky diagonal and cross ones are 0.
    var_result = _fit_bivariate_var()
    irf = time_series_model.get_impulse_response_function(var_result, periods=5)

    # Sigma_u divides by T - (k * p + 1), the parameters each equation estimates, not
    # by the T - 1 a plain sample covariance would use.
    residuals = var_result["residuals"][["Y1", "Y2"]].dropna().to_numpy()
    degrees_of_freedom = len(residuals) - (2 * var_result["lags"] + 1)
    cholesky_factor = np.linalg.cholesky(residuals.T @ residuals / degrees_of_freedom)

    assert abs(irf["responses"]["Y1"].loc[0, "Y1"] - cholesky_factor[0, 0]) < 1e-8
    assert abs(irf["responses"]["Y2"].loc[0, "Y1"]) < 1e-8

    recorder.capture(irf["responses"]["Y1"].round(4))


def test_get_impulse_response_function_reduced_form_impact_is_identity():
    # The non-orthogonalized IRF at horizon 0 is the identity, by definition.
    var_result = _fit_bivariate_var()
    irf = time_series_model.get_impulse_response_function(
        var_result, periods=3, orthogonalized=False
    )

    assert abs(irf["responses"]["Y1"].loc[0, "Y1"] - 1.0) < 1e-8
    assert abs(irf["responses"]["Y1"].loc[0, "Y2"]) < 1e-8


def test_get_impulse_response_function_invalid_type():
    try:
        time_series_model.get_impulse_response_function([1, 2, 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_impulse_response_function_invalid_periods():
    var_result = _fit_bivariate_var()
    try:
        time_series_model.get_impulse_response_function(var_result, periods=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_variance_decomposition_rows_sum_to_one(recorder):
    var_result = _fit_bivariate_var()
    fevd = time_series_model.get_variance_decomposition(var_result, periods=8)

    for variable in ["Y1", "Y2"]:
        row_sums = fevd["decomposition"][variable].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-8)

    recorder.capture(fevd["decomposition"]["Y2"].round(4))


def test_get_variance_decomposition_horizon_one_first_variable_is_all_own_shock():
    # At horizon 1 the first Cholesky-ordered variable owns all of its error variance.
    var_result = _fit_bivariate_var()
    fevd = time_series_model.get_variance_decomposition(var_result, periods=5)

    assert abs(fevd["decomposition"]["Y1"].loc[1, "Y1"] - 1.0) < 1e-8
    assert abs(fevd["decomposition"]["Y1"].loc[1, "Y2"]) < 1e-8


def test_get_variance_decomposition_matches_irf_manual_computation():
    # Recompute the share by hand from irf['responses'] and confirm it matches.
    var_result = _fit_bivariate_var()
    periods = 6
    irf = time_series_model.get_impulse_response_function(var_result, periods=periods)
    fevd = time_series_model.get_variance_decomposition(var_result, periods=periods)

    horizon = 4
    variable = "Y2"
    numerators = {
        shock: irf["responses"][shock][variable].loc[0 : horizon - 1].pow(2).sum()
        for shock in ["Y1", "Y2"]
    }
    total = sum(numerators.values())
    for shock in ["Y1", "Y2"]:
        expected_share = numerators[shock] / total
        assert (
            abs(fevd["decomposition"][variable].loc[horizon, shock] - expected_share)
            < 1e-8
        )


def test_get_variance_decomposition_invalid_type():
    try:
        time_series_model.get_variance_decomposition([1, 2, 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_variance_decomposition_invalid_periods():
    var_result = _fit_bivariate_var()
    try:
        time_series_model.get_variance_decomposition(var_result, periods=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_vecm_forecast_identifies_rank_one_and_mean_reverts(recorder):
    # A and B share a trend, so one relation is found and the spread mean-reverts.
    rng = np.random.default_rng(3)
    n = 500
    common_trend = np.cumsum(rng.standard_normal(n))
    series_a = common_trend + rng.standard_normal(n) * 0.2
    series_b = common_trend * 1.5 + 3 + rng.standard_normal(n) * 0.2
    data = pd.DataFrame({"A": series_a, "B": series_b})

    result = time_series_model.get_vecm_forecast(data, lags=1, forecast_steps=20)

    assert result["rank"] == 1
    assert result["cointegrating_vectors"].shape == (2, 1)

    beta = result["cointegrating_vectors"].to_numpy()
    spread_forecast = (result["forecast"].to_numpy() @ beta).flatten()

    # The spread should stabilize, moving far less at the end than at the start.
    early_movement = abs(spread_forecast[2] - spread_forecast[0])
    late_movement = abs(spread_forecast[-1] - spread_forecast[-3])
    assert late_movement < early_movement

    # And it should have essentially flattened out by the end of the horizon.
    assert late_movement < 0.05

    recorder.capture(result["cointegrating_vectors"].round(4))


def test_get_vecm_forecast_mean_reverts_more_than_naive_var_in_differences():
    # A VECM should converge more tightly than a VAR-in-differences, which can drift.
    rng = np.random.default_rng(3)
    n = 500
    common_trend = np.cumsum(rng.standard_normal(n))
    series_a = common_trend + rng.standard_normal(n) * 0.2
    series_b = common_trend * 1.5 + 3 + rng.standard_normal(n) * 0.2
    data = pd.DataFrame({"A": series_a, "B": series_b})

    vecm_result = time_series_model.get_vecm_forecast(data, lags=1, forecast_steps=20)
    beta = vecm_result["cointegrating_vectors"].to_numpy()

    differences = data.diff().dropna()
    var_result = time_series_model.get_var_forecast(
        differences, lags=1, forecast_steps=20
    )
    level_path = data.to_numpy()[-1] + np.cumsum(
        var_result["forecast"].to_numpy(), axis=0
    )
    naive_spread = level_path @ beta

    vecm_spread = (vecm_result["forecast"].to_numpy() @ beta).flatten()

    vecm_late_movement = abs(vecm_spread[-1] - vecm_spread[-3])
    naive_late_movement = abs(naive_spread[-1] - naive_spread[-3])

    assert vecm_late_movement < naive_late_movement


def test_get_vecm_forecast_no_cointegration_raises():
    rng = np.random.default_rng(2)
    n = 500
    data = pd.DataFrame(
        {
            "A": np.cumsum(rng.standard_normal(n)),
            "B": np.cumsum(rng.standard_normal(n)),
        }
    )
    try:
        time_series_model.get_vecm_forecast(data, lags=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_vecm_forecast_invalid_type():
    try:
        time_series_model.get_vecm_forecast([1, 2, 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_vecm_forecast_invalid_lags():
    data = pd.DataFrame({"A": np.arange(20.0), "B": np.arange(20.0) * 2})
    try:
        time_series_model.get_vecm_forecast(data, lags=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_vecm_forecast_invalid_significance():
    data = pd.DataFrame({"A": np.arange(20.0), "B": np.arange(20.0) * 2})
    try:
        time_series_model.get_vecm_forecast(data, significance=0.5)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_arima_forecast_reports_the_drift_of_the_differenced_series():
    # The second difference is an AR(1) around 0.3; statsmodels estimates the trend as
    # b * t^2 in levels, so the drift of the twice-differenced series is 2! * b.
    rng = np.random.default_rng(0)
    n = 600
    second_difference = np.zeros(n)
    for t in range(1, n):
        second_difference[t] = (
            0.3 + 0.5 * (second_difference[t - 1] - 0.3) + rng.standard_normal()
        )

    for d, level in (
        (1, np.cumsum(second_difference)),
        (2, np.cumsum(np.cumsum(second_difference))),
    ):
        result = time_series_model.get_arima_forecast(
            pd.Series(level), p=1, d=d, q=0, forecast_steps=1
        )
        sample_drift = np.diff(level, d).mean()

        assert abs(result["mean"] - sample_drift) < 0.02
        assert time_series_model.arima_summary_table(result).index[0] == "Drift"


def _correlated_var2(n=500, seed=3):
    # A VAR(2) in three variables with contemporaneously correlated shocks.
    rng = np.random.default_rng(seed)
    first = np.array([[0.3, 0.1, 0.0], [0.2, 0.2, 0.1], [0.0, 0.3, 0.4]])
    second = np.array([[0.1, 0.0, 0.0], [0.0, -0.1, 0.05], [0.05, 0.0, 0.1]])
    loading = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.3, 0.4, 1.0]])
    y = np.zeros((n, 3))
    for t in range(2, n):
        y[t] = first @ y[t - 1] + second @ y[t - 2] + loading @ rng.standard_normal(3)
    return pd.DataFrame(y, columns=["A", "B", "C"])


def test_get_generalized_variance_decomposition_matches_statsmodels_ma_rep():
    # Built independently from statsmodels' VAR moving-average matrices and residual
    # covariance with the formula of Pesaran and Shin (1998), normalized per row.
    from statsmodels.tsa.api import VAR

    data = _correlated_var2()
    horizon = 10
    result = VAR(data).fit(2)
    psi = result.ma_rep(horizon - 1)
    sigma = np.asarray(result.sigma_u)

    expected = np.zeros((3, 3))
    for i in range(3):
        denominator = sum(psi[h][i] @ sigma @ psi[h][i] for h in range(horizon))
        for j in range(3):
            numerator = sum((psi[h][i] @ sigma[:, j]) ** 2 for h in range(horizon))
            expected[i, j] = numerator / sigma[j, j] / denominator
    expected = expected / expected.sum(axis=1, keepdims=True)

    var_result = time_series_model.get_var_forecast(data, lags=2)
    decomposition = time_series_model.get_generalized_variance_decomposition(
        var_result, periods=horizon
    )
    np.testing.assert_allclose(decomposition.to_numpy(), expected, atol=1e-12)


def test_get_generalized_variance_decomposition_one_step_is_the_squared_correlation():
    # At H = 1 (Psi_0 = I) theta_ij = sigma_ij^2 / (sigma_ii * sigma_jj), the squared residual
    # correlation, so a normalized row of a bivariate VAR is 1 / (1 + rho^2), rho^2 / (1 + rho^2).
    data = _correlated_var2()[["A", "B"]]
    var_result = time_series_model.get_var_forecast(data, lags=1)
    rho = np.corrcoef(var_result["residuals"].to_numpy().T)[0, 1]

    decomposition = time_series_model.get_generalized_variance_decomposition(
        var_result, periods=1
    )
    expected = np.array([[1, rho**2], [rho**2, 1]]) / (1 + rho**2)
    np.testing.assert_allclose(decomposition.to_numpy(), expected, atol=1e-12)


def test_get_generalized_variance_decomposition_does_not_depend_on_the_order():
    data = _correlated_var2()
    original = time_series_model.get_generalized_variance_decomposition(
        time_series_model.get_var_forecast(data, lags=2)
    )
    reordered = time_series_model.get_generalized_variance_decomposition(
        time_series_model.get_var_forecast(data[["C", "A", "B"]], lags=2)
    )
    pd.testing.assert_frame_equal(
        reordered.loc[original.index, original.columns], original, atol=1e-12
    )


def test_get_connectedness(recorder):
    var_result = time_series_model.get_var_forecast(_correlated_var2(), lags=2)
    result = time_series_model.get_connectedness(var_result, periods=10)
    shares = result["decomposition"].to_numpy()

    # Total = off-diagonal sum / N; what all variables receive equals what they transmit.
    assert result["total"] == (
        pytest.approx((shares.sum() - np.trace(shares)) / 3, rel=1e-12)
    )
    assert result["to_others"].sum() == pytest.approx(result["from_others"].sum())
    assert result["net"].sum() == pytest.approx(0, abs=1e-12)
    assert result["from_others"]["A"] == pytest.approx(shares[0, 1] + shares[0, 2])
    assert result["to_others"]["A"] == pytest.approx(shares[1, 0] + shares[2, 0])

    table = time_series_model.connectedness_summary_table(result)
    assert list(table.index) == ["A", "B", "C", "To Others", "Net"]
    assert table.loc["To Others", "From Others"] == pytest.approx(result["total"])

    recorder.capture(table.round(6))


def test_get_rolling_connectedness_matches_the_last_window():
    data = _correlated_var2(n=260)
    rolling = time_series_model.get_rolling_connectedness(data, lags=2, window=200)

    assert len(rolling) == 61
    assert list(rolling.columns) == ["Total", "A", "B", "C"]
    for end in [200, 260]:
        window = data.iloc[end - 200 : end]
        result = time_series_model.get_connectedness(
            time_series_model.get_var_forecast(window, lags=2), periods=10
        )
        assert rolling.loc[end - 1, "Total"] == pytest.approx(
            result["total"], rel=1e-10
        )
        np.testing.assert_allclose(
            rolling.loc[end - 1, ["A", "B", "C"]].to_numpy(dtype=float),
            result["net"].to_numpy(),
            atol=1e-12,
        )

    with pytest.raises(ValueError, match="window"):
        time_series_model.get_rolling_connectedness(data, window=300)
    with pytest.raises(ValueError, match="too few"):
        time_series_model.get_rolling_connectedness(data, lags=2, window=10)


def test_local_projections_match_statsmodels_and_recover_the_response():
    import statsmodels.api as sm  # noqa: PLC0415

    rng = np.random.default_rng(2)
    count = 600
    shock = rng.standard_normal(count)
    response = np.zeros(count)
    for t in range(1, count):
        response[t] = (
            0.5 * response[t - 1]
            + 0.8 * shock[t]
            + 0.3 * shock[t - 1]
            + 0.5 * rng.standard_normal()
        )

    result = time_series_model.get_local_projections(
        pd.Series(response), pd.Series(shock), horizons=4, lags=2
    )

    horizon, lags = 3, 2
    dates = np.arange(lags, count - horizon)
    design = sm.add_constant(
        np.column_stack(
            [shock[dates]]
            + [response[dates - lag] for lag in (1, 2)]
            + [shock[dates - lag] for lag in (1, 2)]
        )
    )
    fit = sm.OLS(response[dates + horizon], design).fit(
        cov_type="HAC", cov_kwds={"maxlags": horizon + 1, "use_correction": False}
    )
    assert result.loc[3, "Response"] == pytest.approx(fit.params[1])
    assert result.loc[3, "Standard Error"] == pytest.approx(fit.bse[1])
    assert result.loc[3, "Observations"] == len(dates)

    # The true responses are 0.8, 0.7, 0.35 and 0.175.
    np.testing.assert_allclose(
        result["Response"].iloc[:4], [0.8, 0.7, 0.35, 0.175], atol=0.08
    )
    assert (result["Lower"] < result["Response"]).all()

    cumulative = time_series_model.get_local_projections(
        pd.Series(response), pd.Series(shock), horizons=2, lags=1, cumulative=True
    )
    np.testing.assert_allclose(cumulative["Response"], [0.8, 1.5, 1.85], atol=0.1)


def _simulated_var(observations: int = 800) -> pd.DataFrame:
    generator = np.random.default_rng(0)
    values = np.zeros((observations, 3))
    shocks = generator.standard_t(5, (observations, 3))
    coefficients = np.array([[0.3, 0.1, 0.0], [0.0, 0.2, 0.1], [0.1, 0.0, 0.1]])
    for t in range(1, observations):
        values[t] = coefficients @ values[t - 1] + shocks[t]
    return pd.DataFrame(values, columns=["A", "B", "C"])


def test_var_lag_order_matches_statsmodels():
    vector_ar = pytest.importorskip("statsmodels.tsa.api")
    data = _simulated_var()
    ours = time_series_model.get_var_lag_order(data, max_lags=8)
    reference = vector_ar.VAR(data).select_order(8)
    for ours_name, reference_name in (
        ("AIC", "aic"),
        ("BIC", "bic"),
        ("HQ", "hqic"),
        ("FPE", "fpe"),
    ):
        np.testing.assert_allclose(
            ours[ours_name], reference.ics[reference_name], rtol=1e-10
        )
    assert time_series_model.get_var_lags(data, "bic", 8) == reference.bic


def test_var_diagnostics_match_statsmodels():
    vector_ar = pytest.importorskip("statsmodels.tsa.api")
    data = _simulated_var()
    ours = time_series_model.get_var_diagnostics(
        time_series_model.get_var_forecast(data, 2), lags=10
    )
    reference = vector_ar.VAR(data).fit(2)
    assert ours["Largest Root Modulus"] == pytest.approx(
        np.max(1 / np.abs(reference.roots)), rel=1e-10
    )
    assert ours["Stable"]
    whiteness = reference.test_whiteness(10, adjusted=True)
    assert ours["Portmanteau Statistic"] == pytest.approx(
        whiteness.test_statistic, rel=1e-10
    )
    assert ours["Portmanteau Degrees of Freedom"] == whiteness.df
    assert ours["Normality Statistic"] == pytest.approx(
        reference.test_normality().test_statistic, rel=1e-10
    )


def test_var_arch_test_size():
    # Independent normal residuals reject about 5% of the time.
    rejections = [
        time_series_model.get_var_diagnostics(
            time_series_model.get_var_forecast(
                pd.DataFrame(np.random.default_rng(seed).standard_normal((500, 2))), 1
            ),
            lags=10,
            arch_lags=5,
        )["ARCH P-Value"]
        < 0.05
        for seed in range(100)
    ]
    assert np.mean(rejections) < 0.1


def test_arima_order_selection_finds_the_order():
    pytest.importorskip("statsmodels")
    generator = np.random.default_rng(0)
    shocks = generator.standard_normal(600)
    values = np.zeros(600)
    for t in range(1, 600):
        values[t] = 0.5 * values[t - 1] + shocks[t] + 0.4 * shocks[t - 1]
    assert time_series_model.get_arima_order(pd.Series(values)) == (1, 0, 1)
    assert time_series_model.get_arima_order(pd.Series(np.cumsum(values) + 100)) == (
        1,
        1,
        1,
    )


def test_arima_aicc_and_order_handle_zero_division_fit_failure():
    pytest.importorskip("statsmodels")
    linear = pd.Series(np.arange(1, 31, dtype=float))

    assert np.isinf(time_series_model.get_arima_aicc(linear, 0, 1, 1, True))
    assert time_series_model.get_arima_order(linear) == (1, 1, 0)
