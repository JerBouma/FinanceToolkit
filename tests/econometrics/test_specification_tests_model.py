"""Specification Tests Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from financetoolkit.econometrics.regression import regression_model
from financetoolkit.econometrics.testing import specification_tests_model


def test_get_breusch_pagan_test_detects_heteroskedasticity(recorder):
    # Error variance grows with x -- textbook heteroskedasticity.
    rng = np.random.default_rng(42)
    n = 500
    x = rng.uniform(1, 10, n)
    y = 1 + 2 * x + rng.standard_normal(n) * x
    result = regression_model.get_ols(y, x)

    bp_result = specification_tests_model.get_breusch_pagan_test(result)

    assert bp_result["P-Value"] < 0.05
    assert bp_result["Reject Homoskedasticity (5%)"]
    recorder.capture(bp_result.round(4))


def test_get_breusch_pagan_test_homoskedastic_not_flagged(recorder):
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + 2 * x1 - 0.5 * x2 + rng.standard_normal(n)
    result = regression_model.get_ols(y, pd.DataFrame({"A": x1, "B": x2}))

    bp_result = specification_tests_model.get_breusch_pagan_test(result)

    assert bp_result["P-Value"] > 0.05
    assert not bp_result["Reject Homoskedasticity (5%)"]
    recorder.capture(bp_result.round(4))


def test_get_white_test_detects_heteroskedasticity(recorder):
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.uniform(1, 10, n)
    x2 = rng.standard_normal(n)
    y = 1 + 2 * x1 - 0.5 * x2 + rng.standard_normal(n) * x1
    result = regression_model.get_ols(y, pd.DataFrame({"A": x1, "B": x2}))

    white_result = specification_tests_model.get_white_test(result)

    assert white_result["P-Value"] < 0.05
    assert white_result["Reject Homoskedasticity (5%)"]
    recorder.capture(white_result.round(4))


def test_get_white_test_homoskedastic_not_flagged(recorder):
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + 2 * x1 - 0.5 * x2 + rng.standard_normal(n)
    result = regression_model.get_ols(y, pd.DataFrame({"A": x1, "B": x2}))

    white_result = specification_tests_model.get_white_test(result)

    assert white_result["P-Value"] > 0.05
    assert not white_result["Reject Homoskedasticity (5%)"]
    recorder.capture(white_result.round(4))


def test_get_white_test_detects_nonlinear_heteroskedasticity_missed_by_bp():
    # Variance depends on x^2, which White should catch more decisively than BP.
    rng = np.random.default_rng(11)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + 0.5 * x1 + 0.5 * x2 + rng.standard_normal(n) * (1 + 5 * x1**2)
    result = regression_model.get_ols(y, pd.DataFrame({"A": x1, "B": x2}))

    bp_result = specification_tests_model.get_breusch_pagan_test(result)
    white_result = specification_tests_model.get_white_test(result)

    assert white_result["Reject Homoskedasticity (5%)"]
    # White's p-value should be far more decisive than Breusch-Pagan's here.
    assert white_result["P-Value"] < bp_result["P-Value"]


def test_get_durbin_watson_test_no_autocorrelation(recorder):
    rng = np.random.default_rng(7)
    n = 300
    x = rng.standard_normal(n)
    y = 1 + 2 * x + rng.standard_normal(n) * 0.5
    result = regression_model.get_ols(y, x)

    dw_result = specification_tests_model.get_durbin_watson_test(result)

    assert 1.5 <= dw_result["Durbin-Watson Statistic"] <= 2.5
    assert dw_result["Interpretation"] == "No Strong Evidence"
    recorder.capture(dw_result)


def test_get_durbin_watson_test_detects_positive_autocorrelation(recorder):
    # AR(1) errors with high persistence, so DW should fall well below 2.
    rng = np.random.default_rng(7)
    n = 300
    x = rng.standard_normal(n)
    ar_errors = np.zeros(n)
    innovations = rng.standard_normal(n) * 0.3
    for t in range(1, n):
        ar_errors[t] = 0.9 * ar_errors[t - 1] + innovations[t]
    y = 1 + 2 * x + ar_errors
    result = regression_model.get_ols(y, x)

    dw_result = specification_tests_model.get_durbin_watson_test(result)

    assert dw_result["Durbin-Watson Statistic"] < 1.5
    assert dw_result["Interpretation"] == "Positive Autocorrelation Likely"
    recorder.capture(dw_result)


def test_get_durbin_watson_test_detects_negative_autocorrelation(recorder):
    # Alternating-sign errors, so DW should fall well above 2.
    rng = np.random.default_rng(7)
    n = 300
    x = rng.standard_normal(n)
    alt_errors = (
        np.array([((-1) ** t) for t in range(n)]) + rng.standard_normal(n) * 0.1
    )
    y = 1 + 2 * x + alt_errors
    result = regression_model.get_ols(y, x)

    dw_result = specification_tests_model.get_durbin_watson_test(result)

    assert dw_result["Durbin-Watson Statistic"] > 2.5
    assert dw_result["Interpretation"] == "Negative Autocorrelation Likely"
    recorder.capture(dw_result)


def test_get_vif_low_for_independent_regressors(recorder):
    rng = np.random.default_rng(7)
    n = 300
    x = pd.DataFrame(
        {
            "A": rng.standard_normal(n),
            "B": rng.standard_normal(n),
            "C": rng.standard_normal(n),
        }
    )

    vif_result = specification_tests_model.get_vif(x)

    assert (vif_result < 5).all()
    recorder.capture(vif_result.round(4))


def test_get_vif_detects_collinearity(recorder):
    rng = np.random.default_rng(7)
    n = 300
    a = rng.standard_normal(n)
    x = pd.DataFrame(
        {
            "A": a,
            "B": 2 * a + rng.standard_normal(n) * 0.01,  # near-perfectly collinear
            "C": rng.standard_normal(n),
        }
    )

    vif_result = specification_tests_model.get_vif(x)

    assert vif_result["A"] > 10
    assert vif_result["B"] > 10
    assert vif_result["C"] < 5
    recorder.capture(vif_result.round(4))


def test_get_vif_excludes_intercept_column():
    rng = np.random.default_rng(7)
    n = 300
    x = pd.DataFrame(
        {
            "Intercept": 1.0,
            "A": rng.standard_normal(n),
            "B": rng.standard_normal(n),
        }
    )

    vif_result = specification_tests_model.get_vif(x)

    assert "Intercept" not in vif_result.index
    assert list(vif_result.index) == ["A", "B"]


def test_get_vif_invalid_type():
    try:
        specification_tests_model.get_vif([1, 2, 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_ramsey_reset_test_linear_not_flagged(recorder):
    rng = np.random.default_rng(11)
    n = 400
    x = rng.standard_normal(n)
    y = 1 + 2 * x + rng.standard_normal(n) * 0.5
    result = regression_model.get_ols(y, x)

    reset_result = specification_tests_model.get_ramsey_reset_test(result)

    assert reset_result["P-Value"] > 0.05
    assert not reset_result["Reject Correct Specification (5%)"]
    recorder.capture(reset_result.round(4))


def test_get_ramsey_reset_test_detects_misspecification(recorder):
    # A quadratic truth fit linearly, so RESET should pick up the missing term.
    rng = np.random.default_rng(11)
    n = 400
    x = rng.uniform(-3, 3, n)
    y = 1 + 2 * x + 1.5 * x**2 + rng.standard_normal(n) * 0.5
    result = regression_model.get_ols(y, x)

    reset_result = specification_tests_model.get_ramsey_reset_test(result)

    assert reset_result["P-Value"] < 0.05
    assert reset_result["Reject Correct Specification (5%)"]
    recorder.capture(reset_result.round(4))


def test_get_ramsey_reset_test_configurable_power():
    rng = np.random.default_rng(11)
    n = 400
    x = rng.uniform(-3, 3, n)
    y = 1 + 2 * x + 1.5 * x**2 + rng.standard_normal(n) * 0.5
    result = regression_model.get_ols(y, x)

    reset_power_2 = specification_tests_model.get_ramsey_reset_test(result, power=2)
    reset_power_3 = specification_tests_model.get_ramsey_reset_test(result, power=3)

    assert reset_power_2["RESET F-Statistic"] != reset_power_3["RESET F-Statistic"]


def test_get_ramsey_reset_test_invalid_power():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(50)
    y = 1 + 2 * x + rng.standard_normal(50) * 0.5
    result = regression_model.get_ols(y, x)

    try:
        specification_tests_model.get_ramsey_reset_test(result, power=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_chow_test_no_structural_break(recorder):
    rng = np.random.default_rng(21)
    n = 400
    x = rng.standard_normal(n)
    y = 1 + 2 * x + rng.standard_normal(n) * 0.5
    result_full = regression_model.get_ols(y, x)

    chow_result = specification_tests_model.get_chow_test(
        result_full, x, y, break_index=n // 2
    )

    assert chow_result["P-Value"] > 0.05
    assert not chow_result["Reject No Structural Break (5%)"]
    recorder.capture(chow_result.round(4))


def test_get_chow_test_detects_structural_break(recorder):
    # The coefficients genuinely differ before/after the midpoint.
    rng = np.random.default_rng(21)
    n = 400
    half = n // 2
    x = rng.standard_normal(n)
    y_before = 1 + 2 * x[:half] + rng.standard_normal(half) * 0.3
    y_after = -3 - 5 * x[half:] + rng.standard_normal(n - half) * 0.3
    y = np.concatenate([y_before, y_after])
    result_full = regression_model.get_ols(y, x)

    chow_result = specification_tests_model.get_chow_test(
        result_full, x, y, break_index=half
    )

    assert chow_result["P-Value"] < 0.05
    assert chow_result["Reject No Structural Break (5%)"]
    recorder.capture(chow_result.round(4))


def test_get_chow_test_break_index_out_of_range():
    rng = np.random.default_rng(21)
    x = rng.standard_normal(50)
    y = 1 + 2 * x + rng.standard_normal(50) * 0.5
    result_full = regression_model.get_ols(y, x)

    try:
        specification_tests_model.get_chow_test(result_full, x, y, break_index=0)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass

    try:
        specification_tests_model.get_chow_test(result_full, x, y, break_index=50)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_chow_test_insufficient_observations_in_subsample():
    rng = np.random.default_rng(21)
    x = rng.standard_normal(20)
    y = 1 + 2 * x + rng.standard_normal(20) * 0.5
    result_full = regression_model.get_ols(y, x)

    try:
        specification_tests_model.get_chow_test(result_full, x, y, break_index=1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_breusch_pagan_and_white_without_constant_use_centered_auxiliary_regression():
    rng = np.random.default_rng(7)
    n = 400
    x1 = rng.uniform(1, 5, n)
    x2 = rng.standard_normal(n)
    y = 2 * x1 - 0.5 * x2 + rng.standard_normal(n) * x1
    result = regression_model.get_ols(
        y, pd.DataFrame({"A": x1, "B": x2}), add_constant=False
    )

    # Koenker's LM = n·R² of e² on a constant and the regressors, with 2 degrees of freedom.
    squared_residuals = np.asarray(result["residuals"]) ** 2
    auxiliary = np.column_stack([np.ones(n), x1, x2])
    fitted = auxiliary @ np.linalg.lstsq(auxiliary, squared_residuals, rcond=None)[0]
    r_squared = 1 - np.sum((squared_residuals - fitted) ** 2) / np.sum(
        (squared_residuals - squared_residuals.mean()) ** 2
    )
    expected_lm = n * r_squared

    bp_result = specification_tests_model.get_breusch_pagan_test(result)
    assert np.isclose(bp_result["Breusch-Pagan Statistic"], expected_lm, rtol=1e-10)
    assert np.isclose(bp_result["P-Value"], stats.chi2.sf(expected_lm, 2), rtol=1e-10)

    # White's auxiliary regression: constant, levels, squares and the cross-product (5 df).
    white_design = np.column_stack([np.ones(n), x1, x2, x1**2, x1 * x2, x2**2])
    fitted = (
        white_design @ np.linalg.lstsq(white_design, squared_residuals, rcond=None)[0]
    )
    white_lm = n * (
        1
        - np.sum((squared_residuals - fitted) ** 2)
        / np.sum((squared_residuals - squared_residuals.mean()) ** 2)
    )
    white_result = specification_tests_model.get_white_test(result)
    assert np.isclose(white_result["White Statistic"], white_lm, rtol=1e-10)
    assert np.isclose(white_result["P-Value"], stats.chi2.sf(white_lm, 5), rtol=1e-10)


def test_tests_on_the_residuals_of_a_perfect_fit_are_not_defined():
    # y = 2x leaves only rounding noise as residuals, which says nothing about their variance
    # or autocorrelation.
    x = np.random.default_rng(3).normal(size=60)
    result = regression_model.get_ols(2 * x, pd.DataFrame({"A": x}))
    for test in [
        specification_tests_model.get_breusch_pagan_test,
        specification_tests_model.get_white_test,
    ]:
        outcome = test(result)
        assert np.isnan(outcome.iloc[0])
        assert not outcome["Reject Homoskedasticity (5%)"]
    durbin_watson = specification_tests_model.get_durbin_watson_test(result)
    assert np.isnan(durbin_watson["Durbin-Watson Statistic"])


def _simulated_regression(seed: int = 0, observations: int = 300):
    generator = np.random.default_rng(seed)
    x = generator.standard_normal((observations, 2))
    errors = np.zeros(observations)
    shocks = generator.standard_normal(observations)
    for t in range(1, observations):
        errors[t] = 0.3 * errors[t - 1] + shocks[t]
    y = 0.5 + x @ np.array([1.0, -0.5]) + 0.2 * x[:, 0] ** 2 + errors
    return y, x


def test_breusch_godfrey_matches_statsmodels():
    statsmodels_diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    statsmodels_api = pytest.importorskip("statsmodels.api")
    y, x = _simulated_regression()
    # Without a constant in the regression: statsmodels adds one to the auxiliary regression
    # next to the design, and with a second constant its fit is slightly off (an SSR of 305.347
    # against 305.324 by a direct least squares fit).
    result = regression_model.get_ols(y, x, add_constant=False)
    reference = statsmodels_diagnostic.acorr_breusch_godfrey(
        statsmodels_api.OLS(y, x).fit(), nlags=3
    )
    ours = specification_tests_model.get_breusch_godfrey_test(result, lags=3)
    np.testing.assert_allclose(
        [ours["Breusch-Godfrey LM Statistic"], ours["LM P-Value"]],
        reference[:2],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        [ours["F-Statistic"], ours["F P-Value"]], reference[2:], rtol=1e-8
    )


def test_goldfeld_quandt_rainbow_and_harvey_collier_match_statsmodels():
    statsmodels_diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    statsmodels_api = pytest.importorskip("statsmodels.api")
    y, x = _simulated_regression(1)
    result = regression_model.get_ols(y, x)
    fit = statsmodels_api.OLS(y, statsmodels_api.add_constant(x)).fit()

    rainbow = specification_tests_model.get_rainbow_test(result)
    np.testing.assert_allclose(
        [rainbow["Rainbow F-Statistic"], rainbow["P-Value"]],
        statsmodels_diagnostic.linear_rainbow(fit),
        rtol=1e-8,
    )
    harvey_collier = specification_tests_model.get_harvey_collier_test(result)
    reference = statsmodels_diagnostic.linear_harvey_collier(fit)
    np.testing.assert_allclose(
        [harvey_collier["Harvey-Collier t-Statistic"], harvey_collier["P-Value"]],
        [reference.statistic, reference.pvalue],
        rtol=1e-8,
    )
    goldfeld_quandt = specification_tests_model.get_goldfeld_quandt_test(result)
    reference = statsmodels_diagnostic.het_goldfeldquandt(
        y, statsmodels_api.add_constant(x), alternative="two-sided"
    )
    np.testing.assert_allclose(
        [goldfeld_quandt["Goldfeld-Quandt F-Statistic"], goldfeld_quandt["P-Value"]],
        reference[:2],
        rtol=1e-8,
    )


def test_quandt_andrews_finds_a_break_and_keeps_its_size():
    generator = np.random.default_rng(2)
    x = generator.standard_normal((400, 1))
    beta = np.where(np.arange(400) < 250, 0.5, 1.5)
    y = beta * x[:, 0] + generator.standard_normal(400)
    design = np.column_stack([np.ones(400), x])
    result = specification_tests_model.get_quandt_andrews_test(y, design)
    assert result["Reject No Structural Break (5%)"]
    assert abs(result["Break Index"] - 250) <= 10

    # Andrews (1993) Table 1, 15% trimming: 8.68 (one parameter), 11.72 (two) at 5%.
    for statistic, parameters in ((8.68, 1), (11.72, 2)):
        assert (
            abs(
                specification_tests_model.get_quandt_andrews_p_value(
                    statistic, parameters, 0.15
                )
                - 0.05
            )
            < 0.002
        )


def test_non_nested_tests_match_statsmodels():
    statsmodels_diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    statsmodels_api = pytest.importorskip("statsmodels.api")
    generator = np.random.default_rng(3)
    z = generator.standard_normal((300, 2))
    y = 0.2 + 0.8 * z[:, 0] + 0.3 * z[:, 1] + generator.standard_normal(300)
    design_a = np.column_stack([np.ones(300), z[:, 0]])
    design_b = np.column_stack([np.ones(300), z[:, 1]])
    fit_a = statsmodels_api.OLS(y, design_a).fit()
    fit_b = statsmodels_api.OLS(y, design_b).fit()

    # statsmodels' compare_j(b, a) tests model A against model B.
    j_test = specification_tests_model.get_non_nested_test(y, design_a, design_b)
    np.testing.assert_allclose(
        [j_test["J t-Statistic"], j_test["P-Value"]],
        statsmodels_diagnostic.compare_j(fit_b, fit_a)[:2],
        rtol=1e-8,
    )
    cox = specification_tests_model.get_non_nested_test(
        y, design_a, design_b, method="cox"
    )
    reference = statsmodels_diagnostic.compare_cox(fit_a, fit_b)
    np.testing.assert_allclose(
        [cox["Cox Statistic"], cox["P-Value"]], reference, rtol=1e-8
    )
