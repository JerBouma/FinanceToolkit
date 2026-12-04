"""Hypothesis Testing Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from financetoolkit.econometrics.regression import regression_model
from financetoolkit.econometrics.testing import hypothesis_testing_model


def test_get_two_sample_t_test_detects_known_large_difference(recorder):
    # A known 5 vs 0 mean difference should be flagged and match scipy exactly.
    rng = np.random.default_rng(0)
    sample_a = pd.Series(rng.normal(loc=5.0, scale=1.0, size=200))
    sample_b = pd.Series(rng.normal(loc=0.0, scale=1.0, size=200))

    result = hypothesis_testing_model.get_two_sample_t_test(sample_a, sample_b)
    expected = stats.ttest_ind(sample_a, sample_b, equal_var=False)

    assert np.isclose(result["t-Statistic"], expected.statistic)
    assert np.isclose(result["P-Value"], expected.pvalue)
    assert np.isclose(result["Degrees of Freedom"], expected.df)
    assert result["P-Value"] < 0.001

    recorder.capture(result.round(4))


def test_get_two_sample_t_test_no_true_difference():
    # Two samples from the identical distribution should not be flagged.
    rng = np.random.default_rng(1)
    sample_a = pd.Series(rng.normal(loc=0.0, scale=1.0, size=200))
    sample_b = pd.Series(rng.normal(loc=0.0, scale=1.0, size=200))

    result = hypothesis_testing_model.get_two_sample_t_test(sample_a, sample_b)

    assert result["P-Value"] > 0.05


def test_get_two_sample_t_test_equal_variance_matches_scipy_pooled():
    rng = np.random.default_rng(2)
    sample_a = rng.normal(loc=5.0, scale=1.0, size=150)
    sample_b = rng.normal(loc=0.0, scale=1.0, size=150)

    result = hypothesis_testing_model.get_two_sample_t_test(
        sample_a, sample_b, equal_variance=True
    )
    expected = stats.ttest_ind(sample_a, sample_b, equal_var=True)

    assert np.isclose(result["t-Statistic"], expected.statistic)
    assert np.isclose(result["P-Value"], expected.pvalue)
    # Pooled (Student's) degrees of freedom is exactly n_a + n_b - 2.
    assert result["Degrees of Freedom"] == len(sample_a) + len(sample_b) - 2


def test_get_two_sample_t_test_accepts_numpy_arrays():
    rng = np.random.default_rng(3)
    sample_a = rng.standard_normal(50)
    sample_b = rng.standard_normal(50) + 3

    result = hypothesis_testing_model.get_two_sample_t_test(sample_a, sample_b)

    assert result["P-Value"] < 0.05


def _fit_nested_models(y: np.ndarray, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray):
    restricted = regression_model.get_ols(y, pd.DataFrame({"x1": x1}))
    unrestricted = regression_model.get_ols(
        y, pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    )
    return restricted, unrestricted


def test_get_f_test_fails_to_reject_when_coefficients_are_truly_zero(recorder):
    # x2 and x3 are pure noise, so the F-test should not reject the restriction.
    rng = np.random.default_rng(4)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + rng.standard_normal(n) * 0.5

    restricted, unrestricted = _fit_nested_models(y, x1, x2, x3)
    result = hypothesis_testing_model.get_f_test(restricted, unrestricted)

    assert not result["Reject Restrictions (5%)"]
    recorder.capture(result.round(4))


def test_get_f_test_rejects_when_coefficients_are_truly_nonzero():
    # x2, x3 now have large true coefficients -- the F-test should reject.
    rng = np.random.default_rng(5)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + 5 * x2 - 4 * x3 + rng.standard_normal(n) * 0.5

    restricted, unrestricted = _fit_nested_models(y, x1, x2, x3)
    result = hypothesis_testing_model.get_f_test(restricted, unrestricted)

    assert result["Reject Restrictions (5%)"]
    assert result["P-Value"] < 0.001


def test_get_f_test_invalid_nesting_direction():
    rng = np.random.default_rng(6)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + x1 + rng.standard_normal(n) * 0.1

    smaller = regression_model.get_ols(y, pd.Series(x1, name="x1"))
    larger = regression_model.get_ols(y, pd.DataFrame({"x1": x1, "x2": x2}))
    try:
        # Swapped -- "restricted" has more parameters than "unrestricted".
        hypothesis_testing_model.get_f_test(larger, smaller)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_f_test_mismatched_observations():
    rng = np.random.default_rng(7)
    small_result = regression_model.get_ols(
        rng.standard_normal(50), pd.Series(rng.standard_normal(50))
    )
    large_result = regression_model.get_ols(
        rng.standard_normal(100),
        pd.DataFrame({"a": rng.standard_normal(100), "b": rng.standard_normal(100)}),
    )
    try:
        hypothesis_testing_model.get_f_test(small_result, large_result)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_likelihood_ratio_test_fails_to_reject_when_coefficients_are_truly_zero(
    recorder,
):
    rng = np.random.default_rng(4)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + rng.standard_normal(n) * 0.5

    restricted, unrestricted = _fit_nested_models(y, x1, x2, x3)
    result = hypothesis_testing_model.get_likelihood_ratio_test(
        restricted, unrestricted
    )

    assert not result["Reject Restrictions (5%)"]
    recorder.capture(result.round(4))


def test_get_likelihood_ratio_test_rejects_when_coefficients_are_truly_nonzero():
    rng = np.random.default_rng(5)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + 5 * x2 - 4 * x3 + rng.standard_normal(n) * 0.5

    restricted, unrestricted = _fit_nested_models(y, x1, x2, x3)
    result = hypothesis_testing_model.get_likelihood_ratio_test(
        restricted, unrestricted
    )

    assert result["Reject Restrictions (5%)"]
    assert result["P-Value"] < 0.001


def test_get_likelihood_ratio_test_agrees_with_f_test_direction():
    # For large samples the F-test and LR-test should agree on the decision.
    rng = np.random.default_rng(8)
    n = 2000
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + 3 * x2 + rng.standard_normal(n) * 0.5

    restricted, unrestricted = _fit_nested_models(y, x1, x2, x3)
    f_result = hypothesis_testing_model.get_f_test(restricted, unrestricted)
    lr_result = hypothesis_testing_model.get_likelihood_ratio_test(
        restricted, unrestricted
    )

    assert f_result["Reject Restrictions (5%)"] == lr_result["Reject Restrictions (5%)"]


def test_get_likelihood_ratio_test_invalid_nesting_direction():
    rng = np.random.default_rng(6)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + x1 + rng.standard_normal(n) * 0.1

    smaller = regression_model.get_ols(y, pd.Series(x1, name="x1"))
    larger = regression_model.get_ols(y, pd.DataFrame({"x1": x1, "x2": x2}))
    try:
        hypothesis_testing_model.get_likelihood_ratio_test(larger, smaller)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_wald_test_single_restriction_equals_t_squared_exactly():
    # A chi-sq(1) Wald statistic must equal that coefficient's squared t exactly.
    rng = np.random.default_rng(9)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 1 + 2 * x1 + 5 * x2 + rng.standard_normal(n) * 0.5

    result = regression_model.get_ols(y, pd.DataFrame({"x1": x1, "x2": x2}))
    # Coefficients are [Intercept, x1, x2] -- pick out x2 (index 2).
    restriction_matrix = np.array([[0.0, 0.0, 1.0]])

    wald_result = hypothesis_testing_model.get_wald_test(result, restriction_matrix)

    t_statistic = result["t_statistics"][2]
    p_value = result["p_values"][2]

    assert np.isclose(
        wald_result["Wald Statistic (Chi2)"], t_statistic**2, atol=1e-10, rtol=1e-10
    )
    assert np.isclose(
        wald_result["F-Statistic"], t_statistic**2, atol=1e-10, rtol=1e-10
    )
    assert np.isclose(wald_result["F P-Value"], p_value, atol=1e-12, rtol=1e-10)


def test_get_wald_test_fails_to_reject_when_coefficients_are_truly_zero(recorder):
    rng = np.random.default_rng(4)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + rng.standard_normal(n) * 0.5

    result = regression_model.get_ols(y, pd.DataFrame({"x1": x1, "x2": x2, "x3": x3}))
    restriction_matrix = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)

    wald_result = hypothesis_testing_model.get_wald_test(result, restriction_matrix)

    assert not wald_result["Reject Restrictions (5%)"]
    recorder.capture(wald_result.round(4))


def test_get_wald_test_rejects_when_coefficients_are_truly_nonzero():
    rng = np.random.default_rng(5)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1 + 2 * x1 + 5 * x2 - 4 * x3 + rng.standard_normal(n) * 0.5

    result = regression_model.get_ols(y, pd.DataFrame({"x1": x1, "x2": x2, "x3": x3}))
    restriction_matrix = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)

    wald_result = hypothesis_testing_model.get_wald_test(result, restriction_matrix)

    assert wald_result["Reject Restrictions (5%)"]


def test_get_wald_test_custom_restriction_value():
    # H0: coefficient on x1 equals its true value (2.0) -- should not reject.
    rng = np.random.default_rng(10)
    n = 1000
    x1 = rng.standard_normal(n)
    y = 1 + 2 * x1 + rng.standard_normal(n) * 0.3

    result = regression_model.get_ols(y, pd.Series(x1, name="x1"))
    restriction_matrix = np.array([[0.0, 1.0]])

    true_value_result = hypothesis_testing_model.get_wald_test(
        result, restriction_matrix, restriction_values=np.array([2.0])
    )
    false_value_result = hypothesis_testing_model.get_wald_test(
        result, restriction_matrix, restriction_values=np.array([100.0])
    )

    assert not true_value_result["Reject Restrictions (5%)"]
    assert false_value_result["Reject Restrictions (5%)"]


def test_get_wald_test_equality_restriction_between_two_coefficients():
    # H0 holds here (both = 3), so it should not reject; a far apart pair should.
    rng = np.random.default_rng(11)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    restriction_matrix = np.array([[0, 0, 1, -1]], dtype=float)

    y_equal = 1 + 2 * x1 + 3 * x2 + 3 * x3 + rng.standard_normal(n) * 0.5
    result_equal = regression_model.get_ols(
        y_equal, pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    )
    equal_result = hypothesis_testing_model.get_wald_test(
        result_equal, restriction_matrix
    )
    assert not equal_result["Reject Restrictions (5%)"]

    y_unequal = 1 + 2 * x1 + 10 * x2 - 10 * x3 + rng.standard_normal(n) * 0.5
    result_unequal = regression_model.get_ols(
        y_unequal, pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    )
    unequal_result = hypothesis_testing_model.get_wald_test(
        result_unequal, restriction_matrix
    )
    assert unequal_result["Reject Restrictions (5%)"]


def test_get_wald_test_invalid_restriction_matrix_shape():
    rng = np.random.default_rng(12)
    result = regression_model.get_ols(
        rng.standard_normal(100), pd.Series(rng.standard_normal(100))
    )
    try:
        # Model has 2 coefficients (Intercept, X1); restriction_matrix has 3 columns.
        hypothesis_testing_model.get_wald_test(result, np.array([[1.0, 0.0, 0.0]]))
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_wald_test_invalid_restriction_values_length():
    rng = np.random.default_rng(13)
    result = regression_model.get_ols(
        rng.standard_normal(100),
        pd.DataFrame({"a": rng.standard_normal(100), "b": rng.standard_normal(100)}),
    )
    try:
        hypothesis_testing_model.get_wald_test(
            result,
            np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            restriction_values=np.array([0.0]),
        )
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def _endogenous_setup(rng, n=1000):
    # Textbook endogeneity: z drives x, an unobserved u drives both x and y's error.
    z = rng.standard_normal(n)
    u = rng.standard_normal(n)
    x = 0.8 * z + 0.6 * u + rng.standard_normal(n) * 0.3
    y = 2 + 3 * x + 2 * u + rng.standard_normal(n) * 0.5
    return y, x, z, u


def test_get_hausman_wu_test_flags_endogeneity_when_present(recorder):
    rng = np.random.default_rng(42)
    y, x, z, _ = _endogenous_setup(rng)

    result = hypothesis_testing_model.get_hausman_wu_test(
        pd.Series(y), pd.Series(x, name="X"), pd.Series(z, name="Z")
    )

    assert result["Endogenous (5%)"]
    assert result["P-Value"] < 0.05
    recorder.capture(result.round(4))


def test_get_hausman_wu_test_does_not_flag_genuinely_exogenous_x():
    rng = np.random.default_rng(43)
    n = 1000
    z = rng.standard_normal(n)
    # x depends only on z and independent noise -- no shared confounder with y.
    x = 0.8 * z + rng.standard_normal(n) * 0.3
    y = 2 + 3 * x + rng.standard_normal(n) * 0.5

    result = hypothesis_testing_model.get_hausman_wu_test(
        pd.Series(y), pd.Series(x, name="X"), pd.Series(z, name="Z")
    )

    assert not result["Endogenous (5%)"]
    assert result["P-Value"] > 0.05


def test_get_hausman_wu_test_matches_manual_two_step_ols():
    rng = np.random.default_rng(44)
    y, x, z, _ = _endogenous_setup(rng)

    result = hypothesis_testing_model.get_hausman_wu_test(
        pd.Series(y), pd.Series(x, name="X"), pd.Series(z, name="Z")
    )

    # Manual replication of the exact same two-step procedure using get_ols directly.
    stage_one = regression_model.get_ols(x, pd.Series(z, name="Z"))
    v_hat = stage_one["residuals"]
    stage_two = regression_model.get_ols(y, pd.DataFrame({"X": x, "Residual": v_hat}))
    residual_index = stage_two["feature_names"].index("Residual")

    assert np.isclose(result["t-Statistic"], stage_two["t_statistics"][residual_index])
    assert np.isclose(result["P-Value"], stage_two["p_values"][residual_index])


def test_get_hausman_wu_test_with_additional_exogenous_regressor():
    rng = np.random.default_rng(45)
    n = 1000
    z = rng.standard_normal(n)
    u = rng.standard_normal(n)
    w = rng.standard_normal(n)
    x = 0.8 * z + 0.6 * u + rng.standard_normal(n) * 0.3
    y = 2 + 3 * x + 1.5 * w + 2 * u + rng.standard_normal(n) * 0.5

    result = hypothesis_testing_model.get_hausman_wu_test(
        pd.Series(y),
        pd.Series(x, name="X"),
        pd.Series(z, name="Z"),
        x_other=pd.Series(w, name="W"),
    )

    assert result["Endogenous (5%)"]


def test_get_wald_test_reports_the_independent_restrictions():
    # The second restriction is twice the first, so the test has one degree of freedom.
    rng = np.random.default_rng(5)
    x = pd.DataFrame({"x1": rng.normal(size=80), "x2": rng.normal(size=80)})
    y = 0.5 * x["x1"] + rng.normal(size=80)
    result = regression_model.get_ols(y, x)
    outcome = hypothesis_testing_model.get_wald_test(
        result, np.array([[0, 1, 0], [0, 2, 0]])
    )
    assert outcome["Restrictions (q)"] == 1


def grs_residual_determinant(excess_returns, design):
    coefficients, *_ = np.linalg.lstsq(design, excess_returns, rcond=None)
    residuals = excess_returns - design @ coefficients
    return np.linalg.det(residuals.T @ residuals / len(design))


def test_the_grs_test_equals_its_likelihood_ratio_form():
    rng = np.random.default_rng(5)
    observations, assets = 240, 6
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, (observations, 3)), columns=["Mkt-RF", "SMB", "HML"]
    )
    excess_returns = pd.DataFrame(
        factors.to_numpy() @ rng.normal(1, 0.3, (3, assets))
        + rng.normal(0.002, 0.02, (observations, assets))
    )
    result = hypothesis_testing_model.get_grs_test(excess_returns, factors)

    # Gibbons, Ross and Shanken (1989): the statistic is also ((T - N - L) / N) times the ratio
    # of the determinants of the residual covariances without and with the intercepts, minus 1.
    with_intercept = grs_residual_determinant(
        excess_returns.to_numpy(), np.column_stack([np.ones(observations), factors])
    )
    without_intercept = grs_residual_determinant(
        excess_returns.to_numpy(), factors.to_numpy()
    )
    expected = (
        (observations - assets - 3) / assets * (without_intercept / with_intercept - 1)
    )

    assert abs(result["GRS Statistic"] - expected) < 1e-10
    assert (
        abs(result["P-Value"] - stats.f.sf(expected, assets, observations - assets - 3))
        < 1e-12
    )
    assert result["P-Value"] < 0.05
    assert (
        result["Squared Sharpe Ratio Factors and Assets"]
        > result["Squared Sharpe Ratio Factors"]
    )


def test_the_grs_test_rejects_zero_alphas_at_its_size():
    # With zero alphas and normal errors the statistic is exactly F(N, T - N - L), so the test
    # rejects about 5% of the samples at the 5% level.
    rng = np.random.default_rng(6)
    rejections = 0
    for _ in range(400):
        factors = pd.DataFrame(rng.normal(0.0005, 0.01, (120, 1)), columns=["Mkt-RF"])
        excess_returns = pd.DataFrame(
            factors.to_numpy() * np.array([0.8, 1.0, 1.2])
            + rng.normal(0, 0.005, (120, 3))
        )
        rejections += (
            hypothesis_testing_model.get_grs_test(excess_returns, factors)["P-Value"]
            < 0.05
        )

    assert 0.025 < rejections / 400 < 0.08
    assert np.isnan(
        hypothesis_testing_model.get_grs_test(excess_returns.iloc[:3], factors)[
            "GRS Statistic"
        ]
    )


def test_two_sample_nonparametric_tests_match_scipy():
    generator = np.random.default_rng(3)
    sample_a = np.round(generator.standard_t(4, 300) * 0.01, 3)
    sample_b = np.round(generator.standard_t(4, 250) * 0.012 + 0.002, 3)

    mann_whitney = hypothesis_testing_model.get_two_sample_location_test(
        sample_a, sample_b, method="mann_whitney"
    )
    reference = stats.mannwhitneyu(sample_a, sample_b, method="asymptotic")
    np.testing.assert_allclose(
        [mann_whitney["Mann-Whitney U Statistic"], mann_whitney["P-Value"]],
        [reference.statistic, reference.pvalue],
        rtol=1e-10,
    )
    kolmogorov = hypothesis_testing_model.get_two_sample_location_test(
        sample_a, sample_b, method="kolmogorov_smirnov"
    )
    reference = stats.ks_2samp(sample_a, sample_b, method="asymp")
    np.testing.assert_allclose(
        [kolmogorov["Kolmogorov-Smirnov Statistic"], kolmogorov["P-Value"]],
        [reference.statistic, reference.pvalue],
        rtol=1e-10,
    )
    wilcoxon = hypothesis_testing_model.get_two_sample_location_test(
        sample_a[:250], sample_b, method="wilcoxon_signed_rank"
    )
    reference = stats.wilcoxon(
        sample_a[:250], sample_b, method="approx", correction=False
    )
    np.testing.assert_allclose(
        [wilcoxon["Wilcoxon Signed-Rank Statistic"], wilcoxon["P-Value"]],
        [reference.statistic, reference.pvalue],
        rtol=1e-10,
    )

    for method, reference in (
        ("levene", stats.levene(sample_a, sample_b, center="mean")),
        ("brown_forsythe", stats.levene(sample_a, sample_b, center="median")),
        ("bartlett", stats.bartlett(sample_a, sample_b)),
    ):
        ours = hypothesis_testing_model.get_two_sample_dispersion_test(
            sample_a, sample_b, method=method
        )
        np.testing.assert_allclose(
            ours.iloc[:2].to_numpy(dtype=float),
            [reference.statistic, reference.pvalue],
            rtol=1e-10,
        )


def test_multiple_testing_adjustment_matches_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p_values = np.random.default_rng(0).uniform(size=30) ** 3
    for method, reference_method in (
        ("bonferroni", "bonferroni"),
        ("holm", "holm"),
        ("hochberg", "simes-hochberg"),
        ("benjamini_hochberg", "fdr_bh"),
        ("benjamini_yekutieli", "fdr_by"),
    ):
        np.testing.assert_allclose(
            hypothesis_testing_model.get_multiple_testing_adjustment(p_values, method),
            multitest.multipletests(p_values, method=reference_method)[1],
            atol=1e-14,
        )

    # NaN values stay NaN and are left out of the count; the shape is kept.
    frame = pd.DataFrame({"A": [0.01, np.nan], "B": [0.02, 0.04]})
    adjusted = hypothesis_testing_model.get_multiple_testing_adjustment(
        frame, "bonferroni"
    )
    assert np.isnan(adjusted.loc[1, "A"])
    assert adjusted.loc[0, "B"] == pytest.approx(0.06)
