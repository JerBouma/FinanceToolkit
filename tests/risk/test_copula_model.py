"""Copula (Tail Dependence) Model Tests"""

from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from financetoolkit.risk.dependence import copula_model

INDEPENDENCE_TOLERANCE = 0.02
STUDENT_T_TAIL_DEPENDENCE_MINIMUM = 0.3
STUDENT_T_GAUSSIAN_AGREEMENT_TOLERANCE = 0.1


def test_get_tail_dependence_coefficient_independent(recorder):
    rng = np.random.default_rng(3)
    n = 20000
    a = pd.Series(rng.standard_normal(n))
    b = pd.Series(rng.standard_normal(n))
    result = copula_model.get_tail_dependence_coefficient(a, b, q=0.95)
    # Under independence, P(both extreme | one extreme) should equal roughly (1 - q).
    assert abs(result["Lower Tail Dependence"] - 0.05) < INDEPENDENCE_TOLERANCE
    assert abs(result["Upper Tail Dependence"] - 0.05) < INDEPENDENCE_TOLERANCE
    recorder.capture(result.round(4))


def test_get_tail_dependence_coefficient_comonotonic(recorder):
    rng = np.random.default_rng(3)
    a = pd.Series(rng.standard_normal(5000))
    result = copula_model.get_tail_dependence_coefficient(a, a, q=0.95)
    assert result["Lower Tail Dependence"] == 1.0
    assert result["Upper Tail Dependence"] == 1.0
    recorder.capture(result.round(4))


def test_get_tail_dependence_coefficient_gaussian_method(recorder):
    rng = np.random.default_rng(3)
    n = 5000
    cov = [[1, 0.9], [0.9, 1]]
    mvn = rng.multivariate_normal([0, 0], cov, size=n)
    a, b = pd.Series(mvn[:, 0]), pd.Series(mvn[:, 1])
    result = copula_model.get_tail_dependence_coefficient(a, b, method="gaussian")
    # A gaussian copula has zero asymptotic tail dependence regardless of correlation.
    assert result["Lower Tail Dependence"] == 0.0
    assert result["Upper Tail Dependence"] == 0.0
    recorder.capture(result.round(4))


def test_get_tail_dependence_coefficient_student_t_method(recorder):
    rng = np.random.default_rng(3)
    n = 5000
    cov = [[1, 0.9], [0.9, 1]]
    mvn = rng.multivariate_normal([0, 0], cov, size=n)
    v = 4
    w = rng.chisquare(v, size=n)
    ta = pd.Series(mvn[:, 0] / np.sqrt(w / v))
    tb = pd.Series(mvn[:, 1] / np.sqrt(w / v))

    result_empirical = copula_model.get_tail_dependence_coefficient(
        ta, tb, q=0.99, method="empirical"
    )
    result_formula = copula_model.get_tail_dependence_coefficient(
        ta, tb, q=0.99, method="student-t", dof=v
    )
    # A Student-T copula has nonzero tail dependence, unlike the gaussian one.
    assert result_formula["Upper Tail Dependence"] > STUDENT_T_TAIL_DEPENDENCE_MINIMUM
    assert (
        abs(
            result_formula["Upper Tail Dependence"]
            - result_empirical["Upper Tail Dependence"]
        )
        < STUDENT_T_GAUSSIAN_AGREEMENT_TOLERANCE
    )
    recorder.capture(result_formula.round(4))


def test_get_tail_dependence_coefficient_invalid_type():
    try:
        copula_model.get_tail_dependence_coefficient(1, pd.Series([1.0, 2.0]))  # type: ignore
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_get_tail_dependence_coefficient_invalid_method():
    a = pd.Series([1.0, 2.0, 3.0])
    try:
        copula_model.get_tail_dependence_coefficient(a, a, method="bad")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_tail_dependence_coefficient_invalid_q():
    a = pd.Series([1.0, 2.0, 3.0])
    try:
        copula_model.get_tail_dependence_coefficient(a, a, q=0.4)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_tail_dependence_coefficient_too_few_observations(recorder):
    a = pd.Series([1.0, 2.0])
    b = pd.Series([1.0, 2.0])
    recorder.capture(copula_model.get_tail_dependence_coefficient(a, b))


def test_get_student_t_copula_parameters_inverts_kendalls_tau():
    simulation = copula_model.get_student_t_copula_simulation(0.5, 4, 2000)
    series_a = pd.Series(simulation["U"].to_numpy())
    series_b = pd.Series(simulation["V"].to_numpy())

    result = copula_model.get_student_t_copula_parameters(series_a, series_b)
    kendall_tau = stats.kendalltau(series_a, series_b)[0]

    assert np.isclose(result["Rho"], np.sin(np.pi * kendall_tau / 2))
    assert abs(result["Rho"] - 0.5) < 0.05


def test_get_tail_dependence_coefficient_of_a_constant_series_is_missing():
    # A money market fund at a constant price has no tail, so no tail dependence; before,
    # the gaussian method gave 1 (NaN correlation is not below 1) and the empirical method
    # a lower tail dependence of 1.
    rng = np.random.default_rng(3)
    a = pd.Series(rng.standard_normal(250))
    constant = pd.Series(np.zeros(250))

    for method in ("empirical", "gaussian", "student-t"):
        for first, second in ((a, constant), (constant, a)):
            result = copula_model.get_tail_dependence_coefficient(
                first, second, method=method
            )
            assert (
                result[
                    ["Lower Tail Dependence", "Upper Tail Dependence", "Correlation"]
                ]
                .isna()
                .all()
            )
            assert result["Observations"] == 250


def test_pseudo_observations_rank_over_the_observations_that_exist():
    # Genest and Favre (2007): rank / (n + 1), n the number of observations.
    series = pd.Series([1.0, 2.0, 2.0, np.nan, 5.0])

    result = copula_model.get_pseudo_observations(series)

    np.testing.assert_allclose(result, [0.2, 0.5, 0.5, np.nan, 0.8])


def test_copula_densities_stay_finite_for_strong_dependence():
    # Reference values evaluated in log space (Nelsen 2006, table 4.1); the Frank
    # density at u = v = 0.5 tends to theta / 4.
    frank = copula_model.get_frank_copula_density
    clayton = copula_model.get_clayton_copula_density
    gumbel = copula_model.get_gumbel_copula_density
    point = np.array([0.5])

    np.testing.assert_allclose(frank(point, point, 100), 25.0, rtol=1e-8)
    np.testing.assert_allclose(frank(point, point, 60), 15.0, rtol=1e-8)
    np.testing.assert_allclose(frank(point, 1 - point, -100), 25.0, rtol=1e-8)
    low = np.array([0.001])
    np.testing.assert_allclose(clayton(low, low, 100), 25075.585509791425, rtol=1e-8)
    high = np.array([0.99])
    np.testing.assert_allclose(gumbel(high, high, 200), 5017.522415644706, rtol=1e-8)


def test_copula_fits_of_identical_series_reach_the_search_bound():
    series = pd.Series(np.random.default_rng(3).normal(size=3000))

    clayton = copula_model.get_clayton_copula_parameters(series, series)
    gumbel = copula_model.get_gumbel_copula_parameters(series, series)

    np.testing.assert_allclose(clayton["Theta"], 100.0, rtol=1e-3)
    np.testing.assert_allclose(gumbel["Theta"], 50.0, rtol=1e-3)


def test_archimedean_and_gaussian_simulations_have_the_kendall_tau_of_their_copula():
    # Kendall's tau of Clayton theta / (theta + 2), Gumbel 1 - 1 / theta, gaussian 2 / pi * asin(rho)
    # and Frank 1 - 4 / theta * (1 - D1(theta)) with the Debye function D1 (0.456692 at theta 5, evaluated
    # numerically); the simulations are seeded, so the tolerance only covers the sampling error of 4,000 draws.
    simulations = 4000
    cases = {
        "clayton": (
            copula_model.get_clayton_copula_simulation(2.0, simulations, 0),
            0.5,
        ),
        "gumbel": (copula_model.get_gumbel_copula_simulation(2.0, simulations, 0), 0.5),
        "frank": (
            copula_model.get_frank_copula_simulation(5.0, simulations, 0),
            0.456692,
        ),
        "gaussian": (
            copula_model.get_gaussian_copula_simulation(0.6, simulations, 0),
            2 / np.pi * np.arcsin(0.6),
        ),
    }
    for name, (draws, expected) in cases.items():
        tau = stats.kendalltau(draws["U"], draws["V"])[0]
        assert abs(tau - expected) < 0.03, name


def _frank_h_high_precision(u: float, v: float, theta: float) -> float:
    # h(v | u) = dC(u, v) / du for the Frank copula (Nelsen 2006), in 80-digit decimal arithmetic.
    with localcontext() as ctx:
        ctx.prec = 80
        th, uu, vv = Decimal(theta), Decimal(u), Decimal(v)
        factor_u = (-th * uu).exp()
        factor_v = (-th * vv).exp()
        e = (-th).exp()
        return float(
            factor_u * (factor_v - 1) / ((e - 1) + (factor_u - 1) * (factor_v - 1))
        )


@pytest.mark.parametrize("theta", [-50.0, -35.0, -30.0, 30.0, 35.0, 40.0, 50.0])
def test_frank_simulation_inverts_the_conditional_distribution_at_strong_dependence(
    theta,
):
    # The draws must satisfy h(V | U) = T exactly, also where the double-precision h-function cancels.
    simulations = 2000
    draws = copula_model.get_frank_copula_simulation(theta, simulations, 0)
    rng = np.random.default_rng(0)
    u = rng.uniform(size=simulations)
    t = rng.uniform(size=simulations)

    assert np.all(np.isfinite(draws.to_numpy()))
    assert np.all((draws["V"] > 0) & (draws["V"] < 1))
    np.testing.assert_allclose(draws["U"].to_numpy(), u, rtol=0, atol=0)
    for ui, vi, ti in zip(u[:200], draws["V"].to_numpy()[:200], t[:200]):
        assert abs(_frank_h_high_precision(ui, vi, theta) - ti) < 1e-9


@pytest.mark.parametrize("theta", [0.0, 1e-12, -1e-9])
def test_frank_simulation_is_independence_near_theta_zero(theta):
    simulations = 2000
    draws = copula_model.get_frank_copula_simulation(theta, simulations, 0)
    rng = np.random.default_rng(0)
    rng.uniform(size=simulations)

    # At independence V is the second uniform draw itself; theta moves it by at most theta / 4.
    np.testing.assert_allclose(
        draws["V"].to_numpy(), rng.uniform(size=simulations), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("theta", [-35.0, 10.0, 35.0])
def test_frank_simulation_kendall_tau_matches_theory_on_large_sample(theta):
    # Frank Kendall's tau: 1 - 4 / theta * (1 - D1(theta)), D1 the first Debye function; tau flips sign with theta.
    debye, _ = integrate.quad(lambda x: x / np.expm1(x), 0, abs(theta))
    expected = np.sign(theta) * (1 - 4 / abs(theta) * (1 - debye / abs(theta)))
    draws = copula_model.get_frank_copula_simulation(theta, 100_000, 0)
    tau = stats.kendalltau(draws["U"], draws["V"])[0]
    assert abs(tau - expected) < 0.01


@pytest.mark.parametrize("family", ["gaussian", "student_t", "clayton", "frank"])
def test_a_series_that_does_not_change_has_no_copula(family):
    returns = pd.Series(np.random.default_rng(0).normal(size=50))
    fit = getattr(copula_model, f"get_{family}_copula_parameters")

    with pytest.raises(ValueError, match="does not change"):
        fit(returns, pd.Series(0.0, index=returns.index))
