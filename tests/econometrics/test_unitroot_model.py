"""Unit Root Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics import helpers
from financetoolkit.econometrics.stationarity import unitroot_model

# The simulated break sits at index 150, so the last pre-break index is expected.
EXPECTED_BREAK_INDEX = 149


def test_get_augmented_dickey_fuller_random_walk(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(unitroot_model.get_augmented_dickey_fuller(random_walk).round(4))


def test_get_augmented_dickey_fuller_stationary(recorder):
    rng = np.random.default_rng(1)
    n = 500
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)
    recorder.capture(unitroot_model.get_augmented_dickey_fuller(stationary).round(4))


def test_get_augmented_dickey_fuller_regression_types(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(
        unitroot_model.get_augmented_dickey_fuller(random_walk, regression="n").round(4)
    )
    recorder.capture(
        unitroot_model.get_augmented_dickey_fuller(random_walk, regression="ct").round(
            4
        )
    )


def test_get_augmented_dickey_fuller_too_few_observations(recorder):
    series = pd.Series([1.0, 2.0, 3.0])
    recorder.capture(unitroot_model.get_augmented_dickey_fuller(series))


def test_get_augmented_dickey_fuller_invalid_regression():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    try:
        unitroot_model.get_augmented_dickey_fuller(series, regression="invalid")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_kpss_test_random_walk(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(unitroot_model.get_kpss_test(random_walk).round(4))


def test_get_kpss_test_stationary(recorder):
    rng = np.random.default_rng(1)
    n = 500
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)
    recorder.capture(unitroot_model.get_kpss_test(stationary).round(4))


def test_get_kpss_test_agrees_with_adf(recorder):
    # seed=2 rather than 1: at n=500 the Schwert lag makes KPSS oversized on that draw.
    rng = np.random.default_rng(2)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))

    rng = np.random.default_rng(2)
    n = 500
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)

    adf_random_walk = unitroot_model.get_augmented_dickey_fuller(random_walk)
    adf_stationary = unitroot_model.get_augmented_dickey_fuller(stationary)
    kpss_random_walk = unitroot_model.get_kpss_test(random_walk)
    kpss_stationary = unitroot_model.get_kpss_test(stationary)

    assert not adf_random_walk["Reject Unit Root (5%)"]
    assert kpss_random_walk["Reject Stationarity (5%)"]

    assert adf_stationary["Reject Unit Root (5%)"]
    assert not kpss_stationary["Reject Stationarity (5%)"]

    recorder.capture(
        pd.DataFrame(
            {
                "ADF Random Walk": adf_random_walk,
                "KPSS Random Walk": kpss_random_walk,
                "ADF Stationary": adf_stationary,
                "KPSS Stationary": kpss_stationary,
            }
        ).round(4),
        strip=True,
    )


def test_get_kpss_test_regression_types(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(
        unitroot_model.get_kpss_test(random_walk, regression="ct").round(4)
    )


def test_get_kpss_test_too_few_observations(recorder):
    series = pd.Series([1.0, 2.0, 3.0])
    recorder.capture(unitroot_model.get_kpss_test(series))


def test_get_kpss_test_invalid_regression():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    try:
        unitroot_model.get_kpss_test(series, regression="n")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_phillips_perron_test_random_walk(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(unitroot_model.get_phillips_perron_test(random_walk).round(4))


def test_get_phillips_perron_test_stationary(recorder):
    rng = np.random.default_rng(1)
    n = 500
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)
    recorder.capture(unitroot_model.get_phillips_perron_test(stationary).round(4))


def test_get_phillips_perron_test_agrees_with_adf(recorder):
    # PP and ADF test the same null differently, so they should broadly agree.
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))

    rng = np.random.default_rng(1)
    n = 500
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)

    adf_random_walk = unitroot_model.get_augmented_dickey_fuller(random_walk)
    adf_stationary = unitroot_model.get_augmented_dickey_fuller(stationary)
    pp_random_walk = unitroot_model.get_phillips_perron_test(random_walk)
    pp_stationary = unitroot_model.get_phillips_perron_test(stationary)

    assert (
        adf_random_walk["Reject Unit Root (5%)"]
        == pp_random_walk["Reject Unit Root (5%)"]
    )
    assert (
        adf_stationary["Reject Unit Root (5%)"]
        == pp_stationary["Reject Unit Root (5%)"]
    )
    assert not pp_random_walk["Reject Unit Root (5%)"]
    assert pp_stationary["Reject Unit Root (5%)"]

    recorder.capture(
        pd.DataFrame(
            {
                "ADF Random Walk": adf_random_walk,
                "PP Random Walk": pp_random_walk,
                "ADF Stationary": adf_stationary,
                "PP Stationary": pp_stationary,
            }
        ).round(4),
        strip=True,
    )


def test_get_phillips_perron_test_regression_types(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    recorder.capture(
        unitroot_model.get_phillips_perron_test(random_walk, regression="ct").round(4)
    )


def test_get_phillips_perron_test_too_few_observations(recorder):
    series = pd.Series([1.0, 2.0, 3.0])
    recorder.capture(unitroot_model.get_phillips_perron_test(series))


def test_get_phillips_perron_test_invalid_regression():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    try:
        unitroot_model.get_phillips_perron_test(series, regression="n")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_zivot_andrews_test_stationary_with_break(recorder):
    rng = np.random.default_rng(5)
    n = 300
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.6 * values[i - 1] + rng.standard_normal() * 0.5
    values[150:] += 8.0
    series = pd.Series(values)
    result = unitroot_model.get_zivot_andrews_test(series, regression="c")
    assert result["Reject Unit Root (5%)"]
    assert result["Break Index"] == EXPECTED_BREAK_INDEX
    recorder.capture(result.round(4))


def test_get_zivot_andrews_test_random_walk(recorder):
    rng = np.random.default_rng(5)
    n = 300
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.6 * values[i - 1] + rng.standard_normal() * 0.5
    values[150:] += 8.0
    rng = np.random.default_rng(5)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(n)))
    result = unitroot_model.get_zivot_andrews_test(random_walk, regression="c")
    assert not result["Reject Unit Root (5%)"]
    recorder.capture(result.round(4))


def test_get_zivot_andrews_test_regression_types(recorder):
    rng = np.random.default_rng(11)
    n = 300
    values = np.cumsum(rng.standard_normal(n) * 0.3) + np.arange(n) * 0.05
    values[150:] += np.arange(n - 150) * 0.15
    series = pd.Series(values)
    recorder.capture(
        unitroot_model.get_zivot_andrews_test(series, regression="t").round(4)
    )
    recorder.capture(
        unitroot_model.get_zivot_andrews_test(series, regression="ct").round(4)
    )


def test_get_zivot_andrews_test_too_few_observations(recorder):
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    recorder.capture(unitroot_model.get_zivot_andrews_test(series))


def test_get_zivot_andrews_test_invalid_regression():
    rng = np.random.default_rng(1)
    series = pd.Series(np.cumsum(rng.standard_normal(300)))
    try:
        unitroot_model.get_zivot_andrews_test(series, regression="n")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_zivot_andrews_test_invalid_trim():
    rng = np.random.default_rng(1)
    series = pd.Series(np.cumsum(rng.standard_normal(300)))
    try:
        unitroot_model.get_zivot_andrews_test(series, trim=0.4)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_get_zivot_andrews_test_invalid_type():
    try:
        unitroot_model.get_zivot_andrews_test([1.0, 2.0, 3.0])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass


def test_default_max_lag():
    # Short samples are capped, long samples keep the Schwert (1989) rule of thumb.
    assert unitroot_model.default_max_lag(16) == 3  # noqa: PLR2004
    assert unitroot_model.default_max_lag(100) == 12  # noqa: PLR2004
    assert unitroot_model.default_max_lag(1000) == 22  # noqa: PLR2004
    assert unitroot_model.default_max_lag(4) == 0


def test_get_augmented_dickey_fuller_short_sample():
    rng = np.random.default_rng(0)
    series = pd.Series(rng.standard_normal(16))

    result = unitroot_model.get_augmented_dickey_fuller(series)

    assert result["Lags Used"] <= 3  # noqa: PLR2004


def test_unit_root_tests_need_enough_observations():
    series = pd.Series([1.0, 1.2, 0.9, 1.4, 1.1])

    assert np.isnan(unitroot_model.get_augmented_dickey_fuller(series)["P-Value"])
    assert np.isnan(unitroot_model.get_kpss_test(series)["P-Value"])


def test_get_phillips_perron_test_rejects_from_the_p_value():
    # A short AR(1) whose statistic lies between the asymptotic and the finite-sample
    # 5% critical value: the p-value is below 0.05, the critical value for 29
    # observations is not reached, and the flag follows the p-value as in the ADF test.
    rng = np.random.default_rng(17)
    shocks = rng.normal(size=30)
    values = np.zeros(30)
    for position in range(1, 30):
        values[position] = 0.6 * values[position - 1] + shocks[position]

    result = unitroot_model.get_phillips_perron_test(pd.Series(values))

    assert result["P-Value"] < 0.05  # noqa: PLR2004
    assert result["Phillips-Perron Statistic"] > result["Critical Value 5%"]
    assert result["Reject Unit Root (5%)"]


def test_get_adf_regression_matches_statsmodels_adfuller():
    # The lag search from one QR decomposition picks the lag of statsmodels' search over a regression per lag, with the same statistic, observations and AIC.  # noqa: E501
    stattools = pytest.importorskip("statsmodels.tsa.stattools")
    rng = np.random.default_rng(7)

    for observations in [15, 40, 120, 500, 1500]:
        shocks = rng.standard_t(5, observations)
        stationary = np.zeros(observations)
        for i in range(1, observations):
            stationary[i] = 0.6 * stationary[i - 1] + shocks[i]

        for values in [np.cumsum(shocks), stationary, np.round(np.cumsum(shocks))]:
            for regression in ["n", "c", "ct"]:
                max_lag = unitroot_model.default_max_lag(observations)
                fast = unitroot_model.get_adf_regression(values, max_lag, regression)
                statistic, _, lag, used, _, criterion = stattools.adfuller(
                    values, maxlag=max_lag, regression=regression, autolag="AIC"
                )

                assert fast is not None
                assert fast[1:3] == (lag, used)
                np.testing.assert_allclose(fast[0], statistic, rtol=0, atol=1e-10)
                np.testing.assert_allclose(fast[3], criterion, rtol=1e-12)


def test_get_adf_regression_leaves_singular_designs_to_statsmodels():
    # A constant series has a design with a column of zeros, and a lag range statsmodels refuses stays refused.  # noqa: E501
    assert unitroot_model.get_adf_regression(np.ones(50), 3) is None
    assert unitroot_model.get_adf_regression(np.arange(30.0), 20) is None


def test_get_dfgls_test_matches_arch():
    # With the same lag the DF-GLS statistic equals arch's DFGLS, with a constant and with a trend.
    arch_unitroot = pytest.importorskip("arch.unitroot")
    rng = np.random.default_rng(3)
    series = pd.Series(np.cumsum(rng.standard_normal(300)) + 0.02 * np.arange(300))
    for regression in ["c", "ct"]:
        for lags in [0, 2, 4]:
            result = unitroot_model.get_dfgls_test(series, regression, lags=lags)
            reference = arch_unitroot.DFGLS(
                series.to_numpy(), trend=regression, lags=lags
            )
            assert result["DF-GLS Statistic"] == pytest.approx(
                reference.stat, rel=1e-10
            )
            assert result["Observations"] == reference.nobs


def test_get_dfgls_test_critical_values():
    rng = np.random.default_rng(3)
    series = pd.Series(np.cumsum(rng.standard_normal(200)))
    constant = unitroot_model.get_dfgls_test(series, "c", lags=0)
    # With a constant the simulated DF-GLS distribution applies (about -2.04 at 5% for 199 observations).
    assert constant["Critical Value 5%"] == pytest.approx(-2.04, abs=0.02)
    assert 0 < constant["P-Value"] < 1
    trend = unitroot_model.get_dfgls_test(series, "ct", lags=0)
    # 199 observations, between the 200 (-2.93) and 100 (-3.03) rows of Elliott, Rothenberg and Stock.
    assert -3.03 < trend["Critical Value 5%"] < -2.93
    assert np.isnan(trend["P-Value"])


def test_get_dfgls_test_constant_critical_values_match_arch():
    # arch 8.0.0, arch.unitroot.DFGLS(series, trend="c", lags=0).critical_values for series of 200 and
    # 1000 observations. The critical values of a constant-only DF-GLS test are not the Dickey-Fuller
    # values without deterministic terms (about -2.05 at 5% for 200 observations, not -1.94).
    rng = np.random.default_rng(3)
    series = pd.Series(np.cumsum(rng.standard_normal(200)))
    result = unitroot_model.get_dfgls_test(series, "c", lags=0)
    np.testing.assert_allclose(
        [
            result["Critical Value 1%"],
            result["Critical Value 5%"],
            result["Critical Value 10%"],
        ],
        [-2.6667, -2.0465, -1.7295],
        atol=0.02,
    )
    long_series = pd.Series(np.cumsum(np.random.default_rng(4).standard_normal(1000)))
    long_result = unitroot_model.get_dfgls_test(long_series, "c", lags=0)
    np.testing.assert_allclose(
        [
            long_result["Critical Value 1%"],
            long_result["Critical Value 5%"],
            long_result["Critical Value 10%"],
        ],
        [-2.5882, -1.9651, -1.6430],
        atol=0.02,
    )


def test_get_dfgls_constant_p_value_matches_its_critical_values():
    # The p-value is the probability of the statistic in the simulated distribution used for the
    # critical values, so it equals the level at each critical value.
    critical = unitroot_model._get_dfgls_constant_critical_values(199)
    for value, level in zip(critical, [0.01, 0.05, 0.10]):
        assert unitroot_model._get_dfgls_constant_p_value(value, 199) == pytest.approx(
            level, abs=1e-3
        )


def test_get_ers_critical_values_interpolate_in_the_inverse_sample_size():
    np.testing.assert_allclose(
        unitroot_model.get_ers_critical_values(100, "c", "point_optimal"),
        [1.95, 3.11, 4.17],
    )
    np.testing.assert_allclose(
        unitroot_model.get_ers_critical_values(10**9, "ct", "point_optimal"),
        [3.96, 5.62, 6.89],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        unitroot_model.get_ers_critical_values(20, "ct", "dfgls"), [-3.77, -3.19, -2.89]
    )
    # Halfway between 1 / 100 and 1 / 200 lies T = 133.3.
    middle = unitroot_model.get_ers_critical_values(400 / 3, "c", "point_optimal")
    np.testing.assert_allclose(middle, [1.93, 3.14, 4.25], atol=1e-10)


def test_get_gls_detrended_removes_a_known_constant():
    # Elliott, Rothenberg and Stock's estimate of the constant is the first observation plus the quasi-differenced rest; on a flat series it is exact.  # noqa: E501
    values = np.full(50, 4.0)
    detrended, residual_alpha, residual_one, alpha = unitroot_model.get_gls_detrended(
        values, "c"
    )
    np.testing.assert_allclose(detrended, 0, atol=1e-12)
    assert alpha == pytest.approx(1 - 7 / 50)
    assert residual_alpha == pytest.approx(0, abs=1e-20)
    assert residual_one == pytest.approx(0, abs=1e-20)


def test_gls_unit_root_tests_reproduce_the_published_null_quantiles():
    # Simulated random walks give the 5% quantiles of Table 1 of Ng and Perron (2001) and Table I of
    # Elliott, Rothenberg and Stock (1996) within the simulation error (400 draws of 300 steps).
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(400):
        walk = pd.Series(np.cumsum(rng.standard_normal(300)))
        ng_perron = unitroot_model.get_ng_perron_test(walk, "c", max_lag=0)
        draws.append(
            [
                ng_perron["MZa Statistic"],
                ng_perron["MZt Statistic"],
                ng_perron["MSB Statistic"],
                ng_perron["MPT Statistic"],
                unitroot_model.get_ers_point_optimal_test(walk, "c", lags=0)[
                    "Point-Optimal Statistic"
                ],
                unitroot_model.get_dfgls_test(walk, "c", lags=0)["DF-GLS Statistic"],
            ]
        )
    quantiles = np.quantile(np.array(draws), 0.05, axis=0)
    np.testing.assert_allclose(
        quantiles, [-8.1, -1.98, 0.233, 3.17, 3.2, -1.95], rtol=0.12
    )


def test_get_ng_perron_test(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    values = np.zeros(500)
    for i in range(1, 500):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)
    for series in [random_walk, stationary]:
        for regression in ["c", "ct"]:
            recorder.capture(
                unitroot_model.get_ng_perron_test(series, regression).round(4)
            )
    assert not unitroot_model.get_ng_perron_test(random_walk)["Reject Unit Root (5%)"]
    assert unitroot_model.get_ng_perron_test(stationary)["Reject Unit Root (5%)"]


def test_get_ers_point_optimal_test(recorder):
    rng = np.random.default_rng(1)
    random_walk = pd.Series(np.cumsum(rng.standard_normal(500)))
    values = np.zeros(500)
    for i in range(1, 500):
        values[i] = 0.5 * values[i - 1] + rng.standard_normal()
    stationary = pd.Series(values)
    for series in [random_walk, stationary]:
        for regression in ["c", "ct"]:
            recorder.capture(
                unitroot_model.get_ers_point_optimal_test(series, regression).round(4)
            )
            recorder.capture(unitroot_model.get_dfgls_test(series, regression).round(4))
    assert unitroot_model.get_ers_point_optimal_test(stationary)[
        "Reject Unit Root (5%)"
    ]
    assert not unitroot_model.get_ers_point_optimal_test(random_walk)[
        "Reject Unit Root (5%)"
    ]


def test_gls_unit_root_tests_short_and_invalid():
    short = pd.Series([1.0, 2.0, 3.0])
    assert np.isnan(unitroot_model.get_dfgls_test(short)["DF-GLS Statistic"])
    assert np.isnan(
        unitroot_model.get_ers_point_optimal_test(short)["Point-Optimal Statistic"]
    )
    assert np.isnan(unitroot_model.get_ng_perron_test(short)["MZt Statistic"])
    for function in [
        unitroot_model.get_dfgls_test,
        unitroot_model.get_ers_point_optimal_test,
        unitroot_model.get_ng_perron_test,
    ]:
        with pytest.raises(ValueError, match="regression"):
            function(pd.Series(np.arange(20.0)), regression="n")


def test_get_dickey_fuller_statistic_matches_adfuller_with_a_fixed_lag():
    stattools = pytest.importorskip("statsmodels.tsa.stattools")
    rng = np.random.default_rng(2)
    values = np.cumsum(rng.standard_normal(250))
    for lags in [0, 3]:
        expected = stattools.adfuller(
            values, maxlag=lags, regression="n", autolag=None
        )[0]
        assert unitroot_model.get_dickey_fuller_statistic(
            values, lags
        ) == pytest.approx(expected, rel=1e-10)


UNIT_ROOT_TESTS = [
    (unitroot_model.get_augmented_dickey_fuller, "ADF Statistic"),
    (unitroot_model.get_kpss_test, "KPSS Statistic"),
    (unitroot_model.get_phillips_perron_test, "Phillips-Perron Statistic"),
    (unitroot_model.get_zivot_andrews_test, "Zivot-Andrews Statistic"),
    (unitroot_model.get_dfgls_test, "DF-GLS Statistic"),
    (unitroot_model.get_ers_point_optimal_test, "Point-Optimal Statistic"),
    (unitroot_model.get_ng_perron_test, "MZt Statistic"),
]


@pytest.mark.parametrize("test, statistic", UNIT_ROOT_TESTS)
def test_unit_root_tests_return_nan_for_a_constant_series(test, statistic):
    # A constant series has no unit root to test: Phillips-Perron gave -2.35e15 with p = 0 and
    # Ng-Perron raised a ZeroDivisionError.
    result = test(pd.Series(np.ones(50)))
    assert np.isnan(result[statistic])
    assert not result.iloc[-1]


@pytest.mark.parametrize("test, statistic", UNIT_ROOT_TESTS)
def test_unit_root_tests_return_nan_below_the_minimum_observations(test, statistic):
    # Nine points of a random walk: Zivot-Andrews and Phillips-Perron gave a statistic where the
    # other tests return NaN below MINIMUM_TEST_OBSERVATIONS.
    rng = np.random.default_rng(10)
    series = pd.Series(np.cumsum(rng.standard_normal(9)))
    assert np.isnan(test(series)[statistic])


@pytest.mark.parametrize("regression", ["c", "ct"])
@pytest.mark.parametrize(
    "values",
    [np.r_[np.ones(59), 2.0], np.arange(60.0)],
    ids=["constant lagged level", "straight line"],
)
def test_get_phillips_perron_test_returns_nan_for_a_degenerate_regression(
    values, regression
):
    # A lagged level that is constant duplicates the constant, a straight line duplicates the
    # trend or fits exactly with a constant: rho is unidentified or the residuals are rounding
    # errors.
    result = unitroot_model.get_phillips_perron_test(
        pd.Series(values), regression=regression
    )
    assert np.isnan(result["Phillips-Perron Statistic"])
    assert np.isnan(result["P-Value"])
    assert not result["Reject Unit Root (5%)"]


def test_is_singular_design():
    rng = np.random.default_rng(0)
    independent = np.column_stack([np.ones(30), rng.standard_normal(30)])
    dependent = np.column_stack([np.ones(30), np.full(30, 2.0)])
    assert not helpers.is_singular_design(np.linalg.qr(independent, mode="r"))
    assert helpers.is_singular_design(np.linalg.qr(dependent, mode="r"))
