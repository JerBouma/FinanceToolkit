"""Dispersion Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.risk import risk_model
from financetoolkit.risk.distribution import dispersion_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# Twenty returns; the reference values below come from riskfolio-lib 7.4.1, skfolio and the
# formulas of PerformanceAnalytics (R) on these returns.
RETURNS = pd.Series(
    [0.012, -0.023, 0.004, 0.031, -0.008, -0.041, 0.017, 0.009, -0.002, 0.026]
    + [-0.015, 0.006, -0.033, 0.021, 0.001, -0.012, 0.038, -0.005, 0.014, -0.019]
)
# 250 returns, enough for the L-moment risk measure's constraints to be met.
LONG_RETURNS = pd.Series(np.random.default_rng(42).normal(0.0005, 0.01, 250))


def test_gini_mean_difference_matches_references():
    # riskfolio-lib GMD and skfolio gini_mean_difference.
    assert dispersion_model.get_gini_mean_difference(RETURNS) == pytest.approx(
        0.024563157894736846, rel=1e-12
    )
    pairwise = np.abs(RETURNS.to_numpy()[:, None] - RETURNS.to_numpy()[None, :])
    assert dispersion_model.get_gini_mean_difference(RETURNS) == pytest.approx(
        pairwise.sum() / (20 * 19), rel=1e-12
    )


def test_tail_gini_matches_riskfolio():
    # riskfolio-lib TG reports the loss as a positive number.
    assert dispersion_model.get_tail_gini(RETURNS) == pytest.approx(-0.041, rel=1e-12)
    assert dispersion_model.get_tail_gini(RETURNS, alpha=0.2) == pytest.approx(
        -0.03374950503264968, rel=1e-12
    )


def test_risk_range_matches_riskfolio_and_the_toolkit_var():
    assert dispersion_model.get_risk_range(RETURNS) == pytest.approx(0.079, rel=1e-12)
    # riskfolio-lib TGRG(alpha=0.1).
    assert dispersion_model.get_risk_range(
        RETURNS, "tail_gini", alpha=0.1
    ) == pytest.approx(0.0752496219008265, rel=1e-12)
    # The VaR range is the distance between the interpolated quantiles (the historic VaR).
    assert dispersion_model.get_risk_range(RETURNS, "var", alpha=0.25) == pytest.approx(
        RETURNS.quantile(0.75) - RETURNS.quantile(0.25), rel=1e-12
    )
    returns = RETURNS.copy()
    lower, upper = returns.quantile(0.1), returns.quantile(0.8)
    assert dispersion_model.get_risk_range(
        returns, "cvar", alpha=0.1, beta=0.2
    ) == pytest.approx(
        returns[returns >= upper].mean() - returns[returns <= lower].mean(), rel=1e-12
    )


def test_l_moments_match_riskfolio_and_scipy():
    expected = [
        0.0010500000000000004,
        0.012281578947368421,
        -0.0005921052631578945,
        0.0014270897832817336,
    ]
    for order, value in enumerate(expected, start=1):
        assert dispersion_model.get_l_moment(RETURNS, order) == pytest.approx(
            value, rel=1e-10
        )
    # scipy stats.lmoment with standardize=True.
    assert dispersion_model.get_l_moment(RETURNS, 3, ratio=True) == pytest.approx(
        -0.04821084208270773, rel=1e-10
    )
    assert dispersion_model.get_l_moment(RETURNS, 4, ratio=True) == pytest.approx(
        0.1161975825256171, rel=1e-10
    )
    assert dispersion_model.get_l_moment(RETURNS, 2, ratio=True) == pytest.approx(
        11.69674185463659, rel=1e-10
    )
    assert np.isnan(dispersion_model.get_l_moment(RETURNS.iloc[:3], 4))


def test_l_moment_risk_measure():
    # riskfolio-lib L_Moment_CRM(method="CRRA").
    assert dispersion_model.get_l_moment_risk_measure(
        RETURNS, method="crra"
    ) == pytest.approx(0.007185432902743674, rel=1e-10)
    assert dispersion_model.get_l_moment_risk_measure(
        LONG_RETURNS, method="crra"
    ) == pytest.approx(0.0029473880475344868, rel=1e-10)
    # The convex programs solved by cvxpy with tight tolerances (riskfolio-lib's default
    # Clarabel tolerances give 0.00262039 and 0.00253052).
    assert dispersion_model.get_l_moment_risk_measure(LONG_RETURNS) == pytest.approx(
        0.0026205686892689147, rel=1e-7
    )
    assert dispersion_model.get_l_moment_risk_measure(
        LONG_RETURNS, method="mss"
    ) == pytest.approx(0.002563777887288079, rel=1e-6)
    # Twenty returns leave no weights that meet the constraints.
    with pytest.raises(ValueError, match="constraints"):
        dispersion_model.get_l_moment_risk_measure(RETURNS)
    with pytest.raises(ValueError, match="'msd', 'mss' or 'crra'"):
        dispersion_model.get_l_moment_risk_measure(RETURNS, method="me")


def test_crra_l_moment_risk_beyond_int64_factorials():
    # 21! is the first factorial that overflows int64. The reference uses exact
    # rational CRRA factors and integer binomial coefficients for the L-moments.
    returns = pd.Series(np.arange(-125, 125) / 10_000)
    result = dispersion_model.get_l_moment_risk_measure(
        returns, order=21, method="crra"
    )
    assert result == pytest.approx(0.0013850991369316423, rel=1e-10, abs=1e-14)


def test_central_moments_and_worst_realization():
    # skfolio third_central_moment and fourth_central_moment, riskfolio-lib Kurtosis.
    assert dispersion_model.get_central_moment(RETURNS, 3) == pytest.approx(
        -1.7086372500000022e-06, rel=1e-10
    )
    assert dispersion_model.get_central_moment(RETURNS, 4) == pytest.approx(
        4.1984388873125006e-07, rel=1e-10
    )
    assert np.sqrt(dispersion_model.get_central_moment(RETURNS, 4)) == pytest.approx(
        0.0006479536161881111, rel=1e-10
    )
    # riskfolio-lib WR and skfolio worst_realization report the loss as positive.
    assert dispersion_model.get_worst_realization(RETURNS) == -0.041


def test_skewness_kurtosis_ratio():
    assert dispersion_model.get_skewness_kurtosis_ratio(RETURNS) == pytest.approx(
        RETURNS.skew() / (RETURNS.kurt() + 3), rel=1e-12
    )


def test_partial_moments_match_references():
    # skfolio first_lower_partial_moment and fourth_lower_partial_moment (around the mean).
    assert risk_model.get_partial_moment(RETURNS, 1, "mean") == pytest.approx(
        0.008374999999999999, rel=1e-12
    )
    assert risk_model.get_partial_moment(RETURNS, 4, "mean") == pytest.approx(
        2.535202994281251e-07, rel=1e-12
    )
    # riskfolio-lib LPM(MAR=0, p=1) and SemiKurtosis.
    assert risk_model.get_partial_moment(RETURNS) == pytest.approx(0.0079, rel=1e-12)
    assert risk_model.get_partial_moment(
        RETURNS, 4, "mean", root=True
    ) ** 2 == pytest.approx(0.000503507993410358, rel=1e-10)
    # PerformanceAnalytics DownsideFrequency, UpsideFrequency and UpsideRisk at MAR = 0.002.
    assert risk_model.get_partial_moment(RETURNS, 0, 0.002) == 0.5
    assert risk_model.get_partial_moment(RETURNS, 0, 0.002, "upper") == 0.5
    assert risk_model.get_partial_moment(
        RETURNS, 2, 0.002, "upper", root=True
    ) == pytest.approx(0.013438749941865873, rel=1e-12)
    assert risk_model.get_partial_moment(RETURNS, 2, 0.002, "upper") == pytest.approx(
        0.0001806, rel=1e-12
    )
    assert risk_model.get_partial_moment(RETURNS, 1, 0.002, "upper") == pytest.approx(
        0.0079, rel=1e-12
    )
    with pytest.raises(ValueError):
        risk_model.get_partial_moment(RETURNS, 0, root=True)


def test_volatility_skewness_and_semi_deviation_match_references():
    # PerformanceAnalytics VolatilitySkewness at MAR = 0.002.
    assert risk_model.get_volatility_skewness(RETURNS, 0.002) == pytest.approx(
        0.7539135879774574, rel=1e-12
    )
    assert risk_model.get_volatility_skewness(
        RETURNS, 0.002, "variability"
    ) == pytest.approx(0.8682819749237327, rel=1e-12)
    assert np.isnan(risk_model.get_volatility_skewness(RETURNS.abs()))
    # riskfolio-lib SemiDeviation and skfolio semi_deviation.
    assert risk_model.get_downside_deviation(RETURNS, "mean") == pytest.approx(
        0.015327520828132712, rel=1e-12
    )


def test_measures_per_period_and_rolling():
    index = pd.MultiIndex.from_product(
        [pd.period_range("2020", periods=2, freq="Y"), range(10)]
    )
    frame = pd.DataFrame(
        {"A": RETURNS.to_numpy(), "B": RETURNS.to_numpy()[::-1]}, index=index
    )
    frame.iloc[0, 1] = np.nan

    per_period = dispersion_model.get_gini_mean_difference(frame)
    assert list(per_period.index) == list(index.levels[0])
    assert per_period.loc[index.levels[0][0], "B"] == pytest.approx(
        dispersion_model.get_gini_mean_difference(frame["B"].iloc[1:10])
    )

    rolling = dispersion_model.get_gini_mean_difference(RETURNS, window_size=5)
    assert rolling.iloc[:4].isna().all()
    assert rolling.iloc[10] == pytest.approx(
        dispersion_model.get_gini_mean_difference(RETURNS.iloc[6:11])
    )
    semi = risk_model.get_downside_deviation(RETURNS, "mean", window=8)
    assert semi.iloc[12] == pytest.approx(
        risk_model.get_downside_deviation(RETURNS.iloc[5:13], "mean")
    )


def test_get_risk_range_evar():
    # riskfolio-lib's EVRG(RETURNS, 0.05, 0.1), solved with its exponential cone; with beta = alpha
    # the worst loss and the best gain are each one twentieth of the returns, so both EVaRs are those
    # returns and the range is max - min.
    assert np.isclose(
        dispersion_model.get_risk_range(RETURNS, "evar", 0.05, 0.1),
        0.07711499516277938,
        atol=1e-9,
    )
    assert np.isclose(
        dispersion_model.get_risk_range(RETURNS, "evar", 0.05),
        RETURNS.max() - RETURNS.min(),
    )
    assert dispersion_model.get_risk_range(
        RETURNS, "evar", 0.05, 0.1
    ) > dispersion_model.get_risk_range(RETURNS, "cvar", 0.05, 0.1)


def test_return_histogram_counts_returns_in_bins_centred_on_the_width():
    returns = pd.DataFrame(
        {"A": [-0.031, -0.01, 0.0, 0.009, 0.0099, 0.03], "B": [0.0] * 5 + [np.nan]}
    )

    counts = dispersion_model.get_return_histogram(returns, 0.02)

    assert counts.index.tolist() == [-0.04, -0.02, 0.0, 0.02, 0.04]
    # -0.01 lies on the lower edge of the zero bin, 0.03 on the lower edge of 0.04's.
    assert counts["A"].tolist() == [1, 0, 4, 0, 1]
    assert counts["B"].tolist() == [0, 0, 5, 0, 0]

    shares = dispersion_model.get_return_histogram(returns, 0.02, relative=True)
    assert shares.sum().round(10).tolist() == [1.0, 1.0]


def test_return_histogram_needs_a_positive_width():
    with pytest.raises(ValueError, match="bin_width must be a positive"):
        dispersion_model.get_return_histogram(pd.DataFrame({"A": [0.01]}), 0)


def test_return_histogram_puts_a_return_on_a_bin_edge_in_the_upper_bin():
    # 0.15 / 0.1 is 1.4999999999999998 in floating point, but 0.15 is exactly the lower edge of
    # the 0.2 bin under the half-open rule [(k - 0.5) * width, (k + 0.5) * width).
    counts = dispersion_model.get_return_histogram(pd.DataFrame({"A": [0.15]}), 0.1)

    assert counts.index.tolist() == [0.2]
    assert counts.loc[0.2, "A"] == 1


def test_mean_absolute_deviation_matches_riskfolio():
    # riskfolio-lib 7.4.1 RiskFunctions.MAD on RETURNS.
    result = risk_model.get_mean_absolute_deviation(
        RETURNS, period="yearly", groups=np.zeros(len(RETURNS))
    )

    assert result.iloc[0] == pytest.approx(0.01675, rel=1e-12)


def test_coefficient_of_variation_matches_scipy():
    # scipy 1.16.3 stats.variation(RETURNS, ddof=1).
    result = risk_model.get_coefficient_of_variation(
        RETURNS, period="yearly", groups=np.zeros(len(RETURNS))
    )

    assert result.iloc[0] == pytest.approx(20.007099825860273, rel=1e-12)


def test_return_histogram_matches_scipy_binned_statistic():
    # scipy 1.16.3 stats.binned_statistic(RETURNS, RETURNS, statistic="count") with edges
    # half a width either side of the multiples of 0.01, from -0.045 to 0.045.
    result = dispersion_model.get_return_histogram(RETURNS.to_frame("A"), 0.01)

    assert result.index.tolist() == pytest.approx(
        [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04]
    )
    assert result["A"].tolist() == [1, 1, 2, 3, 4, 4, 2, 2, 1]


def test_owa_weights_match_riskfolio():
    # riskfolio-lib 7.4.1 OwaWeights.owa_cvar(10, alpha=0.25), with the sign reversed (its losses
    # are positive); the tail holds 2.5 observations, so the third one counts with half its weight.
    assert dispersion_model.get_owa_cvar_weights(10, 0.25) == pytest.approx(
        [0.4, 0.4, 0.2] + [0.0] * 7, abs=1e-12
    )
    # riskfolio-lib 7.4.1 OwaWeights.owa_l_moment_crm(10, k=3, method="CRRA", g=0.2, max_phi=0.5).
    assert dispersion_model.get_owa_l_moment_crm_weights(
        10, 3, "crra", 0.2, 0.5
    ) == pytest.approx(
        [
            -0.1,
            -0.065079365079,
            -0.034920634921,
            -0.009523809524,
            0.011111111111,
            0.026984126984,
            0.038095238095,
            0.044444444444,
            0.046031746032,
            0.046031746032,
        ],
        abs=1e-11,
    )


def test_the_l_moment_risk_of_too_few_returns_is_empty_for_that_ticker_only(caplog):
    returns = pd.DataFrame(
        {"LONG": np.random.default_rng(1).normal(0, 0.01, 250), "SHORT": np.nan}
    )
    returns.loc[246:, "SHORT"] = [0.01, -0.02, 0.03, 0.01]

    result = dispersion_model.get_l_moment_risk_measure(returns)

    assert result["LONG"] == pytest.approx(
        dispersion_model.get_l_moment_risk_measure(returns["LONG"])
    )
    assert np.isnan(result["SHORT"])
    assert "empty where there are 4 returns" in caplog.text
    with pytest.raises(InvalidArgumentError, match="No L-moment weights"):
        dispersion_model.get_l_moment_risk_measure(returns[["SHORT"]])
