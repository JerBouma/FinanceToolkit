"""Normality Tests Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors, normal_ad

from financetoolkit.econometrics.diagnostics import normality_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# ruff: noqa: PLR2004

SAMPLE_SIZES = [3, 4, 5, 6, 8, 11, 12, 30, 250, 1500]


def samples(count):
    rng = np.random.default_rng(count)
    return [
        rng.standard_normal(count),
        rng.standard_t(4, count),
        rng.exponential(size=count),
    ]


@pytest.mark.parametrize("count", SAMPLE_SIZES)
def test_the_shapiro_wilk_test_matches_scipy(count):
    for values in samples(count):
        result = normality_model.get_shapiro_wilk_test(values)
        reference = stats.shapiro(values)

        # scipy rounds W at about 1e-10 on some platforms; Royston's transformation magnifies that
        # in the p-value of large samples.
        assert result["Shapiro-Wilk Statistic"] == pytest.approx(
            reference.statistic, abs=1e-8
        )
        assert result["P-Value"] == pytest.approx(reference.pvalue, rel=1e-6)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("count", SAMPLE_SIZES[2:])
def test_the_anderson_darling_test_matches_statsmodels_and_scipy(count):
    for values in samples(count):
        result = normality_model.get_anderson_darling_test(values)
        statistic, p_value = normal_ad(values)

        assert result["Anderson-Darling Statistic"] == pytest.approx(
            statistic, rel=1e-6
        )
        assert result["P-Value"] == pytest.approx(p_value, abs=1e-10)
        assert result["Anderson-Darling Statistic"] == pytest.approx(
            stats.anderson(values, "norm").statistic, rel=1e-6
        )


@pytest.mark.parametrize("count", SAMPLE_SIZES[2:])
def test_the_lilliefors_test_matches_statsmodels(count):
    for values in samples(count):
        result = normality_model.get_lilliefors_test(values)
        statistic, p_value = lilliefors(values, pvalmethod="approx")

        assert result["Lilliefors Statistic"] == pytest.approx(statistic, abs=1e-12)
        # Dallal-Wilkinson below 0.10 agrees exactly; above it statsmodels interpolates its
        # own simulated table and the Toolkit simulates, which agree within the simulation error
        # up to 100 observations. Beyond 100 statsmodels scales its table, which gives 0.46 and
        # 0.26 where 100,000 simulations give 0.397 and 0.237 (the Toolkit 0.398 and 0.229).
        tolerance = 1e-12 if p_value <= 0.1 else 0.02 if count <= 100 else 0.07
        assert result["P-Value"] == pytest.approx(p_value, abs=tolerance)


@pytest.mark.parametrize("count", SAMPLE_SIZES[4:])
def test_the_dagostino_pearson_test_matches_scipy(count):
    for values in samples(count):
        result = normality_model.get_dagostino_pearson_test(values)
        reference = stats.normaltest(values)

        assert result["D'Agostino-Pearson Statistic"] == pytest.approx(
            reference.statistic, rel=1e-10
        )
        assert result["P-Value"] == pytest.approx(reference.pvalue, abs=1e-12)
        assert result["Skewness Z-Score"] == pytest.approx(
            stats.skewtest(values).statistic, rel=1e-10
        )
        assert result["Kurtosis Z-Score"] == pytest.approx(
            stats.kurtosistest(values).statistic, rel=1e-10
        )


def test_the_normality_test_runs_per_series_and_per_period():
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=300, freq="D")
    returns = pd.DataFrame(
        {"A": rng.standard_normal(300), "B": rng.standard_t(3, 300)}, index=index
    )
    returns.iloc[:50, 1] = np.nan

    result = normality_model.get_normality_test(returns, method="dagostino_pearson")
    assert result.loc["D'Agostino-Pearson Statistic", "B"] == pytest.approx(
        stats.normaltest(returns["B"].dropna()).statistic
    )

    within = returns.set_index([returns.index.to_period("Y"), returns.index], drop=True)
    per_year = normality_model.get_normality_test(within, method="shapiro_wilk")
    assert list(per_year.index.get_level_values(0).unique()) == [pd.Period("2020")]
    assert per_year.loc[(pd.Period("2020"), "P-Value"), "A"] == pytest.approx(
        stats.shapiro(returns["A"].loc["2020"]).pvalue
    )


def test_a_short_or_constant_sample_has_no_normality_test():
    for method in normality_model.NORMALITY_METHODS:
        test = normality_model.NORMALITY_TESTS[method]
        assert test(np.array([1.0, 2.0])).isna().all()
        assert test(np.full(30, 0.01)).isna().all()


def test_an_unknown_normality_test_names_the_options():
    with pytest.raises(InvalidArgumentError, match="shapiro_wilk"):
        normality_model.get_normality_test(pd.Series([1.0, 2.0, 3.0]), method="jb")
