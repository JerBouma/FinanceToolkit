"""Return-Based Characteristics Model Tests"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from financetoolkit.performance import characteristics_model, performance_model


@pytest.fixture(name="returns")
def fixture_returns():
    rng = np.random.default_rng(3)

    return pd.DataFrame(
        rng.normal(0.0004, 0.015, (1400, 2)),
        index=pd.period_range("2019-01-01", periods=1400, freq="D"),
        columns=["A", "B"],
    )


def test_maximum_daily_return_takes_the_largest_returns_of_the_month(returns):
    maximum = characteristics_model.get_maximum_daily_return(returns)
    maximum_five = characteristics_model.get_maximum_daily_return(returns, top=5)

    month = returns.loc[returns.index.asfreq("M") == pd.Period("2019-03", "M"), "A"]

    assert np.isclose(maximum.loc["2019-03", "A"], month.max())
    assert np.isclose(maximum_five.loc["2019-03", "A"], month.nlargest(5).mean())


def test_maximum_daily_return_needs_top_returns_and_skips_missing_days(returns):
    returns = returns.copy()
    returns.loc[returns.index.asfreq("M") == pd.Period("2019-02", "M"), "B"] = np.nan
    returns.loc["2019-03-05", "A"] = np.nan

    maximum = characteristics_model.get_maximum_daily_return(returns, top=5)
    month = returns.loc[
        returns.index.asfreq("M") == pd.Period("2019-03", "M"), "A"
    ].dropna()

    assert np.isnan(maximum.loc["2019-02", "B"])
    assert np.isclose(maximum.loc["2019-03", "A"], month.nlargest(5).mean())


def test_52_week_high_ratio_divides_by_the_high_of_the_last_year(returns):
    prices = (1 + returns).cumprod() * 100
    ratio = characteristics_model.get_52_week_high_ratio(prices)

    assert np.isclose(
        ratio["A"].iloc[-1], prices["A"].iloc[-1] / prices["A"].iloc[-252:].max()
    )
    assert ratio.iloc[:251].isna().all().all()
    assert (ratio.dropna() <= 1).all().all()


def test_information_discreteness_counts_the_days_of_the_formation_period(returns):
    discreteness = characteristics_model.get_information_discreteness(returns)

    formation = returns["A"].iloc[-252:-21]
    expected = np.sign((1 + formation).prod() - 1) * (
        (formation < 0).mean() - (formation > 0).mean()
    )

    assert np.isclose(discreteness["A"].iloc[-1], expected)
    assert discreteness.iloc[:251].isna().all().all()


def test_information_discreteness_of_a_steady_winner_is_minus_one():
    returns = pd.Series(
        0.001, index=pd.period_range("2020-01-01", periods=300, freq="D"), name="A"
    )

    assert characteristics_model.get_information_discreteness(returns).iloc[-1] == -1


def test_time_series_momentum_scales_the_sign_by_the_ex_ante_volatility(returns):
    position = characteristics_model.get_time_series_momentum(returns, 0.0001)

    # The exponential weights (1 - δ) δ^i with δ / (1 - δ) = 60, normalized over the returns so far.
    values = returns["A"].to_numpy()
    delta = 60 / 61
    weights = (1 - delta) * delta ** np.arange(len(values))[::-1]
    weights = weights / weights.sum()
    mean = weights @ values
    volatility = np.sqrt(252 * weights @ (values - mean) ** 2)
    excess_return = (1 + returns["A"].iloc[-252:]).prod() - 1.0001**252

    assert np.isclose(position["A"].iloc[-1], np.sign(excess_return) * 0.4 / volatility)
    assert position.iloc[:251].isna().all().all()


def test_time_series_momentum_annualizes_per_asset(returns):
    position = characteristics_model.get_time_series_momentum(
        returns, 0.0, periods_per_year=pd.Series({"A": 252.0, "B": 365.0})
    )
    position_252 = characteristics_model.get_time_series_momentum(returns, 0.0)

    assert np.isclose(position["A"].iloc[-1], position_252["A"].iloc[-1])
    assert np.isclose(
        position["B"].iloc[-1], position_252["B"].iloc[-1] * np.sqrt(252 / 365)
    )


def test_residual_momentum_matches_a_statsmodels_regression():
    rng = np.random.default_rng(5)
    months = pd.period_range("2015-01", periods=60, freq="M")
    factors = pd.DataFrame(
        rng.normal(0, 0.04, (60, 3)), index=months, columns=["Mkt-RF", "SMB", "HML"]
    )
    excess_returns = pd.DataFrame(
        {
            "A": 0.002 + factors @ np.array([1.1, 0.3, -0.2]) + rng.normal(0, 0.03, 60),
            "B": factors @ np.array([0.8, -0.1, 0.4]) + rng.normal(0, 0.05, 60),
        }
    )

    residual_momentum = characteristics_model.get_residual_momentum(
        excess_returns, factors
    )

    for end in (35, 59):
        window = slice(end - 35, end + 1)
        residuals = (
            sm.OLS(
                excess_returns["A"].iloc[window], sm.add_constant(factors.iloc[window])
            )
            .fit()
            .resid.iloc[-12:-1]
        )
        assert np.isclose(
            residual_momentum["A"].iloc[end], residuals.sum() / residuals.std(ddof=1)
        )

    assert residual_momentum.iloc[:35].isna().all().all()


def test_residual_momentum_needs_complete_months():
    months = pd.period_range("2015-01", periods=40, freq="M")
    factors = pd.DataFrame(
        np.random.default_rng(6).normal(0, 0.04, (40, 3)), index=months
    )
    excess_returns = factors.iloc[:, [0]].rename(columns={0: "A"}) * 1.2 + 0.001
    excess_returns.iloc[10, 0] = np.nan

    residual_momentum = characteristics_model.get_residual_momentum(
        excess_returns, factors
    )

    # Every window up to month 46 holds the missing month 10.
    assert residual_momentum["A"].isna().all()


def test_frazzini_pedersen_beta_shrinks_the_correlation_beta_towards_one(returns):
    benchmark = returns["B"] * 0.5 + returns["A"] * 0.7
    beta = performance_model.get_frazzini_pedersen_beta(returns, benchmark)

    asset = np.log1p(returns["A"])
    market = np.log1p(benchmark)
    correlation = np.corrcoef(
        asset.rolling(3).sum().iloc[-1260:], market.rolling(3).sum().iloc[-1260:]
    )[0, 1]
    expected = (
        0.6 * correlation * asset.iloc[-252:].std() / market.iloc[-252:].std() + 0.4
    )

    assert np.isclose(beta["A"].iloc[-1], expected)
    # At least 750 three-day returns for the correlation.
    assert beta.iloc[:751].isna().all().all()
    assert beta.iloc[752:].notna().all().all()
