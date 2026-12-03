"""Credit Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.stats import norm

from financetoolkit.models.distress import credit_model


@pytest.mark.parametrize("time_horizon", [0.0, -1.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("default_point", [0.0, 80.0])
def test_merton_model_rejects_invalid_horizons_before_solving(
    time_horizon, default_point, mocker
):
    solver = mocker.patch("financetoolkit.models.distress.credit_model.fsolve")

    result = credit_model.get_merton_model(
        100.0, 0.4, default_point, 0.04, time_horizon=time_horizon
    )

    solver.assert_not_called()
    assert result["Default Point"] == default_point
    assert result.drop("Default Point").isna().all()


def test_merton_model_solves_both_equations():
    result = credit_model.get_merton_model(100, 0.4, 80, 0.04)
    value, volatility = result["Asset Value"], result["Asset Volatility"]
    d1 = (np.log(value / 80) + (0.04 + volatility**2 / 2)) / volatility
    d2 = d1 - volatility

    assert value * norm.cdf(d1) - 80 * np.exp(-0.04) * norm.cdf(d2) == pytest.approx(
        100
    )
    assert norm.cdf(d1) * volatility * value == pytest.approx(0.4 * 100)
    assert result["Probability of Default"] == pytest.approx(
        norm.cdf(-result["Distance to Default"])
    )


def test_merton_credit_spread_matches_financepy():
    # FinancePy MertonFirm(60, 50, 2, 0.03, 0.03, 0.35): equity_value, debt_value and
    # credit_spread. The equity and its volatility of that firm are the model's inputs.
    asset_value, asset_volatility, face, rate, years = 60.0, 0.35, 50.0, 0.03, 2.0
    d1 = (np.log(asset_value / face) + (rate + asset_volatility**2 / 2) * years) / (
        asset_volatility * np.sqrt(years)
    )
    equity = 18.119660661926517
    equity_volatility = norm.cdf(d1) * asset_volatility * asset_value / equity

    result = credit_model.get_merton_model(
        equity, equity_volatility, face, rate, time_horizon=years
    )

    assert result["Asset Value"] == pytest.approx(asset_value, rel=1e-6)
    assert result["Debt Value"] == pytest.approx(41.88033933807348, rel=1e-6)
    assert result["Credit Spread"] == pytest.approx(0.05860325841516467, rel=1e-5)
    assert result["Credit Spread"] == pytest.approx(
        -np.log(result["Debt Value"] / face) / years - rate
    )
    # The probability of default stays the last output, the score the factor analysis uses.
    assert result.index[-1] == "Probability of Default"


def test_merton_model_without_debt_or_data():
    assert (
        credit_model.get_merton_model(100, 0.4, 0, 0.04)["Probability of Default"] == 0
    )
    assert credit_model.get_merton_model(100, 0.4, 0, 0.04)["Credit Spread"] == 0
    assert np.isnan(
        credit_model.get_merton_model(np.nan, 0.4, 80, 0.04)["Distance to Default"]
    )


def test_synthetic_rating():
    table = pd.DataFrame(
        {
            "Lower": [-100000, 1, 3],
            "Upper": [0.999, 2.999, 100000],
            "Rating": ["B", "BBB", "AAA"],
            "Default Spread": [0.05, 0.01, 0.004],
        }
    )
    assert credit_model.get_synthetic_rating(0.5, table) == ("B", 0.05)
    assert credit_model.get_synthetic_rating(2.0, table) == ("BBB", 0.01)
    assert credit_model.get_synthetic_rating(float("inf"), table) == ("AAA", 0.004)
    assert credit_model.get_synthetic_rating(float("nan"), table)[0] == ""


def test_synthetic_rating_clips_to_the_table():
    table = pd.DataFrame(
        {
            "Lower": [-10, 1, 3],
            "Upper": [0.999, 2.999, 100000],
            "Rating": ["D", "BBB", "AAA"],
            "Default Spread": [0.19, 0.01, 0.004],
        }
    )
    # A coverage below the lowest bound (a large operating loss) is the worst rating.
    assert credit_model.get_synthetic_rating(-50.0, table) == ("D", 0.19)
    assert credit_model.get_synthetic_rating(1e9, table) == ("AAA", 0.004)


def test_the_iterative_merton_model_recovers_the_simulated_assets():
    rng = np.random.default_rng(0)
    days, asset_volatility, default_point, rate = 253, 0.25, 60.0, 0.03
    log_returns = rng.normal(
        (0.08 - asset_volatility**2 / 2) / 252,
        asset_volatility / np.sqrt(252),
        days - 1,
    )
    assets = 100 * np.exp(np.cumsum(np.r_[0, log_returns]))
    equity = pd.Series(
        [
            credit_model.get_merton_equity_value(
                value, default_point, rate, asset_volatility
            )
            for value in assets
        ]
    )

    result = credit_model.get_iterative_merton_model(
        equity, default_point, pd.Series(rate, index=equity.index)
    )

    sample_volatility = np.diff(np.log(assets)).std(ddof=1) * np.sqrt(252)
    assert result["Asset Volatility"] == pytest.approx(sample_volatility, abs=1e-3)
    # The equity was priced with the volatility of 0.25 the iteration only estimates, so
    # the asset value solved from it differs by the gap between the two.
    assert result["Asset Value"] == pytest.approx(assets[-1], rel=1e-3)
    # Too short a history has no volatility to iterate on.
    assert np.isnan(
        credit_model.get_iterative_merton_model(
            equity.iloc[:30], default_point, pd.Series(rate, index=equity.index[:30])
        )["Asset Volatility"]
    )


def test_the_naive_distance_to_default_by_hand():
    result = credit_model.get_naive_distance_to_default(50.0, 0.4, 40.0, 0.1)
    asset_volatility = 50 / 90 * 0.4 + 40 / 90 * (0.05 + 0.25 * 0.4)

    assert result["Asset Value"] == 90
    assert result["Asset Volatility"] == pytest.approx(asset_volatility)
    assert result["Distance to Default"] == pytest.approx(
        (np.log(90 / 40) + 0.1 - asset_volatility**2 / 2) / asset_volatility
    )


def test_the_black_cox_probability_matches_a_simulated_first_passage():
    rng = np.random.default_rng(1)
    value, volatility, barrier, drift = 100.0, 0.3, 70.0, 0.03
    steps, paths = 2000, 20000
    dt = 1 / steps
    log_distance = np.full(paths, np.log(value / barrier))
    hit = np.zeros(paths, dtype=bool)
    for _ in range(steps):
        log_distance += (drift - volatility**2 / 2) * dt + volatility * np.sqrt(
            dt
        ) * rng.standard_normal(paths)
        hit |= log_distance <= 0

    probability = credit_model.get_black_cox_default_probability(
        value, volatility, barrier, drift
    )

    # A path checked at 2,000 times misses some crossings in between, so the simulation
    # lies slightly below the continuous probability.
    assert hit.mean() < probability < hit.mean() + 0.015  # noqa: PLR2004
    assert credit_model.get_black_cox_default_probability(60, 0.3, 70, 0.03) == 1


def test_the_merton_recovery_rate_is_the_expected_asset_value_below_the_default_point():
    value, volatility, default_point, rate = 100.0, 0.3, 80.0, 0.03
    scale = volatility

    def density(asset_value):
        return norm.pdf(
            (np.log(asset_value / value) - (rate - volatility**2 / 2)) / scale
        ) / (asset_value * scale)

    below = integrate.quad(
        lambda asset_value: asset_value * density(asset_value), 1e-9, default_point
    )[0]
    probability = integrate.quad(density, 1e-9, default_point)[0]

    assert credit_model.get_merton_recovery_rate(
        value, volatility, default_point, rate
    ) == pytest.approx(below / probability / default_point, rel=1e-6)


def test_the_creditgrades_spread_equates_the_premium_and_protection_legs():
    share_price, volatility, debt_per_share, rate, maturity = (
        20.0,
        0.45,
        30.0,
        0.04,
        5.0,
    )
    result = credit_model.get_creditgrades_model(
        share_price, volatility, debt_per_share, rate, maturity
    )
    sigma = volatility * share_price / (share_price + 0.5 * debt_per_share)
    d = (share_price + 0.5 * debt_per_share) / (0.5 * debt_per_share) * np.exp(0.09)

    def survival(time):
        return credit_model.get_creditgrades_survival(np.log(d), d, 0.3, sigma, time)

    premium = integrate.quad(
        lambda time: np.exp(-rate * time) * survival(time), 0, maturity
    )[0]
    # The protection pays 1 - R on the defaults at the start (the barrier may already lie
    # above the assets) and on those after it.
    protection = 0.5 * (
        1
        - survival(0)
        + integrate.quad(
            lambda time: -np.exp(-rate * time)
            * (survival(time + 1e-6) - survival(time - 1e-6))
            / 2e-6,
            1e-6,
            maturity,
            limit=200,
        )[0]
    )

    assert result["Credit Spread"] == pytest.approx(protection / premium, rel=1e-4)
    assert result["Probability of Default"] == pytest.approx(
        1 - result["Survival Probability"]
    )


def test_the_altman_rating_equivalent_is_the_nearest_median():
    assert credit_model.get_altman_rating_equivalent(8.9) == "AAA/AA+"
    assert credit_model.get_altman_rating_equivalent(6.0) == "A-"
    assert credit_model.get_altman_rating_equivalent(5.76) == "BBB"
    assert credit_model.get_altman_rating_equivalent(-2) == "CC/D"
    assert credit_model.get_altman_rating_equivalent(np.nan) == ""
