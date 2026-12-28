"""Normalized Earnings and Dividend Policy Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.valuation import earnings_model


def test_normalized_earnings_average_the_margin_and_scale_it_to_the_current_revenue():
    income = pd.DataFrame([[10.0, 30.0, 20.0]], index=["A"], columns=[2021, 2022, 2023])
    revenue = pd.DataFrame(
        [[100.0, 200.0, 400.0]], index=["A"], columns=[2021, 2022, 2023]
    )

    normalized = earnings_model.get_normalized_earnings(income, revenue, window=3)

    # The margins are 10%, 15% and 5%, on average 10%, times the latest revenue of 400.
    assert normalized.loc["A", 2023] == pytest.approx(40.0)
    assert normalized.loc["A", [2021, 2022]].isna().all()
    # Without a scale it is the average of the earnings, from two of the three years.
    average = earnings_model.get_normalized_earnings(income, window=3, min_periods=2)
    assert average.loc["A", 2022] == pytest.approx(20.0)
    assert average.loc["A", 2023] == pytest.approx(20.0)


def test_normalized_earnings_leave_out_a_scale_that_is_not_positive():
    income = pd.DataFrame([[10.0, 30.0]], index=["A"], columns=[2022, 2023])
    revenue = pd.DataFrame([[0.0, 200.0]], index=["A"], columns=[2022, 2023])

    normalized = earnings_model.get_normalized_earnings(
        income, revenue, window=2, min_periods=1
    )

    assert normalized.loc["A", 2023] == pytest.approx(30.0)


def test_lintner_model_recovers_the_speed_and_target_payout():
    earnings = pd.Series([100.0, 110, 95, 130, 150, 140, 170, 160, 190, 210])
    # A speed of adjustment of 0.4 towards a target payout of 0.5, with an intercept of 1.
    dividends = [40.0]
    for value in earnings.iloc[1:]:
        dividends.append(dividends[-1] + 1 + 0.4 * (0.5 * value - dividends[-1]))
    dividends = pd.Series(dividends)

    fit = earnings_model.get_lintner_dividend_model(dividends, earnings)

    assert fit["Intercept"] == pytest.approx(1.0)
    assert fit["Speed of Adjustment"] == pytest.approx(0.4)
    assert fit["Target Payout Ratio"] == pytest.approx(0.5)
    assert fit["R Squared"] == pytest.approx(1.0)
    assert fit["Observations"] == 9  # noqa: PLR2004


def test_lintner_model_matches_a_least_squares_fit_and_needs_four_years():
    rng = np.random.default_rng(1)
    earnings = pd.Series(rng.uniform(80, 200, 15))
    dividends = pd.Series(rng.uniform(30, 90, 15))

    fit = earnings_model.get_lintner_dividend_model(dividends, earnings)
    design = np.column_stack(
        [np.ones(14), earnings.iloc[1:], dividends.iloc[:-1].to_numpy()]
    )
    expected, *_ = np.linalg.lstsq(design, np.diff(dividends.to_numpy()), rcond=None)

    assert fit["Speed of Adjustment"] == pytest.approx(-expected[2])
    # Random dividends react negatively to earnings here, so there is no payout they aim for.
    assert fit["Earnings Coefficient"] == pytest.approx(expected[1])
    assert expected[1] < 0
    assert np.isnan(fit["Target Payout Ratio"])

    short = earnings_model.get_lintner_dividend_model(
        dividends.iloc[:4], earnings.iloc[:4]
    )
    assert short.drop("Observations").isna().all()
    assert short["Observations"] == 3  # noqa: PLR2004


@pytest.mark.parametrize("scale", [1.0, 1e10])
def test_lintner_model_gives_no_target_for_a_steadily_growing_dividend(scale):
    dividends = pd.Series(np.arange(10.0, 31.0)) * scale

    for seed in range(50):
        earnings = pd.Series(np.random.default_rng(seed).uniform(80, 200, 21)) * scale
        fit = earnings_model.get_lintner_dividend_model(dividends, earnings)

        assert np.isnan(fit["Target Payout Ratio"])
