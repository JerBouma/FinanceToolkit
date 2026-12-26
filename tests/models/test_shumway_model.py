"""Shumway Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.distress import shumway_model


def test_shumway_coefficients_are_those_of_table_6():
    # Shumway (2001), Table 6, panel B (market and accounting variables) and panel A
    # (market variables only).
    assert shumway_model.COEFFICIENTS["combined"] == {
        "Constant": -13.303,
        "NI/TA": -1.982,
        "TL/TA": 3.593,
        "RELSIZE": -0.467,
        "EXRET": -1.809,
        "SIGMA": 5.791,
    }
    assert shumway_model.COEFFICIENTS["market"]["Constant"] == -12.027
    assert shumway_model.COEFFICIENTS["market"]["RELSIZE"] == -0.503
    assert shumway_model.COEFFICIENTS["market"]["EXRET"] == -2.072
    assert shumway_model.COEFFICIENTS["market"]["SIGMA"] == 9.834


def test_get_shumway_score_and_probability():
    frame = pd.DataFrame
    score = shumway_model.get_shumway_score(
        net_income_to_total_assets=frame([[0.05]]),
        total_liabilities_to_total_assets=frame([[0.5]]),
        relative_size=frame([[-10.0]]),
        excess_return=frame([[0.0]]),
        sigma=frame([[0.1]]),
    )
    expected = -13.303 - 1.982 * 0.05 + 3.593 * 0.5 - 0.467 * -10 + 5.791 * 0.1
    assert score.iloc[0, 0] == pytest.approx(expected)
    probability = shumway_model.get_shumway_bankruptcy_probability(score)
    assert probability.iloc[0, 0] == pytest.approx(
        np.exp(expected) / (1 + np.exp(expected))
    )

    market = shumway_model.get_shumway_score(
        0.0, 0.0, frame([[-10.0]]), frame([[0.2]]), frame([[0.1]]), method="market"
    )
    assert market.iloc[0, 0] == pytest.approx(
        -12.027 - 0.503 * -10 - 2.072 * 0.2 + 9.834 * 0.1
    )


def test_excess_return_and_residual_sigma():
    rng = np.random.default_rng(11)
    market = rng.normal(0.01, 0.04, 12)
    company = 0.002 + 1.3 * market + rng.normal(0, 0.02, 12)

    def months(values):
        return [pd.DataFrame([[value]]) for value in values]

    excess = shumway_model.get_excess_return(months(company), months(market))
    assert excess.iloc[0, 0] == pytest.approx(
        np.prod(1 + company) - np.prod(1 + market)
    )

    sigma = shumway_model.get_residual_sigma(months(company), months(market))
    slope, intercept = np.polyfit(market, company, 1)
    residuals = company - intercept - slope * market
    assert sigma.iloc[0, 0] == pytest.approx(np.sqrt((residuals**2).sum() / 10))

    # A missing month leaves both NaN, as Shumway drops fewer than 12 months.
    company[3] = np.nan
    assert (
        shumway_model.get_residual_sigma(months(company), months(market))
        .isna()
        .all()
        .all()
    )
    assert (
        shumway_model.get_excess_return(months(company), months(market))
        .isna()
        .all()
        .all()
    )


def test_truncation_bounds_are_those_of_table_1():
    values = pd.DataFrame([[-1.0, 0.0, 1.0]])
    clipped = shumway_model.get_truncated_variable(values, "NI/TA")
    assert list(clipped.iloc[0]) == [-0.329, 0.0, 0.231]


def test_monthly_returns_use_the_calendar_month_ends():
    # Prices are 100 on every day except the month ends, which grow 10% a month (Jun 30 = 100,
    # Jul 31 = 110, Aug 31 = 121, Sep 30 = 133.1). A date that is not the 31st, such as Sep 30,
    # must still return the change between month ends: 10% in each of the three months, not a
    # return over the 30th of the earlier months (Aug 30 and Jul 30 both sit at 100).
    days = pd.date_range("2022-05-01", "2022-10-31", freq="D")
    prices = pd.DataFrame({"A": 100.0}, index=days)
    prices.loc["2022-06-30", "A"] = 100.0
    prices.loc["2022-07-31", "A"] = 110.0
    prices.loc["2022-08-31", "A"] = 121.0
    prices.loc["2022-09-30", "A"] = 133.1
    dates = pd.DataFrame({"2022-09-30": [pd.Timestamp("2022-09-30")]}, index=["A"])

    returns = shumway_model.get_monthly_returns(prices, dates, months=3)

    assert [r.iloc[0, 0] for r in returns] == pytest.approx([0.1, 0.1, 0.1])


def test_monthly_returns_do_not_use_prices_after_the_date():
    # The date is Feb 2, 2024, not a month end, so the latest month before it ends on Jan 31 and no
    # price after the date may enter any return. Scaling every price from Feb 3 on by 1.5 must leave the
    # returns of the months before the date unchanged.
    days = pd.date_range("2023-06-01", "2024-03-31", freq="D")
    prices = pd.DataFrame({"A": np.linspace(100.0, 130.0, len(days))}, index=days)
    scaled = prices.copy()
    scaled.loc["2024-02-03":] *= 1.5
    dates = pd.DataFrame({"2024-02-02": [pd.Timestamp("2024-02-02")]}, index=["A"])

    before = shumway_model.get_monthly_returns(prices, dates, months=6)
    after = shumway_model.get_monthly_returns(scaled, dates, months=6)

    for original, changed in zip(before, after):
        assert changed.iloc[0, 0] == pytest.approx(original.iloc[0, 0], rel=1e-12)
