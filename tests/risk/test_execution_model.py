"""Execution Model Tests

The reference values of the market impact are those of Table 3 of Almgren, Thum, Hauptmann and
Li (2005). The optimal schedule uses the stock of the example of Almgren and Chriss (2001) and is
checked against a numerical minimization of its objective.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from financetoolkit.risk.liquidity import execution_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# A stock at 50 that trades 5 million shares a day with a bid-ask spread of 1/8.
STOCK = {
    "price_volatility": 0.95,
    "temporary_impact": 2.5e-6,
    "permanent_impact": 2.5e-7,
}


@pytest.mark.parametrize(
    ("volume", "shares", "volatility", "permanent", "costs"),
    [
        (6.561e6, 1728e6, 0.0157, 20, {0.1: 32, 0.2: 25, 0.5: 18}),  # IBM
        (1.929e6, 168e6, 0.0226, 22, {0.1: 43, 0.2: 32, 0.5: 23}),  # DRI
    ],
)
def test_almgren_market_impact_matches_the_paper(
    volume, shares, volatility, permanent, costs
):
    for horizon, expected in costs.items():
        impact, temporary, cost = execution_model.get_almgren_market_impact(
            0.1 * volume, volume, volatility, shares, horizon
        )
        # The paper rounds to whole basis points.
        assert round(impact * 10_000) == permanent
        assert round(cost * 10_000) == expected
        assert cost == pytest.approx(impact / 2 + temporary)


def test_almgren_market_impact_per_stock():
    index = ["A", "B"]
    _, _, costs = execution_model.get_almgren_market_impact(
        pd.Series([1e5, 2e5], index=index),
        pd.Series([1e6, np.nan], index=index),
        pd.Series([0.02, 0.02], index=index),
        pd.Series([1e8, 1e8], index=index),
    )
    _, _, cost = execution_model.get_almgren_market_impact(1e5, 1e6, 0.02, 1e8)

    assert costs["A"] == pytest.approx(cost)
    assert np.isnan(costs["B"])


def test_square_root_market_impact():
    impact, cost = execution_model.get_square_root_market_impact(4e4, 1e6, 0.02)

    assert impact == pytest.approx(0.02 * 0.2)
    # The average of the impact over the shares of the order.
    path = 0.02 * np.sqrt((np.arange(4e4) + 0.5) / 1e6)
    assert cost == pytest.approx(path.mean(), rel=1e-5)
    assert execution_model.get_square_root_market_impact(4e4, 1e6, 0.02, 0.5)[
        0
    ] == pytest.approx(impact / 2)


def test_timing_risk_is_the_limit_of_an_even_schedule():
    intervals = 100_000
    _, deviation = execution_model.get_schedule_cost(
        np.linspace(1, 0, intervals + 1), 2 / intervals, 0.02, 1e-6
    )

    assert execution_model.get_timing_risk(0.02, 2) == pytest.approx(
        deviation, rel=1e-4
    )


def test_schedule_cost_by_hand():
    # 100 shares: 60 in the first and 40 in the second interval of half a day.
    cost, deviation = execution_model.get_schedule_cost(
        [100, 40, 0], 0.5, 2, 0.01, permanent_impact=0.004, fixed_cost=0.05
    )

    assert cost == pytest.approx(
        0.004 * 100**2 / 2 + 0.05 * 100 + (0.01 - 0.001) / 0.5 * (60**2 + 40**2)
    )
    assert deviation == pytest.approx(2 * np.sqrt(0.5) * 40)


@pytest.mark.parametrize("risk_aversion", [1e-7, 1e-6, 2e-6])
def test_optimal_execution_minimizes_cost_and_risk(risk_aversion):
    schedule, _ = execution_model.get_optimal_execution(
        1e6, **STOCK, risk_aversion=risk_aversion
    )

    def objective(left):
        cost, deviation = execution_model.get_schedule_cost(
            1e6 * np.concatenate([[1], left, [0]]), 1, **STOCK
        )
        return (cost + risk_aversion * deviation**2) / 1e6

    numerical = minimize(objective, np.linspace(0.8, 0.2, 4), tol=1e-14).x
    np.testing.assert_allclose(schedule.to_numpy()[1:-1] / 1e6, numerical, atol=1e-6)


def test_optimal_execution_half_life_does_not_depend_on_the_order():
    # A risk aversion of 1e-6 gives the stock of the paper a kappa of about 0.6 a day.
    schedule, half_life = execution_model.get_optimal_execution(1e6, **STOCK)
    small, small_half_life = execution_model.get_optimal_execution(1e3, **STOCK)

    assert half_life == pytest.approx(1 / 0.607, rel=1e-3)
    assert small_half_life == half_life
    np.testing.assert_allclose(small * 1e3, schedule)
    assert list(schedule.index) == [0, 1, 2, 3, 4, 5]


def test_optimal_execution_at_the_limits():
    even, half_life = execution_model.get_optimal_execution(
        100, **STOCK, risk_aversion=0
    )
    np.testing.assert_allclose(even, [100, 80, 60, 40, 20, 0])
    assert half_life == np.inf

    # A tiny risk aversion approaches the even pace, a huge one trades at once.
    tiny, _ = execution_model.get_optimal_execution(100, **STOCK, risk_aversion=1e-20)
    np.testing.assert_allclose(tiny, even, atol=1e-6)
    huge, _ = execution_model.get_optimal_execution(100, **STOCK, risk_aversion=1e300)
    np.testing.assert_allclose(huge, [100, 0, 0, 0, 0, 0], atol=1e-9)

    single, _ = execution_model.get_optimal_execution(100, **STOCK, intervals=1)
    np.testing.assert_allclose(single, [100, 0])


def test_invalid_inputs():
    with pytest.raises(InvalidArgumentError, match="order_shares must be positive"):
        execution_model.get_almgren_market_impact(0, 1e6, 0.02, 1e8)
    with pytest.raises(InvalidArgumentError, match="horizon must be positive"):
        execution_model.get_almgren_market_impact(1e4, 1e6, 0.02, 1e8, horizon=0)
    with pytest.raises(InvalidArgumentError, match="average_daily_volume"):
        execution_model.get_square_root_market_impact(1e4, 0, 0.02)
    with pytest.raises(InvalidArgumentError, match="can't be negative"):
        execution_model.get_almgren_market_impact(1e4, 1e6, -0.02, 1e8)
    with pytest.raises(InvalidArgumentError, match="horizon must be positive"):
        execution_model.get_timing_risk(0.02, -1)
    with pytest.raises(InvalidArgumentError, match="can't be negative"):
        execution_model.get_optimal_execution(1e6, **STOCK, risk_aversion=-1e-6)
    with pytest.raises(InvalidArgumentError, match="too long"):
        execution_model.get_optimal_execution(1e6, **STOCK, horizon=40, intervals=1)
