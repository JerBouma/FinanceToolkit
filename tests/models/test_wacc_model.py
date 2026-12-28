"""WACC Model Tests""" ""
import itertools

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.valuation import wacc_model


@pytest.mark.parametrize(
    "total_debt, interest_expense", [(1000.0, 50.0), (0.0, 0.0), (1000.0, 10.0)]
)
def test_weighted_average_cost_of_capital_accepts_scalar_inputs(
    total_debt, interest_expense
):
    inputs = {
        "share_price": 10.0,
        "total_shares_outstanding": 100.0,
        "interest_expense": interest_expense,
        "total_debt": total_debt,
        "risk_free_rate": 0.02,
        "beta": 1.0,
        "benchmark_returns": 0.08,
        "income_tax_expense": 21.0,
        "income_before_tax": 100.0,
    }
    expected = wacc_model.get_weighted_average_cost_of_capital(
        **{name: pd.Series([value]) for name, value in inputs.items()}
    )

    result = wacc_model.get_weighted_average_cost_of_capital(**inputs)

    pd.testing.assert_frame_equal(result, expected)
    equity = inputs["share_price"] * inputs["total_shares_outstanding"]
    expected_wacc = (equity * 0.08 + interest_expense * 0.79) / (equity + total_debt)
    assert result.loc["Weighted Average Cost of Capital", 0] == pytest.approx(
        expected_wacc
    )


@pytest.mark.parametrize(
    "scalar_equity", [False, True], ids=["labelled-equity", "scalar-equity"]
)
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"cost_of_debt": 0.05}, id="cost-of-debt"),
        pytest.param({"market_value_debt": 100.0}, id="market-value-debt"),
        pytest.param({"cost_of_debt": 0.0}, id="zero-cost-of-debt"),
        pytest.param({"market_value_debt": 0.0}, id="zero-market-value-debt"),
        pytest.param({"cost_of_debt": np.nan}, id="missing-cost-of-debt"),
        pytest.param({"market_value_debt": np.nan}, id="missing-market-value-debt"),
        pytest.param({"cost_of_debt": np.inf}, id="infinite-cost-of-debt"),
    ],
)
def test_weighted_average_cost_of_capital_accepts_scalar_debt_overrides(
    overrides, scalar_equity
):
    periods = pd.period_range("2021", periods=4, freq="Y", name="Period")
    inputs = {
        "share_price": pd.Series(10.0, index=periods),
        "total_shares_outstanding": pd.Series(100.0, index=periods),
        "interest_expense": pd.Series([20.0, 0.0, 0.0, 0.0], index=periods),
        "total_debt": pd.Series([200.0, 400.0, 0.0, np.nan], index=periods),
        "risk_free_rate": pd.Series(0.02, index=periods),
        "beta": pd.Series(1.0, index=periods),
        "benchmark_returns": pd.Series(0.08, index=periods),
        "income_tax_expense": pd.Series(25.0, index=periods),
        "income_before_tax": pd.Series(100.0, index=periods),
    }
    labelled_overrides = {
        name: pd.Series(value, index=periods) for name, value in overrides.items()
    }
    expected = wacc_model.get_weighted_average_cost_of_capital(
        **inputs, **labelled_overrides
    )

    if scalar_equity:
        inputs.update(share_price=10.0, total_shares_outstanding=100.0)

    result = wacc_model.get_weighted_average_cost_of_capital(**inputs, **overrides)

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "scalar_equity", [False, True], ids=["labelled-equity", "scalar-equity"]
)
def test_weighted_average_cost_of_capital_broadcasts_scalar_overrides_to_dataframes(
    scalar_equity,
):
    periods = pd.period_range("2021", periods=3, freq="Y", name="Period")
    tickers = pd.Index(["AAA", "BBB"], name="Ticker")

    def by_ticker(value):
        return pd.DataFrame(value, index=tickers, columns=periods)

    inputs = {
        "share_price": by_ticker(10.0),
        "total_shares_outstanding": by_ticker(100.0),
        "interest_expense": by_ticker(20.0),
        "total_debt": by_ticker(200.0),
        "risk_free_rate": pd.Series(0.02, index=periods),
        "beta": by_ticker(1.0).T,
        "benchmark_returns": pd.Series(0.08, index=periods),
        "income_tax_expense": by_ticker(25.0),
        "income_before_tax": by_ticker(100.0),
    }
    expected = wacc_model.get_weighted_average_cost_of_capital(
        **inputs, market_value_debt=by_ticker(250.0), cost_of_debt=by_ticker(0.05)
    )

    if scalar_equity:
        inputs.update(share_price=10.0, total_shares_outstanding=100.0)

    result = wacc_model.get_weighted_average_cost_of_capital(
        **inputs, market_value_debt=250.0, cost_of_debt=0.05
    )

    pd.testing.assert_frame_equal(result, expected)


def test_get_cost_of_equity(recorder):
    recorder.capture(
        wacc_model.get_cost_of_equity(
            risk_free_rate=pd.Series([0.01, 0.02, 0.03, 0.0, 0.05]),
            beta=pd.Series([1, 1.2, 1.1, 1.3, 0.9]),
            benchmark_returns=pd.Series([0.03, 0.04, 0.06, 0.05, 0.10]),
        )
    )


def test_get_cost_of_debt(recorder):
    recorder.capture(
        wacc_model.get_cost_of_debt(
            interest_expense=pd.Series([10, 20, 33, 0, 5]),
            total_debt=pd.Series([100, 102, 101, 103, 90]),
        )
    )


def test_get_weighted_average_cost_of_capital(recorder):
    recorder.capture(
        wacc_model.get_weighted_average_cost_of_capital(
            share_price=pd.Series([10, 20, 33, 20, 5]),
            total_shares_outstanding=pd.Series([100, 102, 101, 103, 90]),
            interest_expense=pd.Series([10, 20, 33, 0, 5]),
            total_debt=pd.Series([100, 102, 101, 103, 90]),
            risk_free_rate=pd.Series([0.01, 0.02, 0.03, 0.0, 0.05]),
            beta=pd.Series([1, 1.2, 1.1, 1.3, 0.9]),
            benchmark_returns=pd.Series([0.03, 0.04, 0.06, 0.05, 0.10]),
            income_tax_expense=pd.Series([10, 20, 33, 0, 5]),
            income_before_tax=pd.Series([100, 102, 101, 103, 90]),
        )
    )


def test_weighted_average_cost_of_capital_without_debt_is_the_cost_of_equity():
    wacc = wacc_model.get_weighted_average_cost_of_capital(
        share_price=pd.Series([10.0, 10.0]),
        total_shares_outstanding=pd.Series([100.0, 100.0]),
        interest_expense=pd.Series([0.0, 5.0]),
        total_debt=pd.Series([0.0, 1000.0]),
        risk_free_rate=pd.Series([0.02, 0.02]),
        beta=pd.Series([1.0, 1.0]),
        benchmark_returns=pd.Series([0.08, 0.08]),
        income_tax_expense=pd.Series([0.0, 0.0]),
        income_before_tax=pd.Series([0.0, 100.0]),
    )

    # The components are the rows.
    assert wacc.loc["Cost of Debt"].tolist() == [0.0, 0.005]
    assert (
        wacc.loc["Weighted Average Cost of Capital", 0] == wacc.loc["Cost of Equity", 0]
    )


def test_weighted_average_cost_of_capital_keeps_the_tax_rate_within_zero_and_one():
    wacc = wacc_model.get_weighted_average_cost_of_capital(
        share_price=pd.Series([10.0, 10.0, 10.0]),
        total_shares_outstanding=pd.Series([100.0, 100.0, 100.0]),
        interest_expense=pd.Series([50.0, 50.0, 50.0]),
        total_debt=pd.Series([1000.0, 1000.0, 1000.0]),
        risk_free_rate=pd.Series([0.02, 0.02, 0.02]),
        beta=pd.Series([1.0, 1.0, 1.0]),
        benchmark_returns=pd.Series([0.08, 0.08, 0.08]),
        # A tax benefit on a profit, a loss (no taxable income to shield) and an ordinary rate.
        income_tax_expense=pd.Series([-20.0, 30.0, 21.0]),
        income_before_tax=pd.Series([100.0, -10.0, 100.0]),
    )

    assert wacc.loc["Corporate Tax Rate"].tolist() == [0.0, 0.0, 0.21]
    # Half equity at 8% and half debt at 5% before tax.
    assert wacc.loc["Weighted Average Cost of Capital"].tolist() == pytest.approx(
        [0.065, 0.065, 0.5 * 0.08 + 0.5 * 0.05 * 0.79]
    )


def test_corporate_tax_rate_is_clipped_and_zero_without_a_pre_tax_profit():
    tax_rate = wacc_model.get_corporate_tax_rate(
        income_tax_expense=pd.Series([-20.0, 30.0, 21.0, 150.0, -5.0]),
        income_before_tax=pd.Series([100.0, -10.0, 100.0, 100.0, -50.0]),
    )

    # A tax benefit on a profit, a loss, an ordinary rate, tax above the profit and two losses.
    assert tax_rate.tolist() == [0.0, 0.0, 0.21, 1.0, 0.0]
    assert wacc_model.get_corporate_tax_rate(-5.0, -50.0) == 0.0
    assert wacc_model.get_corporate_tax_rate(21.0, 100.0) == pytest.approx(0.21)


def test_debt_without_an_interest_expense_has_an_unknown_cost_of_debt():
    cost_of_debt = wacc_model.get_cost_of_debt(
        interest_expense=pd.Series([50.0, 0.0, 0.0]),
        total_debt=pd.Series([1000.0, 1000.0, 0.0]),
    )
    # Debt without a reported interest expense is not free debt; no debt at all is 0 / 0.
    assert cost_of_debt.iloc[0] == 0.05
    assert cost_of_debt.iloc[1:].isna().all()
    assert np.isnan(wacc_model.get_cost_of_debt(0.0, 1000.0))

    wacc = wacc_model.get_weighted_average_cost_of_capital(
        share_price=pd.Series([10.0, 10.0, 10.0]),
        total_shares_outstanding=pd.Series([100.0, 100.0, 100.0]),
        interest_expense=pd.Series([50.0, 0.0, 0.0]),
        total_debt=pd.Series([1000.0, 1000.0, 0.0]),
        risk_free_rate=pd.Series([0.02, 0.02, 0.02]),
        beta=pd.Series([1.0, 1.0, 1.0]),
        benchmark_returns=pd.Series([0.08, 0.08, 0.08]),
        income_tax_expense=pd.Series([21.0, 21.0, 21.0]),
        income_before_tax=pd.Series([100.0, 100.0, 100.0]),
    )

    weighted = wacc.loc["Weighted Average Cost of Capital"]
    assert weighted.iloc[0] == pytest.approx(0.5 * 0.08 + 0.5 * 0.05 * 0.79)
    assert pd.isna(weighted.iloc[1])
    # Without debt the WACC is the cost of equity.
    assert weighted.iloc[2] == pytest.approx(0.08)


def test_unlevered_and_relevered_beta_follow_hamada():
    # Damodaran's example: a levered beta of 1.2 at a D/E of 50% and a 40% tax rate.
    unlevered = wacc_model.get_unlevered_beta(1.2, 0.5, 0.4)
    assert unlevered == pytest.approx(1.2 / 1.3)
    assert wacc_model.get_relevered_beta(unlevered, 0.5, 0.4) == pytest.approx(1.2)
    # Without debt the levered and unlevered betas are the same.
    assert wacc_model.get_unlevered_beta(1.1, 0.0, 0.25) == pytest.approx(1.1)


def test_fama_french_cost_of_equity_recovers_the_loadings():
    rng = np.random.default_rng(1)
    factors = pd.DataFrame(
        rng.normal(0, 0.04, (60, 3)), columns=["Mkt-RF", "SMB", "HML"]
    )
    excess = (
        0.001 + 1.2 * factors["Mkt-RF"] - 0.3 * factors["SMB"] + 0.5 * factors["HML"]
    )
    premiums = pd.Series({"Mkt-RF": 0.06, "SMB": 0.02, "HML": 0.03})

    result = wacc_model.get_fama_french_cost_of_equity(excess, factors, premiums, 0.04)

    assert result["Mkt-RF Beta"] == pytest.approx(1.2)
    assert result["SMB Beta"] == pytest.approx(-0.3)
    assert result["HML Beta"] == pytest.approx(0.5)
    assert result["Cost of Equity"] == pytest.approx(0.04 + 0.072 - 0.006 + 0.015)
    short = wacc_model.get_fama_french_cost_of_equity(
        excess.iloc[:10], factors, premiums, 0.04
    )
    assert np.isnan(short["Cost of Equity"])


def test_the_unlevered_beta_methods_by_hand():
    levered, debt_to_equity, tax, debt_beta, cost_of_debt = 1.2, 0.5, 0.25, 0.2, 0.06

    hamada = wacc_model.get_unlevered_beta(
        levered, debt_to_equity, tax, debt_beta=debt_beta
    )
    harris_pringle = wacc_model.get_unlevered_beta(
        levered, debt_to_equity, tax, method="harris_pringle", debt_beta=debt_beta
    )
    miles_ezzell = wacc_model.get_unlevered_beta(
        levered,
        debt_to_equity,
        tax,
        method="miles_ezzell",
        debt_beta=debt_beta,
        cost_of_debt=cost_of_debt,
    )

    # The asset beta is the value-weighted beta of equity and debt (Harris-Pringle), with the
    # debt reduced by its tax shield (Hamada) or the shield of one year (Miles-Ezzell).
    equity, debt = 1.0, 0.5
    assert harris_pringle == pytest.approx(
        (equity * levered + debt * debt_beta) / (equity + debt)
    )
    assert hamada == pytest.approx(
        (equity * levered + debt * (1 - tax) * debt_beta) / (equity + debt * (1 - tax))
    )
    shield = 1 - tax * cost_of_debt / (1 + cost_of_debt)
    assert miles_ezzell == pytest.approx(
        (equity * levered + debt * shield * debt_beta) / (equity + debt * shield)
    )
    # Hamada keeps more of the beta in the equity: the fixed debt's shields are safe.
    assert hamada > miles_ezzell > harris_pringle
    with pytest.raises(ValueError):
        wacc_model.get_unlevered_beta(
            levered, debt_to_equity, tax, method="miles_ezzell"
        )


def test_market_value_of_debt_is_the_debt_valued_as_a_coupon_bond():
    # A coupon of 50 on 1,000 for five years at 8%: 50 * 3.99271 + 1,000 / 1.08^5.
    assert wacc_model.get_market_value_of_debt(50, 1000, 0.08, 5) == pytest.approx(
        880.2186, abs=1e-4
    )
    # At a cost of debt equal to the coupon rate the debt is worth its book value.
    assert wacc_model.get_market_value_of_debt(50, 1000, 0.05, 7) == pytest.approx(1000)
    values = wacc_model.get_market_value_of_debt(
        pd.Series([50.0, 50.0]), pd.Series([1000.0, 1000.0]), pd.Series([0.08, 0.0])
    )
    assert values.iloc[0] == pytest.approx(880.2186, abs=1e-4)
    # Without a positive cost of debt the book value stays.
    assert values.iloc[1] == 1000  # noqa: PLR2004


def test_weighted_average_cost_of_capital_weighs_the_given_market_value_of_debt():
    wacc = wacc_model.get_weighted_average_cost_of_capital(
        share_price=10,
        total_shares_outstanding=100,
        interest_expense=50,
        total_debt=1000,
        risk_free_rate=0.03,
        beta=1.0,
        benchmark_returns=0.08,
        income_tax_expense=25,
        income_before_tax=100,
        market_value_debt=800,
        cost_of_debt=0.07,
    )[0]

    assert wacc["Market Value Debt"] == 800  # noqa: PLR2004
    assert wacc["Cost of Debt"] == pytest.approx(0.07)
    assert wacc["Weighted Average Cost of Capital"] == pytest.approx(
        1000 / 1800 * 0.08 + 800 / 1800 * 0.07 * 0.75
    )


def _rating_table():
    return pd.DataFrame(
        {
            "Lower": [-100000, 1.0, 3.0, 8.0],
            "Upper": [1.0, 3.0, 8.0, 100000],
            "Rating": ["C", "BB", "A", "AAA"],
            "Default Spread": [0.10, 0.03, 0.01, 0.005],
        }
    )


def test_optimal_capital_structure_follows_the_rating_of_each_debt_ratio():
    result = wacc_model.get_optimal_capital_structure(
        ebit=100,
        market_value_equity=800,
        market_value_debt=200,
        levered_beta=1.15,
        tax_rate=0.25,
        risk_free_rate=0.04,
        equity_risk_premium=0.05,
        rating_table=_rating_table(),
        debt_ratios=[0.0, 0.2, 0.5, 0.8],
    )

    unlevered = 1.15 / (1 + 0.75 * 200 / 800)
    # At 20% debt (200): AAA gives a coverage of 100 / (200 * 0.045) = 11.1, which holds.
    row = result.loc[0.2]
    assert row["Rating"] == "AAA"
    assert row["Beta"] == pytest.approx(unlevered * (1 + 0.75 * 0.25))
    assert row["Weighted Average Cost of Capital"] == pytest.approx(
        0.8 * (0.04 + row["Beta"] * 0.05) + 0.2 * 0.045 * 0.75
    )
    # At 50% debt (500): AAA gives 4.4 (A), A gives 4.0, which holds at A.
    assert result.loc[0.5, "Rating"] == "A"
    assert result.loc[0.5, "Interest Coverage Ratio"] == pytest.approx(4.0)
    assert result.loc[0.8, "Rating"] == "BB"
    # With an EBIT of 50, 80% debt falls to C, whose interest of 800 * 0.14 exceeds the EBIT,
    # so only part of it is shielded.
    weak = wacc_model.get_optimal_capital_structure(
        50, 800, 200, 1.15, 0.25, 0.04, 0.05, _rating_table(), [0.8]
    )
    assert weak.loc[0.8, "Rating"] == "C"
    assert weak.loc[0.8, "Tax Rate"] == pytest.approx(0.25 * 50 / 112)
    assert result["Optimal"].sum() == 1
    assert (
        result["Optimal"].idxmax()
        == result["Weighted Average Cost of Capital"].idxmin()
    )


def test_optimal_capital_structure_of_an_operating_loss_is_no_debt():
    result = wacc_model.get_optimal_capital_structure(
        -10, 800, 200, 1.0, 0.25, 0.04, 0.05, _rating_table()
    )

    assert result["Optimal"].idxmax() == 0
    assert (result.loc[0.1:, "Tax Rate"] == 0).all()


def test_cost_of_equity_by_capm_by_hand():
    # CAPM (Sharpe 1964; Lintner 1965): 0.03 + 1.2 * (0.08 - 0.03) = 0.09.
    cost = wacc_model.get_cost_of_equity(
        risk_free_rate=pd.Series([0.03]),
        beta=pd.Series([1.2]),
        benchmark_returns=pd.Series([0.08]),
    )

    assert cost.iloc[0] == pytest.approx(0.09)


def test_weighted_average_cost_of_capital_takes_any_input_as_a_constant():
    """One number for every company gives what the same number per company gives."""
    periods, companies = ["2020", "2021"], ["A", "B"]
    constants = {
        "share_price": 10.0,
        "total_shares_outstanding": 5.0,
        "interest_expense": 1.0,
        "total_debt": 20.0,
        "risk_free_rate": 0.02,
        "beta": 1.2,
        "benchmark_returns": 0.08,
        "income_tax_expense": 3.0,
        "income_before_tax": 12.0,
    }
    labelled = {
        name: pd.DataFrame(value, index=companies, columns=periods)
        for name, value in constants.items()
    }
    labelled["beta"] = labelled["beta"].T
    for name in ("risk_free_rate", "benchmark_returns"):
        labelled[name] = pd.Series(constants[name], index=periods)
    expected = wacc_model.get_weighted_average_cost_of_capital(**labelled).sort_index()

    for count in range(1, len(constants)):
        for names in itertools.combinations(constants, count):
            inputs = labelled | {name: constants[name] for name in names}
            if not any(
                isinstance(value, pd.DataFrame)
                for name, value in inputs.items()
                if name != "beta"
            ):
                continue
            result = wacc_model.get_weighted_average_cost_of_capital(**inputs)
            pd.testing.assert_frame_equal(
                result.sort_index(), expected, check_names=False, obj=str(names)
            )


def test_the_tax_rate_takes_a_constant_profit():
    tax = pd.Series({"A": 3.0, "B": 0.0})

    assert wacc_model.get_corporate_tax_rate(tax, 12.0).tolist() == [0.25, 0.0]
    assert wacc_model.get_corporate_tax_rate(tax, -12.0).tolist() == [0.0, 0.0]


def test_weighted_average_cost_of_capital_takes_a_beta_per_company():
    periods, companies = ["2020", "2021"], ["A", "B"]

    def table(value):
        return pd.DataFrame(value, index=companies, columns=periods)

    arguments = {
        "share_price": table(10.0),
        "total_shares_outstanding": 5.0,
        "interest_expense": pd.Series({"A": 1.0, "B": 2.0}),
        "total_debt": pd.Series({"2020": 20.0, "2021": 40.0}),
        "risk_free_rate": 0.02,
        "beta": pd.Series({"A": 1.2, "B": 0.8}),
        "benchmark_returns": 0.08,
        "income_tax_expense": 3.0,
        "income_before_tax": 12.0,
    }
    result = wacc_model.get_weighted_average_cost_of_capital(**arguments)

    assert list(result.columns) == periods
    assert result.loc[("A", "Cost of Equity")].tolist() == pytest.approx([0.092] * 2)
    assert result.loc[("B", "Cost of Equity")].tolist() == pytest.approx([0.068] * 2)
    assert result.loc[("B", "Cost of Debt")].tolist() == pytest.approx([0.1, 0.05])
    assert result.notna().all().all()


def test_weighted_average_cost_of_capital_of_one_company_with_a_beta_table():
    periods = ["2020", "2021"]
    result = wacc_model.get_weighted_average_cost_of_capital(
        share_price=pd.Series(10.0, index=periods),
        total_shares_outstanding=5.0,
        interest_expense=pd.Series(1.0, index=periods),
        total_debt=pd.Series(20.0, index=periods),
        risk_free_rate=pd.Series(0.02, index=periods),
        beta=pd.DataFrame({"A": [1.2, 1.2]}, index=periods),
        benchmark_returns=pd.Series(0.08, index=periods),
        income_tax_expense=pd.Series(3.0, index=periods),
        income_before_tax=pd.Series(12.0, index=periods),
    )

    assert result.loc[
        ("A", "Weighted Average Cost of Capital")
    ].tolist() == pytest.approx([50 / 70 * 0.092 + 20 / 70 * 0.05 * 0.75] * 2)
