"""Profitability Model Tests""" ""
import pandas as pd
import pytest

from financetoolkit.ratios import profitability_model


def test_get_gross_margin(recorder):
    recorder.capture(
        profitability_model.get_gross_margin(
            revenue=pd.Series([100, 110, 120, 130, 80]),
            cost_of_goods_sold=pd.Series([30, 40, 60, 60, 20]),
        )
    )


def test_get_operating_margin(recorder):
    recorder.capture(
        profitability_model.get_operating_margin(
            operating_income=pd.Series([80, 60, 70, 80, 90]),
            revenue=pd.Series([100, 110, 120, 130, 80]),
        )
    )


def test_get_net_profit_margin(recorder):
    recorder.capture(
        profitability_model.get_net_profit_margin(
            net_income=pd.Series([60, 50, 40, 30, 50]),
            revenue=pd.Series([100, 110, 120, 130, 80]),
        )
    )


def test_get_income_before_tax_profit_margin(recorder):
    recorder.capture(
        profitability_model.get_income_before_tax_profit_margin(
            income_before_tax=pd.Series([60, 50, 40, 30, 50]),
            revenue=pd.Series([200, 150, 130, 100, 90]),
        )
    )


def test_get_effective_tax_rate(recorder):
    recorder.capture(
        profitability_model.get_effective_tax_rate(
            income_tax_expense=pd.Series([80, 40, 40, 30, 20]),
            income_before_tax=pd.Series([200, 150, 130, 100, 90]),
        )
    )


def test_get_return_on_assets(recorder):
    recorder.capture(
        profitability_model.get_return_on_assets(
            net_income=pd.Series([80, 40, 40, 30, 20]),
            average_total_assets=pd.Series([200, 300, 400, 500, 450]),
        )
    )


def test_get_return_on_equity(recorder):
    recorder.capture(
        profitability_model.get_return_on_equity(
            net_income=pd.Series([80, 40, 40, 30, 20]),
            average_total_equity=pd.Series([130, 200, 210, 200, 150]),
        )
    )


def test_get_return_on_invested_capital(recorder):
    recorder.capture(
        profitability_model.get_return_on_invested_capital(
            operating_income=pd.Series([100, 60, 50, 40, -20]),
            income_tax_expense=pd.Series([20, 10, 5, 4, -2]),
            income_before_tax=pd.Series([90, 50, 45, 38, -25]),
            average_total_equity=pd.Series([130, 200, 210, 200, 150]),
            average_total_debt=pd.Series([130, 200, 210, 200, 150]),
        )
    )


def test_get_income_quality_ratio(recorder):
    recorder.capture(
        profitability_model.get_income_quality_ratio(
            cash_flow_from_operating_activities=pd.Series([130, 200, 210, 200, 150]),
            net_income=pd.Series([80, 40, 40, 30, 20]),
        )
    )


def test_get_return_on_tangible_assets(recorder):
    recorder.capture(
        profitability_model.get_return_on_tangible_assets(
            net_income=pd.Series([80, 40, 40, 30, 20]),
            average_total_assets=pd.Series([200, 300, 400, 500, 450]),
            average_goodwill_and_intangible_assets=pd.Series([20, 20, 21, 20, 15]),
        )
    )


def test_get_return_on_capital_employed(recorder):
    recorder.capture(
        profitability_model.get_return_on_capital_employed(
            operating_income=pd.Series([105, 70, 81, 60, 40]),
            total_assets=pd.Series([200, 300, 400, 500, 450]),
            total_current_liabilities=pd.Series([130, 200, 210, 200, 150]),
        )
    )


def test_get_free_cash_flow_operating_cash_flow_ratio(recorder):
    recorder.capture(
        profitability_model.get_free_cash_flow_operating_cash_flow_ratio(
            free_cash_flow=pd.Series([80, 40, 40, 30, 20]),
            operating_cash_flow=pd.Series([200, 100, 200, 150, 50]),
        )
    )


def test_get_tax_burden_ratio(recorder):
    recorder.capture(
        profitability_model.get_tax_burden_ratio(
            net_income=pd.Series([80, 40, 40, 30, 20]),
            income_before_tax=pd.Series([200, 100, 50, 150, 50]),
        )
    )


def test_get_return_on_invested_capital_uses_nopat():
    # NOPAT = EBIT x (1 - tax / EBT); a pre-tax loss gets a tax rate of 0 (no tax credit).
    result = profitability_model.get_return_on_invested_capital(
        operating_income=pd.Series([100.0, -20.0]),
        income_tax_expense=pd.Series([25.0, -5.0]),
        income_before_tax=pd.Series([100.0, -25.0]),
        average_total_equity=pd.Series([300.0, 300.0]),
        average_total_debt=pd.Series([200.0, 200.0]),
    )

    assert result.iloc[0] == 100 * 0.75 / 500
    assert result.iloc[1] == -20 / 500


def test_get_return_on_tangible_assets_does_not_deduct_liabilities():
    result = profitability_model.get_return_on_tangible_assets(
        net_income=pd.Series([30.0]),
        average_total_assets=pd.Series([500.0]),
        average_goodwill_and_intangible_assets=pd.Series([200.0]),
    )

    assert result.iloc[0] == 0.1


def test_get_return_on_capital_employed_uses_ebit():
    result = profitability_model.get_return_on_capital_employed(
        operating_income=pd.Series([60.0]),
        total_assets=pd.Series([500.0]),
        total_current_liabilities=pd.Series([200.0]),
    )

    assert result.iloc[0] == 0.2


def test_return_on_invested_capital_keeps_a_missing_tax_expense_missing():
    result = profitability_model.get_return_on_invested_capital(
        operating_income=pd.Series([100.0, 100.0, 100.0]),
        income_tax_expense=pd.Series([float("nan"), 20.0, 5.0]),
        income_before_tax=pd.Series([80.0, -10.0, 80.0]),
        average_total_equity=pd.Series([500.0, 500.0, 500.0]),
        average_total_debt=pd.Series([500.0, 500.0, 500.0]),
    )

    # A missing tax expense is no tax-free year, while a pre-tax loss sets the rate to 0.
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 0.1
    assert result.iloc[2] == pytest.approx(100 * (1 - 5 / 80) / 1000)


def test_operating_profitability_uses_fama_french_book_equity():
    result = profitability_model.get_operating_profitability(
        revenue=pd.Series([100.0, 100.0]),
        cost_of_goods_sold=pd.Series([40.0, 40.0]),
        selling_general_and_administrative_expenses=pd.Series([20.0, 20.0]),
        research_and_development_expenses=pd.Series([5.0, 5.0]),
        interest_expense=pd.Series([5.0, 5.0]),
        total_shareholder_equity=pd.Series([180.0, 10.0]),
        deferred_tax_liabilities=pd.Series([30.0, 0.0]),
        preferred_stock=pd.Series([10.0, 20.0]),
    )

    # Book equity is 180 + 30 - 10 = 200; a book equity of zero or less has no value.
    assert result.iloc[0] == pytest.approx(30 / 200)
    assert pd.isna(result.iloc[1])


def test_cash_based_operating_profitability_removes_working_capital_accruals():
    result = profitability_model.get_cash_based_operating_profitability(
        revenue=pd.Series([100.0]),
        cost_of_goods_sold=pd.Series([40.0]),
        selling_general_and_administrative_expenses=pd.Series([20.0]),
        change_in_receivables=pd.Series([5.0]),
        change_in_inventory=pd.Series([3.0]),
        change_in_prepaids=pd.Series([1.0]),
        change_in_deferred_revenue=pd.Series([2.0]),
        change_in_accounts_payable=pd.Series([4.0]),
        change_in_accrued_expenses=pd.Series([1.0]),
        beginning_total_assets=pd.Series([200.0]),
    )

    assert result.iloc[0] == pytest.approx((40 - 5 - 3 - 1 + 2 + 4 + 1) / 200)


def test_gross_profitability_and_croic():
    assert profitability_model.get_gross_profitability(
        revenue=pd.Series([100.0]),
        cost_of_goods_sold=pd.Series([60.0]),
        total_assets=pd.Series([200.0]),
    ).iloc[0] == pytest.approx(0.2)
    assert profitability_model.get_cash_return_on_invested_capital(
        free_cash_flow=pd.Series([30.0]),
        average_total_equity=pd.Series([100.0]),
        average_total_debt=pd.Series([50.0]),
    ).iloc[0] == pytest.approx(0.2)


def test_free_cash_flow_conversion_ratios_need_a_positive_base():
    conversion = profitability_model.get_free_cash_flow_conversion(
        free_cash_flow=pd.Series([90.0, 50.0, 50.0]),
        net_income=pd.Series([100.0, 0.0, -20.0]),
    )
    to_ebitda = profitability_model.get_free_cash_flow_to_ebitda_ratio(
        free_cash_flow=pd.Series([60.0, 60.0]),
        operating_income=pd.Series([80.0, -30.0]),
        depreciation_and_amortization=pd.Series([20.0, 10.0]),
    )

    assert conversion.iloc[0] == pytest.approx(0.9)
    assert conversion.iloc[1:].isna().all()
    assert to_ebitda.iloc[0] == pytest.approx(0.6)
    assert pd.isna(to_ebitda.iloc[1])


def test_percent_accruals_scales_by_the_absolute_net_income():
    result = profitability_model.get_percent_accruals(
        net_income=pd.Series([100.0, -50.0, 0.0]),
        operating_cash_flow=pd.Series([130.0, -80.0, 10.0]),
    )

    assert result.iloc[0] == pytest.approx(-0.3)
    # With a loss, accruals that make the loss smaller than the cash flow are positive.
    assert result.iloc[1] == pytest.approx(0.6)
    assert pd.isna(result.iloc[2])


def test_nissim_penman_components():
    debt = pd.Series([100.0, 50.0])
    preferred = pd.Series([10.0, 0.0])
    cash = pd.Series([30.0, 80.0])
    investments = pd.Series([20.0, 40.0])

    # Net financial assets give negative obligations.
    pd.testing.assert_series_equal(
        profitability_model.get_net_financial_obligations(
            debt, preferred, cash, investments
        ),
        pd.Series([60.0, -70.0]),
    )

    # The net interest is taxed at the bounded effective rate, untaxed for a pre-tax loss.
    pd.testing.assert_series_equal(
        profitability_model.get_net_financial_expense(
            interest_expense=pd.Series([10.0, 10.0, 10.0]),
            interest_income=pd.Series([2.0, 2.0, 12.0]),
            income_tax_expense=pd.Series([25.0, 5.0, 30.0]),
            income_before_tax=pd.Series([100.0, -50.0, 100.0]),
        ),
        pd.Series([6.0, 8.0, -1.4]),
    )

    rnoa = profitability_model.get_return_on_net_operating_assets(
        net_income=pd.Series([20.0]),
        net_financial_expense=pd.Series([4.0]),
        average_net_financial_obligations=pd.Series([80.0]),
        average_common_equity=pd.Series([120.0]),
    )
    assert rnoa.iloc[0] == pytest.approx(24 / 200)
    assert profitability_model.get_net_borrowing_cost(
        pd.Series([4.0]), pd.Series([80.0])
    ).iloc[0] == pytest.approx(0.05)
    assert profitability_model.get_financial_leverage(
        pd.Series([80.0]), pd.Series([120.0])
    ).iloc[0] == pytest.approx(80 / 120)


def test_operating_return_on_assets_and_continuing_operations_margin():
    # Apple 2022: 119,437 / ((351,002 + 352,755) / 2).
    assert profitability_model.get_operating_return_on_assets(
        119437.0, (351002.0 + 352755.0) / 2
    ) == pytest.approx(0.339427, abs=1e-6)
    assert profitability_model.get_continuing_operations_profit_margin(
        99803.0, 394328.0
    ) == pytest.approx(0.253096, abs=1e-6)


def test_get_cash_return_on_equity():
    assert profitability_model.get_cash_return_on_equity(
        pd.Series([300.0]), pd.Series([1200.0])
    ).iloc[0] == pytest.approx(0.25)


def test_tax_to_book_income_ratio():
    result = profitability_model.get_tax_to_book_income_ratio(
        pd.Series([25.0, 25.0]),
        pd.Series([4.0, 4.0]),
        pd.Series([80.0, -10.0]),
    )
    # (25 - 4) / 0.21 = 100 taxable income against 80 book income.
    assert result.iloc[0] == pytest.approx(1.25)
    assert pd.isna(result.iloc[1])


def test_tax_expense_surprise():
    assert profitability_model.get_tax_expense_surprise(
        pd.Series([30.0]), pd.Series([20.0]), pd.Series([500.0])
    ).iloc[0] == pytest.approx(0.02)


def test_dirty_surplus():
    # Equity 100 grows to 130 with net income 40, dividends 10 paid, 5 shares issued
    # net: clean surplus explains 35, so 5 bypassed the income statement.
    assert profitability_model.get_dirty_surplus(
        pd.Series([30.0]),
        pd.Series([40.0]),
        pd.Series([-10.0]),
        pd.Series([5.0]),
        pd.Series([100.0]),
    ).iloc[0] == pytest.approx(-0.05)


def test_research_and_development_adjusted_operating_profitability():
    # (100 - 40 - 20) / 200, with the SG&A reported without the R&D.
    assert profitability_model.get_research_and_development_adjusted_operating_profitability(
        pd.Series([100.0]), pd.Series([40.0]), pd.Series([20.0]), pd.Series([200.0])
    ).iloc[
        0
    ] == pytest.approx(
        0.2
    )


def test_get_pre_tax_cost_of_borrowing():
    interest = pd.DataFrame([[40.0, 30.0]], index=["A"])
    debt = pd.DataFrame([[1000.0, 0.0]], index=["A"])

    rate = profitability_model.get_pre_tax_cost_of_borrowing(interest, debt)

    assert rate.iloc[0, 0] == pytest.approx(0.04)
    assert pd.isna(rate.iloc[0, 1])
