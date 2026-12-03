"""Efficiency Model Tests""" ""
import numpy as np
import pandas as pd
import pytest

from financetoolkit.ratios import efficiency_model


def test_get_asset_turnover_ratio(recorder):
    recorder.capture(
        efficiency_model.get_asset_turnover_ratio(
            sales=pd.Series([100, 110, 120, 130, 80]),
            average_total_assets=pd.Series([500, 400, 300, 200, 100]),
        )
    )


def test_get_inventory_turnover_ratio(recorder):
    recorder.capture(
        efficiency_model.get_inventory_turnover_ratio(
            cost_of_goods_sold=pd.Series([130, 120, 110, 150, 100]),
            average_inventory=pd.Series([150, 140, 120, 189, 100]),
        )
    )


def test_get_days_of_inventory_outstanding(recorder):
    recorder.capture(
        efficiency_model.get_days_of_inventory_outstanding(
            average_inventory=pd.Series([130, 120, 110, 150, 100]),
            cost_of_goods_sold=pd.Series([150, 140, 120, 189, 100]),
        )
    )

    recorder.capture(
        efficiency_model.get_days_of_inventory_outstanding(
            average_inventory=pd.Series([130, 120, 110, 150, 100]),
            cost_of_goods_sold=pd.Series([150, 140, 120, 189, 100]),
            days=30,
        )
    )


def test_get_days_of_sales_outstanding(recorder):
    recorder.capture(
        efficiency_model.get_days_of_sales_outstanding(
            average_accounts_receivable=pd.Series([130, 120, 110, 150, 100]),
            net_credit_sales=pd.Series([150, 140, 120, 189, 100]),
        )
    )

    recorder.capture(
        efficiency_model.get_days_of_sales_outstanding(
            average_accounts_receivable=pd.Series([130, 120, 110, 150, 100]),
            net_credit_sales=pd.Series([150, 140, 120, 189, 100]),
            days=30,
        )
    )


def test_get_operating_cycle(recorder):
    recorder.capture(
        efficiency_model.get_operating_cycle(
            days_of_inventory=pd.Series([20, 10, 20, 10, 30]),
            days_of_sales_outstanding=pd.Series([10, 19, 17, 18, 20.5]),
        )
    )


def test_get_accounts_payables_turnover_ratio(recorder):
    recorder.capture(
        efficiency_model.get_accounts_payables_turnover_ratio(
            cost_of_goods_sold=pd.Series([150, 140, 120, 189, 100]),
            average_accounts_payable=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_days_of_accounts_payable_outstanding(recorder):
    recorder.capture(
        efficiency_model.get_days_of_accounts_payable_outstanding(
            cost_of_goods_sold=pd.Series([130, 120, 110, 150, 100]),
            average_accounts_payable=pd.Series([150, 140, 120, 189, 100]),
        )
    )

    recorder.capture(
        efficiency_model.get_days_of_accounts_payable_outstanding(
            cost_of_goods_sold=pd.Series([130, 120, 110, 156, 100]),
            average_accounts_payable=pd.Series([150, 140, 130, 189, 100]),
            days=30,
        )
    )


def test_get_cash_conversion_cycle(recorder):
    recorder.capture(
        efficiency_model.get_cash_conversion_cycle(
            days_inventory=pd.Series([20, 10, 20, 10, 30]),
            days_sales_outstanding=pd.Series([10, 19, 17, 18, 20.5]),
            days_payables_outstanding=pd.Series([8, 17, 10, 10, 20.1]),
        )
    )


def test_get_receivables_turnover(recorder):
    recorder.capture(
        efficiency_model.get_receivables_turnover(
            average_accounts_receivable=pd.Series([130, 120, 110, 150, 100]),
            net_credit_sales=pd.Series([150, 140, 120, 189, 100]),
        )
    )


def test_get_sga_to_revenue_ratio(recorder):
    recorder.capture(
        efficiency_model.get_sga_to_revenue_ratio(
            sga_expenses=pd.Series([130, 120, 110, 150, 100]),
            revenue=pd.Series([150, 140, 120, 189, 100]),
        )
    )


def test_get_fixed_asset_turnover(recorder):
    recorder.capture(
        efficiency_model.get_fixed_asset_turnover(
            net_sales=pd.Series([150, 140, 120, 189, 100]),
            average_net_fixed_assets=pd.Series([1000, 1500, 1500, 1300, 800]),
        )
    )


def test_get_operating_ratio(recorder):
    recorder.capture(
        efficiency_model.get_operating_ratio(
            operating_expenses=pd.Series([150, 140, 120, 189, 100]),
            cost_of_goods_sold=pd.Series([10, 15, 15, 13, 8]),
            revenue=pd.Series([2000, 1000, 2500, 1200, 700]),
        )
    )


def test_capex_ratios_use_the_magnitude_of_capital_expenditure():
    intensity = efficiency_model.get_capex_intensity(
        capital_expenditure=pd.Series([-10.0, -10.0]),
        revenue=pd.Series([200.0, 0.0]),
    )
    to_depreciation = efficiency_model.get_capex_to_depreciation_ratio(
        capital_expenditure=pd.Series([-30.0, -30.0]),
        depreciation_and_amortization=pd.Series([20.0, 0.0]),
    )

    assert intensity.iloc[0] == 0.05
    assert pd.isna(intensity.iloc[1])
    assert to_depreciation.iloc[0] == 1.5
    assert pd.isna(to_depreciation.iloc[1])

    # The investment beyond the depreciation, negative when below it.
    net_capital_expenditure = efficiency_model.get_net_capital_expenditure(
        capital_expenditure=pd.Series([-30.0, -10.0]),
        depreciation_and_amortization=pd.Series([20.0, 15.0]),
    )
    assert net_capital_expenditure.tolist() == [10.0, -5.0]


def test_asset_growth_and_net_operating_assets():
    asset_growth = efficiency_model.get_asset_growth(
        total_assets=pd.Series([110.0, 110.0]),
        beginning_total_assets=pd.Series([100.0, 0.0]),
    )
    net_operating_assets = efficiency_model.get_net_operating_assets(
        total_assets=pd.Series([500.0, 500.0]),
        cash_and_short_term_investments=pd.Series([50.0, 50.0]),
        short_term_debt=pd.Series([20.0, 20.0]),
        long_term_debt=pd.Series([100.0, 100.0]),
        total_equity=pd.Series([230.0, 230.0]),
        beginning_total_assets=pd.Series([400.0, -1.0]),
    )

    assert asset_growth.iloc[0] == pytest.approx(0.1)
    assert pd.isna(asset_growth.iloc[1])
    # Operating assets 450 minus operating liabilities 150 (500 - 20 - 100 - 230).
    assert net_operating_assets.iloc[0] == pytest.approx(300 / 400)
    assert pd.isna(net_operating_assets.iloc[1])


def test_capex_to_operating_cash_flow_uses_the_capex_magnitude():
    operating_cash_flow = pd.Series([89035.0, 0.0, -5.0])
    capex = pd.Series([-23886.0, -10.0, -10.0])

    result = efficiency_model.get_capex_to_operating_cash_flow_ratio(
        capex, operating_cash_flow
    )

    # Microsoft 2022, then NaN where the operating cash flow is zero or negative.
    assert result.iloc[0] == pytest.approx(0.268277, abs=1e-6)
    assert result.iloc[1:].isna().all()


def test_intangibles_to_total_assets_and_amount_per_employee():
    assert efficiency_model.get_intangibles_to_total_assets_ratio(
        78822.0, 364840.0
    ) == pytest.approx(0.216045, abs=1e-6)

    per_employee = efficiency_model.get_amount_per_employee(
        pd.Series([394328e6, 1.0]), pd.Series([164000.0, 0.0])
    )
    assert per_employee.iloc[0] == pytest.approx(394328e6 / 164000)
    assert np.isnan(per_employee.iloc[1])


def test_abnormal_capital_investment_against_the_three_years_before():
    columns = pd.period_range("2020", periods=4, freq="Y")
    capex = pd.DataFrame([[-10.0, -12.0, -14.0, -24.0]], index=["A"], columns=columns)
    revenue = pd.DataFrame([[100.0, 100.0, 100.0, 120.0]], index=["A"], columns=columns)

    result = efficiency_model.get_abnormal_capital_investment(capex, revenue)

    # 0.20 against the average of 0.10, 0.12 and 0.14.
    assert result.iloc[0, 3] == pytest.approx(0.2 / 0.12 - 1)
    assert result.iloc[0, :3].isna().all()


def test_investment_to_assets_is_the_yearly_change_over_beginning_assets():
    columns = pd.period_range("2023", periods=2, freq="Y")
    ppe = pd.DataFrame([[100.0, 130.0]], index=["A"], columns=columns)
    inventory = pd.DataFrame([[20.0, 10.0]], index=["A"], columns=columns)
    assets = pd.DataFrame([[400.0, 500.0]], index=["A"], columns=columns)

    result = efficiency_model.get_investment_to_assets(ppe, inventory, assets)

    assert result.iloc[0, 1] == pytest.approx((30 - 10) / 400)
    assert pd.isna(result.iloc[0, 0])


def test_operating_leverage_is_operating_costs_over_assets():
    result = efficiency_model.get_operating_leverage(
        pd.DataFrame({"2024": [60.0]}),
        pd.DataFrame({"2024": [20.0]}),
        pd.DataFrame({"2024": [200.0]}),
    )

    assert result.iloc[0, 0] == pytest.approx(0.4)


def test_get_inventory_investment_and_cash_turnover():
    inventory = pd.DataFrame([[100.0, 130.0]], columns=["2021", "2022"])
    total_assets = pd.DataFrame([[1000.0, 1400.0]], columns=["2021", "2022"])
    # Thomas and Zhang: (130 - 100) / ((1,000 + 1,400) / 2).
    investment = efficiency_model.get_inventory_investment(inventory, total_assets)
    assert investment.iloc[0, 1] == pytest.approx(0.025)
    assert pd.isna(investment.iloc[0, 0])

    turnover = efficiency_model.get_cash_turnover_ratio(
        pd.Series([500.0, 500.0]), pd.Series([250.0, 0.0])
    )
    assert turnover.iloc[0] == pytest.approx(2.0)
    assert pd.isna(turnover.iloc[1])


def _frame(values):
    return pd.DataFrame(values, index=["A", "B"], columns=["2021", "2022"])


def test_get_capital_allocation():
    allocation = efficiency_model.get_capital_allocation(
        capital_expenditure=_frame([[-100.0, -100.0], [-50.0, np.nan]]),
        research_and_development=_frame([[50.0, 50.0], [np.nan, 10.0]]),
        acquisitions=_frame([[-50.0, 20.0], [0.0, 0.0]]),
        change_in_working_capital=_frame([[-25.0, 30.0], [0.0, 0.0]]),
        dividends=_frame([[-25.0, -25.0], [0.0, 0.0]]),
        repurchase_of_common_stock=_frame([[-250.0, -325.0], [-50.0, 0.0]]),
    )

    # 100 + 50 + 50 + 25 + 25 + 250 = 500 in 2021; the disposals and the release of
    # working capital in 2022 count as zero, so 100 + 50 + 25 + 325 = 500.
    assert allocation.loc[("A", "Share Repurchases"), "2021"] == pytest.approx(0.5)
    assert allocation.loc[("A", "Acquisitions"), "2022"] == 0.0
    assert allocation.loc[("A", "Share Repurchases"), "2022"] == pytest.approx(0.65)
    assert allocation.loc["A"].sum().tolist() == pytest.approx([1.0, 1.0])
    # An item that is not reported counts as zero; a period without capex is NaN.
    assert allocation.loc[("B", "Capital Expenditure"), "2021"] == pytest.approx(0.5)
    assert allocation.loc["B", "2022"].isna().all()
    assert allocation.index.get_level_values(1)[:6].tolist() == [
        "Capital Expenditure",
        "Research and Development",
        "Acquisitions",
        "Working Capital",
        "Dividends",
        "Share Repurchases",
    ]

    amounts = efficiency_model.get_capital_allocation(
        capital_expenditure=_frame([[-100.0, -100.0], [-50.0, np.nan]]),
        research_and_development=_frame([[50.0, 50.0], [np.nan, 10.0]]),
        acquisitions=_frame([[-50.0, 20.0], [0.0, 0.0]]),
        change_in_working_capital=_frame([[-25.0, 30.0], [0.0, 0.0]]),
        dividends=_frame([[-25.0, -25.0], [0.0, 0.0]]),
        repurchase_of_common_stock=_frame([[-250.0, -325.0], [-50.0, 0.0]]),
        relative=False,
    )
    assert amounts.loc[("A", "Share Repurchases"), "2022"] == 325.0


def _yearly(*rows):
    return pd.DataFrame(
        list(rows),
        index=["A", "B"][: len(rows)],
        columns=pd.period_range("2019", periods=len(rows[0]), freq="Y"),
    )


def test_fixed_asset_age_per_method():
    arguments = {
        "depreciation_and_amortization": pd.Series([10.0, 0.0]),
        "property_plant_and_equipment": pd.Series([50.0, 50.0]),
        "accumulated_depreciation": pd.Series([30.0, 30.0]),
        "gross_property_plant_and_equipment": pd.Series([80.0, 80.0]),
    }

    for method, expected in [
        ("depreciation_rate", 0.2),
        ("average_age", 3.0),
        ("useful_life", 8.0),
        ("remaining_life", 5.0),
    ]:
        result = efficiency_model.get_fixed_asset_age(**arguments, method=method)
        assert result.iloc[0] == pytest.approx(expected)
        assert np.isnan(result.iloc[1]) or method == "depreciation_rate"


def test_net_long_term_asset_turnover():
    assert efficiency_model.get_net_long_term_asset_turnover(
        pd.Series([300.0, 300.0]), pd.Series([150.0, -10.0])
    ).iloc[0] == pytest.approx(2.0)


def test_fundamental_signals_against_the_average_of_two_years():
    revenue = _yearly([100.0, 100.0, 120.0, 132.0])
    inventory = _yearly([10.0, 10.0, 15.0, 15.0])
    signals = efficiency_model.get_fundamental_signals(
        inventory=inventory,
        receivables=inventory,
        revenue=revenue,
        gross_profit=_yearly([40.0, 40.0, 44.0, 48.0]),
        selling_general_and_administrative_expenses=_yearly([20.0, 20.0, 20.0, 22.0]),
        effective_tax_rate=_yearly([0.30, 0.20, 0.25, 0.15]),
        earnings_per_share=_yearly([1.0, 1.0, 1.0, 2.0]),
        share_price=_yearly([10.0, 10.0, 10.0, 20.0]),
    )

    # 2021: expected revenue (100 + 100) / 2 = 100, so %Δrevenue = 20%; %Δinventory = 50%.
    assert signals.loc[("A", "Inventory"), "2021"] == pytest.approx(0.3)
    assert signals.loc[("A", "Gross Margin"), "2021"] == pytest.approx(0.2 - 0.1)
    assert signals.loc[("A", "Selling and Administrative"), "2021"] == pytest.approx(
        -0.2
    )
    # 2022: expected revenue (100 + 120) / 2 = 110, so %Δrevenue = 20%; expected
    # inventory 12.5, so %Δinventory = 20%.
    assert signals.loc[("A", "Inventory"), "2022"] == pytest.approx(0.0)
    # 2022: mean ETR of 2019-2021 = 0.25, minus 0.15, times ΔEPS 1 over price 10.
    assert signals.loc[("A", "Effective Tax Rate"), "2022"] == pytest.approx(0.01)
    assert np.isnan(signals.loc[("A", "Effective Tax Rate"), "2021"])
    # One year back: the expectation is that year.
    assert signals.loc[("A", "Inventory"), "2020"] == pytest.approx(0.0)


def test_research_and_development_capital_and_surprise():
    research = _yearly([10.0, 10.0, 10.0, 10.0, 10.0, 12.0])
    total_assets = _yearly([100.0] * 6)

    capital = efficiency_model.get_research_and_development_capital(
        research, total_assets
    )
    # 12 + 0.8 * 10 + 0.6 * 10 + 0.4 * 10 + 0.2 * 10 = 32.
    assert capital.iloc[0, -1] == pytest.approx(0.32)
    assert capital.iloc[0, :4].isna().all()

    surprise = efficiency_model.get_research_and_development_surprise(
        research, _yearly([100.0] * 6), total_assets
    )
    # R&D grew 20% and stays 12% of sales and assets; flat R&D is no surprise.
    assert surprise.iloc[0].tolist()[1:] == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert np.isnan(surprise.iloc[0, 0])
