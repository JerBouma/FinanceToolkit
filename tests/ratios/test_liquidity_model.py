"""Liquidity Model Tests""" ""
import pandas as pd

from financetoolkit.ratios import liquidity_model


def test_get_current_ratio(recorder):
    recorder.capture(
        liquidity_model.get_current_ratio(
            current_assets=pd.Series([100, 110, 120, 130, 80]),
            current_liabilities=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_quick_ratio(recorder):
    recorder.capture(
        liquidity_model.get_quick_ratio(
            cash_and_equivalents=pd.Series([100, 110, 120, 130, 80]),
            accounts_receivable=pd.Series([30, 20, 30, 20, 40]),
            marketable_securities=pd.Series([30, 10, 30, 20, 40]),
            current_liabilities=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_cash_ratio(recorder):
    recorder.capture(
        liquidity_model.get_cash_ratio(
            cash_and_equivalents=pd.Series([100, 110, 120, 130, 80]),
            marketable_securities=pd.Series([30, 20, 30, 20, 40]),
            current_liabilities=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_working_capital(recorder):
    recorder.capture(
        liquidity_model.get_working_capital(
            current_assets=pd.Series([100, 110, 120, 130, 80]),
            current_liabilities=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_operating_cash_flow_ratio(recorder):
    recorder.capture(
        liquidity_model.get_operating_cash_flow_ratio(
            operating_cash_flow=pd.Series([100, 110, 120, 130, 80]),
            current_liabilities=pd.Series([130, 120, 110, 150, 100]),
        )
    )


def test_get_operating_cash_flow_sales_ratio(recorder):
    recorder.capture(
        liquidity_model.get_operating_cash_flow_sales_ratio(
            operating_cash_flow=pd.Series([100, 110, 120, 130, 80]),
            revenue=pd.Series([200, 150, 150, 130, 100]),
        )
    )


def test_get_short_term_coverage_ratio(recorder):
    recorder.capture(
        liquidity_model.get_short_term_coverage_ratio(
            operating_cash_flow=pd.Series([400, 300, 350, 200, 150]),
            short_term_debt=pd.Series([60, 135, 70, 147, 100]),
        )
    )


def test_cash_to_assets_and_asset_liquidity():
    assert (
        liquidity_model.get_cash_to_assets_ratio(
            pd.Series([20.0, 5.0]), pd.Series([100.0, 0.0])
        ).tolist()[0]
        == 0.2
    )

    args = {
        "cash_and_short_term_investments": pd.Series([100.0]),
        "receivables": pd.Series([200.0]),
        "inventory": pd.Series([100.0]),
        "property_plant_and_equipment": pd.Series([400.0]),
        "total_current_assets": pd.Series([450.0]),
        "goodwill_and_intangible_assets": pd.Series([150.0]),
        "total_assets": pd.Series([1000.0]),
        "scale": pd.Series([1000.0]),
    }
    # Berger, Ofek and Swary: 100 + 0.715 * 200 + 0.547 * 100 + 0.535 * 400 = 511.7.
    assert abs(liquidity_model.get_asset_liquidity(**args).iloc[0] - 0.5117) < 1e-12
    # Gopalan, Kadan and Pevzner: 100 + 0.75 * 350 + 0.5 * (1000 - 450 - 150) = 562.5.
    assert (
        abs(
            liquidity_model.get_asset_liquidity(**args, method="liquidity").iloc[0]
            - 0.5625
        )
        < 1e-12
    )


def test_simple_liquidity_ratios_hand_computed():
    # Hard-coded from the textbook definitions (Gitman, Principles of Managerial Finance), not from the code:
    # cash 100, marketable securities 30, receivables 20, current liabilities 200, current assets 400,
    # operating cash flow 60, revenue 300, short-term debt 20, daily operating expenses 2.
    cash, securities, receivables = (
        pd.Series([100.0]),
        pd.Series([30.0]),
        pd.Series([20.0]),
    )
    liabilities, assets = pd.Series([200.0]), pd.Series([400.0])
    cash_flow, revenue, short_debt, daily = (
        pd.Series([60.0]),
        pd.Series([300.0]),
        pd.Series([20.0]),
        pd.Series([2.0]),
    )
    assert liquidity_model.get_current_ratio(assets, liabilities).iloc[0] == 2.0
    assert (
        liquidity_model.get_quick_ratio(
            cash, securities, receivables, liabilities
        ).iloc[0]
        == 0.75
    )
    assert liquidity_model.get_cash_ratio(cash, securities, liabilities).iloc[0] == 0.65
    assert (
        liquidity_model.get_defensive_interval_ratio(
            cash, securities, receivables, daily
        ).iloc[0]
        == 75.0
    )
    assert liquidity_model.get_working_capital(assets, liabilities).iloc[0] == 200.0
    assert (
        liquidity_model.get_operating_cash_flow_ratio(cash_flow, liabilities).iloc[0]
        == 0.3
    )
    assert (
        liquidity_model.get_operating_cash_flow_sales_ratio(cash_flow, revenue).iloc[0]
        == 0.2
    )
    assert (
        liquidity_model.get_short_term_coverage_ratio(cash_flow, short_debt).iloc[0]
        == 3.0
    )


def test_an_unknown_asset_liquidity_method_is_an_invalid_argument():
    import pytest

    from financetoolkit.utilities.error_model import InvalidArgumentError

    args = {
        name: pd.Series([100.0])
        for name in (
            "cash_and_short_term_investments",
            "receivables",
            "inventory",
            "property_plant_and_equipment",
            "total_current_assets",
            "goodwill_and_intangible_assets",
            "total_assets",
            "scale",
        )
    }

    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        liquidity_model.get_asset_liquidity(**args, method="liquidty")
