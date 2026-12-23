"""Beneish Model Tests""" ""
import pandas as pd
import pytest

from financetoolkit.models.quality import beneish_model

COLUMNS = ["2020", "2021", "2022", "2023", "2024"]


def test_lag_indices_accept_a_series_and_match_the_dataframe_row():
    """A Series of one ticker gives the same index as that ticker's row of a DataFrame."""
    revenue = pd.Series([100.0, 110.0, 121.0, 115.0], index=COLUMNS[:4])
    cost_of_goods_sold = pd.Series([60.0, 66.0, 70.0, 75.0], index=COLUMNS[:4])
    frame_revenue = revenue.to_frame().T
    frame_cogs = cost_of_goods_sold.to_frame().T

    series_sgi = beneish_model.get_sales_growth_index(revenue)
    frame_sgi = beneish_model.get_sales_growth_index(frame_revenue)
    pd.testing.assert_series_equal(series_sgi, frame_sgi.iloc[0], check_names=False)
    assert series_sgi.iloc[1] == pytest.approx(1.1)

    series_gmi = beneish_model.get_gross_margin_index(revenue, cost_of_goods_sold)
    frame_gmi = beneish_model.get_gross_margin_index(frame_revenue, frame_cogs)
    pd.testing.assert_series_equal(series_gmi, frame_gmi.iloc[0], check_names=False)


def test_get_days_sales_in_receivables_index(recorder):
    recorder.capture(
        beneish_model.get_days_sales_in_receivables_index(
            net_receivables=pd.DataFrame(
                [[80, 90, 105, 130, 140]], index=["AAPL"], columns=COLUMNS
            ),
            revenue=pd.DataFrame(
                [[800, 850, 900, 950, 1000]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_gross_margin_index(recorder):
    recorder.capture(
        beneish_model.get_gross_margin_index(
            revenue=pd.DataFrame(
                [[800, 850, 900, 950, 1000]], index=["AAPL"], columns=COLUMNS
            ),
            cost_of_goods_sold=pd.DataFrame(
                [[500, 520, 560, 570, 610]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_asset_quality_index(recorder):
    recorder.capture(
        beneish_model.get_asset_quality_index(
            total_current_assets=pd.DataFrame(
                [[300, 320, 340, 360, 380]], index=["AAPL"], columns=COLUMNS
            ),
            property_plant_and_equipment=pd.DataFrame(
                [[400, 410, 420, 430, 440]], index=["AAPL"], columns=COLUMNS
            ),
            total_assets=pd.DataFrame(
                [[1000, 1100, 1200, 1300, 1400]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_sales_growth_index(recorder):
    recorder.capture(
        beneish_model.get_sales_growth_index(
            revenue=pd.DataFrame(
                [[800, 850, 900, 950, 1000]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_depreciation_index(recorder):
    recorder.capture(
        beneish_model.get_depreciation_index(
            depreciation_and_amortization=pd.DataFrame(
                [[40, 42, 41, 39, 36]], index=["AAPL"], columns=COLUMNS
            ),
            property_plant_and_equipment=pd.DataFrame(
                [[400, 410, 420, 430, 440]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_selling_general_and_administrative_expenses_index(recorder):
    recorder.capture(
        beneish_model.get_selling_general_and_administrative_expenses_index(
            selling_general_and_administrative_expenses=pd.DataFrame(
                [[90, 95, 105, 108, 120]], index=["AAPL"], columns=COLUMNS
            ),
            revenue=pd.DataFrame(
                [[800, 850, 900, 950, 1000]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_leverage_index(recorder):
    recorder.capture(
        beneish_model.get_leverage_index(
            total_current_liabilities=pd.DataFrame(
                [[200, 210, 220, 230, 240]], index=["AAPL"], columns=COLUMNS
            ),
            long_term_debt=pd.DataFrame(
                [[300, 310, 330, 350, 400]], index=["AAPL"], columns=COLUMNS
            ),
            total_assets=pd.DataFrame(
                [[1000, 1100, 1200, 1300, 1400]], index=["AAPL"], columns=COLUMNS
            ),
        )
    )


def test_get_total_accruals_to_total_assets(recorder):
    recorder.capture(
        beneish_model.get_total_accruals_to_total_assets(
            net_income=pd.Series([100, 110, 120, 130, 140]),
            cash_flow_from_operations=pd.Series([120, 115, 118, 160, 150]),
            total_assets=pd.Series([1000, 1100, 1200, 1300, 1400]),
        )
    )


def test_get_beneish_m_score(recorder):
    recorder.capture(
        beneish_model.get_beneish_m_score(
            days_sales_in_receivables_index=pd.Series([1.1, 1.05, 0.95, 1.2]),
            gross_margin_index=pd.Series([1.02, 0.98, 1.05, 1.1]),
            asset_quality_index=pd.Series([1.0, 1.1, 0.9, 1.15]),
            sales_growth_index=pd.Series([1.05, 1.1, 1.08, 1.2]),
            depreciation_index=pd.Series([1.0, 0.95, 1.05, 0.9]),
            selling_general_and_administrative_expenses_index=pd.Series(
                [1.0, 1.05, 0.98, 1.1]
            ),
            leverage_index=pd.Series([1.0, 1.02, 0.99, 1.05]),
            total_accruals_to_total_assets=pd.Series([0.02, -0.01, 0.03, 0.05]),
        )
    )


def test_get_beneish_m_score_with_unchanged_indices_and_no_accruals():
    """The eight-variable coefficients of Beneish (1999), with every index at 1 and TATA at 0.

    The sum of the coefficients on the indices is -4.84 + 0.92 + 0.528 + 0.404 + 0.892 + 0.115
    - 0.172 - 0.327 = -2.48. The coefficients match the published model as summarised on Wikipedia.
    """
    unchanged = pd.Series([1.0])
    score = beneish_model.get_beneish_m_score(
        days_sales_in_receivables_index=unchanged,
        gross_margin_index=unchanged,
        asset_quality_index=unchanged,
        sales_growth_index=unchanged,
        depreciation_index=unchanged,
        selling_general_and_administrative_expenses_index=unchanged,
        leverage_index=unchanged,
        total_accruals_to_total_assets=pd.Series([0.0]),
    )
    assert score.iloc[0] == pytest.approx(-2.48)


def test_get_beneish_five_variable_m_score_uses_the_1997_coefficients():
    import pytest  # noqa: PLC0415

    # Beneish (1997): -6.065 + 0.823 DSRI + 0.906 GMI + 0.593 AQI + 0.717 SGI + 0.107 DEPI.
    score = beneish_model.get_beneish_five_variable_m_score(
        days_sales_in_receivables_index=pd.Series([1.0, 1.465]),
        gross_margin_index=pd.Series([1.0, 1.193]),
        asset_quality_index=pd.Series([1.0, 1.254]),
        sales_growth_index=pd.Series([1.0, 1.607]),
        depreciation_index=pd.Series([1.0, 1.077]),
    )
    # All indices at 1 (nothing changed): -6.065 + 3.146 = -2.919.
    assert score[0] == pytest.approx(-2.919)
    assert score[1] == pytest.approx(
        -6.065
        + 0.823 * 1.465
        + 0.906 * 1.193
        + 0.593 * 1.254
        + 0.717 * 1.607
        + 0.107 * 1.077
    )
