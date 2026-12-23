"""Growth Model Tests""" ""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.profitability import growth_model


@pytest.mark.parametrize(
    "source_dates, trading_dates",
    [
        (
            ["2024-03-31", "2024-06-30"],
            ["2024-03-28", "2024-04-01", "2024-06-28", "2024-07-01"],
        ),
        (
            ["2024-03-29", "2024-06-27"],
            ["2024-03-28", "2024-04-01", "2024-06-26", "2024-07-01"],
        ),
    ],
)
def test_daily_pvgo_retains_source_dates_outside_the_price_index(
    source_dates, trading_dates
):
    columns = pd.PeriodIndex(source_dates, freq="D")
    index = pd.PeriodIndex(trading_dates, freq="D", name="Date")
    earnings = pd.DataFrame([[2.0, 3.0], [4.0, 5.0]], ["A", "B"], columns)
    costs = pd.DataFrame([[0.1, 0.1], [0.2, 0.2]], ["A", "B"], columns)
    prices = pd.DataFrame(
        {"A": [50.0, 51.0, 52.0, 53.0], "B": [40.0, 41.0, 42.0, 43.0]},
        index=index,
    )

    result = growth_model.get_present_value_of_growth_opportunities(
        costs, earnings, prices, calculate_daily=True
    )

    expected = pd.DataFrame(
        {"A": [float("nan"), 31.0, 32.0, 23.0], "B": [float("nan"), 21.0, 22.0, 18.0]},
        index=index,
    )
    pd.testing.assert_frame_equal(result, expected)


def test_daily_pvgo_does_not_use_future_earnings():
    columns = pd.PeriodIndex(["2024-03-31", "2024-06-30"], freq="D")
    costs = pd.DataFrame([[0.1, 0.1]], ["A"], columns)
    earnings = pd.DataFrame([[2.0, 3.0]], ["A"], columns)
    prices = pd.DataFrame(
        {"A": [51.0, 52.0, 53.0]},
        index=pd.PeriodIndex(["2024-04-01", "2024-06-28", "2024-07-01"], freq="D"),
    )
    original = growth_model.get_present_value_of_growth_opportunities(
        costs, earnings, prices, calculate_daily=True
    )
    earnings.iloc[0, 1] = 100.0
    changed = growth_model.get_present_value_of_growth_opportunities(
        costs, earnings, prices, calculate_daily=True
    )

    pd.testing.assert_frame_equal(original.iloc[:2], changed.iloc[:2])
    assert original.iloc[0, 0] == pytest.approx(31.0)
    assert changed.iloc[-1, 0] == pytest.approx(-947.0)


def test_daily_pvgo_keeps_the_single_series_dataframe_layout():
    dates = pd.PeriodIndex(["2024-03-29", "2024-04-01"], freq="D")
    result = growth_model.get_present_value_of_growth_opportunities(
        pd.Series([0.1], index=dates[:1]),
        pd.Series([2.0], index=dates[:1]),
        pd.DataFrame([50.0, 51.0], index=dates),
        calculate_daily=True,
    )

    pd.testing.assert_frame_equal(result, pd.DataFrame([30.0, 31.0], index=dates))


def test_daily_pvgo_keeps_existing_forward_fill_of_missing_values():
    sources = pd.PeriodIndex(["2024-03-29", "2024-04-02"], freq="D")
    dates = pd.PeriodIndex(["2024-03-29", "2024-04-01", "2024-04-02"], freq="D")
    result = growth_model.get_present_value_of_growth_opportunities(
        pd.DataFrame([[0.1, 0.1]], ["A"], sources),
        pd.DataFrame([[2.0, float("nan")]], ["A"], sources),
        pd.DataFrame({"A": [50.0, 51.0, 52.0]}, index=dates),
        calculate_daily=True,
    )

    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"A": [30.0, 31.0, 32.0]}, index=dates)
    )


def test_get_present_value_of_growth_opportunities(recorder):
    recorder.capture(
        growth_model.get_present_value_of_growth_opportunities(
            cost_of_equity=pd.Series([0.30, 0.05, 0.10]),
            earnings_per_share=pd.Series([0.10, 0.02, 0.03]),
            close_prices=pd.Series([1, 2, 3]),
        )
    )


def test_get_sustainable_growth_rate(recorder):
    recorder.capture(
        growth_model.get_sustainable_growth_rate(
            return_on_equity=pd.Series([0.15, 0.18, 0.12, 0.2]),
            retention_ratio=pd.Series([0.6, 0.55, 0.7, 0.5]),
        )
    )


def test_get_internal_growth_rate(recorder):
    recorder.capture(
        growth_model.get_internal_growth_rate(
            return_on_assets=pd.Series([0.08, 0.09, 0.07, 0.1]),
            retention_ratio=pd.Series([0.6, 0.55, 0.7, 0.5]),
        )
    )


def test_get_return_decomposition(recorder):
    periods = pd.period_range("2022", periods=3, freq="Y")
    recorder.capture(
        growth_model.get_return_decomposition(
            close_prices=pd.DataFrame(
                [[100.0, 150.0, 120.0], [10.0, 12.0, 9.0]], ["A", "B"], periods
            ),
            earnings_per_share=pd.DataFrame(
                [[5.0, 6.0, 8.0], [1.0, -0.5, 0.5]], ["A", "B"], periods
            ),
            dividends_per_share=pd.DataFrame(
                [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], ["A", "B"], periods
            ),
        )
    )


def test_the_return_is_the_earnings_growth_times_the_multiple_change():
    periods = pd.period_range("2022", periods=2, freq="Y")
    decomposition = growth_model.get_return_decomposition(
        close_prices=pd.DataFrame([[100.0, 150.0]], ["A"], periods),
        earnings_per_share=pd.DataFrame([[5.0, 6.0]], ["A"], periods),
        dividends_per_share=pd.DataFrame([[1.0, 3.0]], ["A"], periods),
    )["2023"]

    # EPS 5 -> 6 (+20%) and P/E 20 -> 25 (+25%) give the price 100 -> 150 (+50%).
    assert decomposition["A", "EPS Growth"] == pytest.approx(0.2)
    assert decomposition["A", "P/E Change"] == pytest.approx(0.25)
    assert decomposition["A", "Price Return"] == pytest.approx(0.5)
    # The dividend paid in the window, 3, on the starting price of 100.
    assert decomposition["A", "Dividend Return"] == pytest.approx(0.03)
    assert decomposition["A", "Total Return"] == pytest.approx(0.53)

    logarithmic = growth_model.get_return_decomposition(
        close_prices=pd.DataFrame([[100.0, 150.0]], ["A"], periods),
        earnings_per_share=pd.DataFrame([[5.0, 6.0]], ["A"], periods),
        dividends_per_share=pd.DataFrame([[1.0, 3.0]], ["A"], periods),
        logarithmic=True,
    )["2023"]["A"]
    assert logarithmic["EPS Growth"] + logarithmic["P/E Change"] + logarithmic[
        "Dividend Return"
    ] == pytest.approx(logarithmic["Total Return"])


def test_a_loss_leaves_the_return_unsplit():
    periods = pd.period_range("2022", periods=2, freq="Y")
    decomposition = growth_model.get_return_decomposition(
        close_prices=pd.DataFrame([[10.0, 12.0]], ["B"], periods),
        earnings_per_share=pd.DataFrame([[-1.0, 0.5]], ["B"], periods),
        dividends_per_share=pd.DataFrame([[0.0, 0.0]], ["B"], periods),
    )["2023"]["B"]

    assert decomposition["Price Return"] == pytest.approx(0.2)
    assert pd.isna(decomposition["EPS Growth"])
    assert pd.isna(decomposition["P/E Change"])


def test_daily_pvgo_applies_the_earnings_from_the_fiscal_period_end():
    columns = pd.PeriodIndex(["2023", "2024"], freq="Y")
    costs = pd.DataFrame([[0.1, 0.1]], ["A"], columns)
    earnings = pd.DataFrame([[2.0, 3.0]], ["A"], columns)
    days = pd.PeriodIndex(
        ["2024-01-02", "2024-06-28", "2024-07-01", "2025-07-01"], freq="D"
    )
    prices = pd.DataFrame({"A": [50.0, 51.0, 52.0, 53.0]}, index=days)
    # A fiscal year that ends on 30 June: the year labelled 2024 ends on 30 June 2024.
    ends = pd.DataFrame(
        [[pd.Timestamp("2023-06-30"), pd.Timestamp("2024-06-30")]], ["A"], columns
    )

    result = growth_model.get_present_value_of_growth_opportunities(
        costs, earnings, prices, calculate_daily=True, period_end_dates=ends
    )

    # Until 30 June 2024 the 2023 earnings (2 / 0.1), from 1 July 2024 the 2024 ones (30).
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"A": [30.0, 31.0, 22.0, 23.0]}, index=days)
    )


def test_damodaran_reinvestment_and_fundamental_growth():
    reinvestment_rate = growth_model.get_reinvestment_rate(
        net_capital_expenditure=pd.Series([30.0, 10.0]),
        change_in_working_capital=pd.Series([10.0, 5.0]),
        net_operating_profit_after_taxes=pd.Series([100.0, -20.0]),
    )
    assert reinvestment_rate[0] == pytest.approx(0.4)
    # A loss has no reinvestment rate.
    assert pd.isna(reinvestment_rate[1])
    assert growth_model.get_fundamental_growth_rate(
        reinvestment_rate[0], 0.15
    ) == pytest.approx(0.06)
    ratio = growth_model.get_sales_to_capital_ratio(
        revenue=pd.Series([500.0, 500.0]), invested_capital=pd.Series([250.0, -10.0])
    )
    assert ratio[0] == pytest.approx(2.0)
    assert pd.isna(ratio[1])


def test_get_rule_of_40():
    assert growth_model.get_rule_of_40(0.3, 0.12) == pytest.approx(0.42)


def test_get_magic_number_by_hand():
    # Revenue from 100 to 110, 105, 100 and 95 in a quarter, times four.
    new_revenue = pd.Series([40.0, 20.0, 0.0, -20.0, 40.0])
    expenses = pd.Series([50.0, 50.0, 50.0, 50.0, 0.0])

    magic_number = growth_model.get_magic_number(new_revenue, expenses)
    assert magic_number[:4].tolist() == pytest.approx([0.8, 0.4, 0.0, -0.4])
    # Without expenses there is nothing to divide by: NaN and not infinite.
    assert np.isnan(magic_number[4])


def test_get_selling_and_marketing_payback_period_by_hand():
    new_revenue = pd.Series([40.0, 0.0, -20.0, 40.0, 40.0, -20.0])
    gross_margin = pd.Series([0.8, 0.8, 0.8, -0.1, 0.8, -0.1])
    expenses = pd.Series([50.0, 50.0, 50.0, 50.0, 0.0, 50.0])

    payback_period = growth_model.get_selling_and_marketing_payback_period(
        new_revenue, gross_margin, expenses
    )
    # 50 is earned back by a gross profit of 40 * 0.8 = 32 a year, in 18.75 months.
    assert payback_period[0] == pytest.approx(18.75)
    # Flat or shrinking revenue, a negative margin (also with shrinking revenue, where the two
    # signs cancel) and no expenses have no payback.
    assert payback_period[1:].isna().all()


def test_get_calculated_billings_as_companies_report_them():
    # In thousands of dollars, from the Form 10-K of Smartsheet (fiscal 2024, 2023 and 2022) and
    # Anaplan (fiscal 2022 and 2021), which publish the calculated billings with their inputs.
    revenue = pd.Series([958338, 766915, 550832, 592176, 447755])
    deferred_revenue = pd.Series([570455, 459729, 334662, 382153, 295543])
    beginning = pd.Series([459729, 334662, 223997, 295543, 220208])

    billings = growth_model.get_calculated_billings(
        revenue, deferred_revenue, beginning
    )
    assert billings.tolist() == [1069064, 891982, 661497, 678786, 523090]


def test_the_analyst_growth_forecast_by_hand():
    years = pd.period_range("2022", "2028", freq="Y")
    reported = pd.Series([2.0, 2.2, 2.5, np.nan, np.nan, np.nan, np.nan], index=years)
    estimated = pd.Series([2.0, 2.2, 2.5, 3.0, 3.3, 3.9, np.nan], index=years)

    result = growth_model.get_analyst_growth_forecast(reported, estimated)

    assert result["Last Reported Period"] == "2024"
    assert result["Furthest Period"] == "2027"
    assert result["Short-Term Growth"] == pytest.approx(3.0 / 2.5 - 1)
    assert result["Long-Term Growth"] == pytest.approx((3.9 / 3.0) ** 0.5 - 1)
    assert result["Growth Disparity"] == pytest.approx(
        result["Long-Term Growth"] - result["Short-Term Growth"]
    )
    # A loss in the reported year has no short-term growth.
    loss = growth_model.get_analyst_growth_forecast(
        reported.replace(2.5, -1.0), estimated
    )
    assert np.isnan(loss["Short-Term Growth"])
    assert loss["Long-Term Growth"] == pytest.approx(result["Long-Term Growth"])
    # Without estimates after the last reported year everything is NaN.
    assert np.isnan(
        growth_model.get_analyst_growth_forecast(reported, estimated.iloc[:3])[
            "Long-Term Growth"
        ]
    )


def test_the_return_decomposition_leaves_a_missing_year_empty():
    # 2021 is not reported, so 2022 has no previous year, and two years back from 2022 is 2020.
    columns = pd.PeriodIndex(["2019", "2020", "2022"], freq="Y")
    prices = pd.DataFrame([[10.0, 11.0, 14.0]], index=["A"], columns=columns)
    earnings = pd.DataFrame([[1.0, 1.1, 1.3]], index=["A"], columns=columns)
    dividends = pd.DataFrame([[0.1, 0.2, 0.3]], index=["A"], columns=columns)

    one_year = growth_model.get_return_decomposition(prices, earnings, dividends)
    two_years = growth_model.get_return_decomposition(
        prices, earnings, dividends, lag=2
    )

    assert one_year["2022"].isna().all()
    assert one_year.loc[("A", "Price Return"), "2020"] == pytest.approx(0.1)
    assert two_years.loc[("A", "Price Return"), "2022"] == pytest.approx(14 / 11 - 1)
    # The dividends of the missing year are not known, so neither is the total return.
    assert pd.isna(two_years.loc[("A", "Total Return"), "2022"])
