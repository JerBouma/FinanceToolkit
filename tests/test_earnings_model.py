"""Tests for the earnings surprise and the share price reaction to it."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Toolkit, earnings_model, toolkit_controller


def announcements(dates, eps, estimates):
    return pd.DataFrame(
        {
            "EPS": eps,
            "Estimated EPS": estimates,
            "Revenue": [110.0] * len(dates),
            "Estimated Revenue": [100.0] * len(dates),
        },
        index=pd.DatetimeIndex(dates),
    )


def business_day_prices(start, values):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_the_surprises_are_fractions_of_the_absolute_estimate():
    earnings = announcements(["2024-01-10", "2024-04-10"], [1.1, -0.5], [1.0, -1.0])
    prices = business_day_prices("2024-01-01", np.linspace(100, 120, 100))

    result = earnings_model.get_earnings_surprise(earnings, prices)

    # A loss smaller than the expected loss is a positive surprise.
    assert result["EPS Surprise"].tolist() == pytest.approx([0.1, 0.5])
    assert result["Revenue Surprise"].tolist() == pytest.approx([0.1, 0.1])


def test_the_reaction_covers_the_day_before_to_the_day_after():
    # Wednesday 2024-01-10 is day 0: the reaction runs from Monday's close (before day -1,
    # Tuesday) to Thursday's close (day +1).
    prices = business_day_prices("2024-01-01", [100.0 + day for day in range(20)])
    benchmark = business_day_prices("2024-01-01", [50.0] * 20)
    earnings = announcements(["2024-01-10"], [1.1], [1.0])

    result = earnings_model.get_earnings_surprise(earnings, prices, benchmark)

    monday, thursday = prices.loc["2024-01-08"], prices.loc["2024-01-11"]
    assert result["Reaction"].iloc[0] == pytest.approx(thursday / monday - 1)
    assert result["Benchmark Reaction"].iloc[0] == 0
    assert result["Abnormal Reaction"].iloc[0] == pytest.approx(thursday / monday - 1)


def test_an_announcement_on_a_weekend_reacts_from_the_next_trading_day():
    prices = business_day_prices("2024-01-01", [100.0 + day**2 for day in range(20)])
    saturday = announcements(["2024-01-13"], [1.1], [1.0])
    monday = announcements(["2024-01-15"], [1.1], [1.0])

    assert (
        earnings_model.get_earnings_surprise(saturday, prices)["Reaction"].iloc[0]
        == earnings_model.get_earnings_surprise(monday, prices)["Reaction"].iloc[0]
    )


def test_an_announcement_without_enough_prices_around_it_has_no_reaction():
    prices = business_day_prices("2024-01-01", [100.0 + day for day in range(10)])
    earnings = announcements(["2024-01-01", "2024-01-12"], [1.1, 1.1], [1.0, 1.0])

    result = earnings_model.get_earnings_surprise(earnings, prices)

    assert result["Reaction"].isna().all()


def test_the_sue_is_scaled_by_the_earlier_surprises_only():
    dates = pd.date_range("2020-01-15", periods=6, freq="QS").shift(14, freq="D")
    differences = [0.1, -0.1, 0.2, 0.0, 0.3, 0.5]
    earnings = announcements(dates, [1.0 + d for d in differences], [1.0] * 6)
    prices = business_day_prices("2019-12-01", np.linspace(100, 150, 600))

    result = earnings_model.get_earnings_surprise(earnings, prices, sue_window=4)

    assert result["SUE"].iloc[:4].isna().all()
    assert result["SUE"].iloc[4] == pytest.approx(0.3 / np.std(differences[:4], ddof=1))
    assert result["SUE"].iloc[5] == pytest.approx(
        0.5 / np.std(differences[1:5], ddof=1)
    )


def test_announcements_that_are_not_reported_yet_are_left_out():
    earnings = announcements(["2024-01-10", "2024-04-10"], [1.1, np.nan], [1.0, 1.2])
    prices = business_day_prices("2024-01-01", np.linspace(100, 120, 100))

    result = earnings_model.get_earnings_surprise(earnings, prices)

    assert result.index.tolist() == [pd.Timestamp("2024-01-10")]


def test_the_toolkit_scales_the_sue_with_reports_before_its_start_date(
    monkeypatch, known_fmp_plan
):
    dates = pd.bdate_range("2023-01-02", "2024-12-31")
    columns = pd.MultiIndex.from_product(
        [["Adj Close", "Volume"], ["AAPL", "Benchmark"]]
    )
    historical = pd.DataFrame(1.0, index=dates, columns=columns)
    historical[("Adj Close", "AAPL")] = np.linspace(100, 200, len(dates))
    historical.index = historical.index.to_period("D")

    report_dates = pd.date_range("2022-02-01", periods=12, freq="QS").shift(
        14, freq="D"
    )
    calendar = announcements(
        report_dates,
        np.linspace(1.0, 2.0, 12) + [0.1, -0.1] * 6,
        np.linspace(1.0, 2.0, 12),
    )
    requested = []

    def fake_calendar(tickers, start_date=None, **kwargs):
        requested.append(start_date)
        return pd.concat({"AAPL": calendar}), []

    monkeypatch.setattr(toolkit_controller, "_get_earnings_calendar", fake_calendar)
    toolkit = Toolkit(
        tickers=["AAPL"],
        api_key="KEY",
        historical=historical,
        start_date="2024-01-01",
        end_date="2024-12-31",
        convert_currency=False,
        sleep_timer=False,
    )
    # A risk-free rate up front keeps the test offline: otherwise the Toolkit downloads the
    # Treasury rates, whose parallel yfinance requests can lock yfinance's SQLite cache.
    toolkit._daily_risk_free_rate = pd.Series(0.0, index=historical.index)
    monkeypatch.setattr(
        toolkit,
        "_get_listing_currencies",
        lambda as_listed=False: pd.Series({"AAPL": "USD"}),  # noqa: ARG005
    )

    result = toolkit.get_earnings_surprise(sue_window=4)

    assert requested == [None]
    assert result.index.min() >= pd.Timestamp("2024-01-01")
    assert result["SUE"].notna().all()
    assert result["Reaction"].notna().all()


def test_the_surprise_streak_counts_beats_and_misses_in_a_row():
    differences = pd.Series([0.1, 0.2, 0.05, -0.1, -0.3, 0.0, np.nan, 0.2, 0.1])

    streak = earnings_model.get_surprise_streak(differences)

    assert streak.iloc[:6].tolist() == [1, 2, 3, -1, -2, 0]
    assert np.isnan(streak.iloc[6])
    assert streak.iloc[7:].tolist() == [1, 2]


def test_the_analyst_optimism_and_forecast_error_are_scaled_by_the_price_before():
    earnings = announcements(["2024-01-10", "2024-04-10"], [1.1, 0.8], [1.0, 1.0])
    prices = business_day_prices("2024-01-01", np.linspace(100, 120, 100))

    result = earnings_model.get_earnings_surprise(earnings, prices)

    # 2024-01-10 is the eighth business day; the close before it is the seventh price.
    price = prices.iloc[6]
    assert result["Analyst Optimism"].iloc[0] == pytest.approx(-0.1 / price)
    assert result["Forecast Error"].iloc[0] == pytest.approx(0.1 / price)
    assert result["Analyst Optimism"].iloc[1] > 0
    assert result["Surprise Streak"].tolist() == [1, -1]


def test_the_forecast_error_divides_by_the_close_as_traded():
    earnings = announcements(["2024-01-10"], [1.1], [1.0])
    closes = business_day_prices("2024-01-01", [50.0] * 100)
    # Later dividends lower the adjusted close of the same day.
    adjusted = closes * 0.5

    result = earnings_model.get_earnings_surprise(
        earnings, adjusted, close_prices=closes
    )

    assert result["Forecast Error"].iloc[0] == pytest.approx(0.1 / 50.0)
    assert result["Analyst Optimism"].iloc[0] == pytest.approx(-0.1 / 50.0)


def test_the_toolkit_divides_the_eps_by_the_close_in_its_currency_and_unit(
    monkeypatch, known_fmp_plan
):
    dates = pd.bdate_range("2024-01-01", "2024-03-29")
    tickers = ["MO", "BARC.L", "AZN.L"]
    columns = pd.MultiIndex.from_product(
        [["Close", "Adj Close", "Volume"], [*tickers, "Benchmark"]]
    )
    historical = pd.DataFrame(1.0, index=dates, columns=columns)
    # A close of 50 dollars (25 adjusted for later dividends) and of 300 and 11,000 pence.
    for ticker, close in {"MO": 50.0, "BARC.L": 300.0, "AZN.L": 11000.0}.items():
        historical[("Close", ticker)] = close
        historical[("Adj Close", ticker)] = close / 2
    historical.index = historical.index.to_period("D")

    calendar = announcements(["2024-02-15"], [1.1], [1.0])

    def fake_calendar(tickers, **kwargs):  # noqa: ARG001
        return pd.concat({ticker: calendar for ticker in tickers}), []

    monkeypatch.setattr(toolkit_controller, "_get_earnings_calendar", fake_calendar)
    toolkit = Toolkit(
        tickers=tickers,
        api_key="KEY",
        historical=historical,
        start_date="2024-01-01",
        end_date="2024-03-29",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.Series(0.0, index=historical.index)
    monkeypatch.setattr(
        toolkit,
        "_get_listing_currencies",
        lambda as_listed=False: pd.Series(  # noqa: ARG005
            {"MO": "USD", "BARC.L": "GBp", "AZN.L": "GBp"}
        ),
    )
    # Barclays reports in pounds and AstraZeneca in dollars, at 0.8 pounds to the dollar.
    monkeypatch.setattr(toolkit, "get_exchange_rates", lambda: None)
    toolkit._statement_currencies = pd.Series(
        {"MO": "USDUSD=X", "BARC.L": "GBPGBp=X", "AZN.L": "USDGBp=X"}
    )
    toolkit._daily_exchange_rate_data = pd.DataFrame(
        {("Adj Close", "GBPGBp=X"): 1.0, ("Adj Close", "USDGBp=X"): 0.8},
        index=pd.period_range("2023-12-01", "2024-03-29", freq="D"),
    )

    result = toolkit.get_earnings_surprise(rounding=10)

    # The traded close, in dollars for Altria, pounds for Barclays and dollars for AstraZeneca.
    assert result.loc["MO", "Forecast Error"].iloc[0] == pytest.approx(0.1 / 50.0)
    assert result.loc["BARC.L", "Forecast Error"].iloc[0] == pytest.approx(0.1 / 3.0)
    assert result.loc["AZN.L", "Forecast Error"].iloc[0] == pytest.approx(
        0.1 / (110.0 / 0.8)
    )


@pytest.mark.parametrize(
    ("quarterly", "periods", "ends", "days"),
    [
        # The third quarter of 2023 in pounds, the fourth in dollars, each announced after it.
        (
            True,
            ["2023Q3", "2023Q4"],
            ["2023-09-30", "2023-12-31"],
            ["2023-11-10", "2024-02-15"],
        ),
        # The year 2023 in pounds and 2024 in dollars: the fourth quarter of 2023, announced in
        # February, belongs to 2023 and the first of 2024, announced in May, to 2024.
        (
            False,
            ["2023", "2024"],
            ["2023-12-31", "2024-12-31"],
            ["2024-02-15", "2024-05-10"],
        ),
    ],
)
def test_each_announcement_takes_the_currency_its_period_was_reported_in(
    monkeypatch, known_fmp_plan, quarterly, periods, ends, days
):
    dates = pd.bdate_range("2023-10-02", "2024-06-28")
    columns = pd.MultiIndex.from_product(
        [["Close", "Adj Close", "Volume"], ["SWITCH.L", "Benchmark"]]
    )
    historical = pd.DataFrame(1.0, index=dates, columns=columns)
    historical[("Close", "SWITCH.L")] = 300.0
    historical[("Adj Close", "SWITCH.L")] = 300.0
    historical.index = historical.index.to_period("D")

    calendar = announcements(days, [1.1, 1.1], [1.0, 1.0])
    monkeypatch.setattr(
        toolkit_controller,
        "_get_earnings_calendar",
        lambda tickers, **kwargs: (pd.concat({"SWITCH.L": calendar}), []),
    )
    toolkit = Toolkit(
        tickers=["SWITCH.L"],
        api_key="KEY",
        historical=historical,
        start_date="2023-10-02",
        end_date="2024-06-28",
        sleep_timer=False,
    )
    toolkit._quarterly = quarterly
    toolkit._daily_risk_free_rate = pd.Series(0.0, index=historical.index)
    monkeypatch.setattr(
        toolkit,
        "_get_listing_currencies",
        lambda as_listed=False: pd.Series({"SWITCH.L": "GBp"}),  # noqa: ARG005
    )
    monkeypatch.setattr(toolkit, "get_exchange_rates", lambda: None)
    periods = pd.PeriodIndex(periods, freq="Q" if quarterly else "Y")
    toolkit._statement_currencies = pd.Series({"SWITCH.L": "USDGBp=X"})
    toolkit._statement_currencies.attrs["pairs"] = pd.DataFrame(
        [["GBPGBp=X", "USDGBp=X"]], index=["SWITCH.L"], columns=periods
    )
    monkeypatch.setattr(
        toolkit,
        "_get_period_end_dates",
        lambda statement=None: pd.DataFrame(  # noqa: ARG005
            [pd.to_datetime(ends)],
            index=["SWITCH.L"],
            columns=periods,
        ),
    )
    toolkit._daily_exchange_rate_data = pd.DataFrame(
        {("Adj Close", "GBPGBp=X"): 1.0, ("Adj Close", "USDGBp=X"): 0.8},
        index=pd.period_range("2023-09-01", "2024-06-28", freq="D"),
    )

    result = toolkit.get_earnings_surprise(rounding=10)

    # The first announcement reports a period in pounds, the second one in dollars.
    # A single ticker comes back without the ticker level.
    assert result["Forecast Error"].tolist() == pytest.approx(
        [0.1 / 3.0, 0.1 / (3.0 / 0.8)]
    )
