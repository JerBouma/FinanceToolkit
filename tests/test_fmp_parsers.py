"""Offline tests of how the FMP responses of the company datasets are parsed."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import fmp_model


def _answer(monkeypatch, response):
    """Answer every FMP request with the given response, raw or as a DataFrame."""

    def fake(
        url, sleep_timer=False, raw=False, user_subscription="Free"
    ):  # noqa: ARG001
        return response if raw else pd.DataFrame(response)

    monkeypatch.setattr(fmp_model, "get_financial_data", fake)


def test_annual_esg_scores_take_the_latest_disclosure_of_a_year(monkeypatch):
    _answer(
        monkeypatch,
        [
            # Not in date order, as a response can be.
            {"date": "2023-11-01", "environmentalScore": 60, "socialScore": 50,
             "governanceScore": 70, "ESGScore": 60},
            {"date": "2023-02-01", "environmentalScore": 57, "socialScore": 48,
             "governanceScore": 66, "ESGScore": 57},
            {"date": "2022-11-01", "environmentalScore": 55, "socialScore": 47,
             "governanceScore": 65, "ESGScore": 55},
        ],
    )  # fmt: skip

    scores, no_data = fmp_model.get_esg_scores("AAPL", api_key="KEY")

    assert no_data == []
    environmental = scores[("Environmental Score", "AAPL")]
    assert environmental[pd.Period("2023", freq="Y")] == 60
    assert environmental[pd.Period("2022", freq="Y")] == 55


def test_revenue_segments_keep_their_names_and_missing_periods(monkeypatch):
    _answer(
        monkeypatch,
        [
            {"date": "2024-09-28", "data": {"iPhone": 201.0, "Services": 96.0}},
            {"date": "2023-09-30", "data": {"iPhone": 200.0, "services": 85.0}},
            {"date": "2020-09-26", "data": {"iPhone": 137.0, "iPod": 1.0}},
        ],
    )

    segments, no_data = fmp_model.get_revenue_segmentation(
        "AAPL", method="product", api_key="KEY"
    )

    assert no_data == []
    segments = segments.loc["AAPL"]
    # "iPhone" is not turned into "Iphone", and "services" is the same segment as "Services".
    assert set(segments.index) == {"iPhone", "Services", "iPod"}
    assert segments.loc["Services", pd.Period("2023", freq="Y")] == 85.0
    # A period without the segment is missing, not zero.
    assert np.isnan(segments.loc["iPod", pd.Period("2024", freq="Y")])
    assert segments.loc["iPod", pd.Period("2020", freq="Y")] == 1.0


def test_revenue_segments_are_labelled_like_the_statements(monkeypatch):
    # Johnson & Johnson's 52/53-week years as FMP dates its breakdowns, a day or two before
    # the statements (3 January 2021, 2 January 2022, 1 January 2023).
    _answer(
        monkeypatch,
        [
            {"date": "2022-12-31", "data": {"Pharmaceutical": 94.9}},
            {"date": "2022-01-02", "data": {"Pharmaceutical": 93.8}},
            {"date": "2021-01-02", "data": {"Pharmaceutical": 82.6}},
        ],
    )

    segments, _ = fmp_model.get_revenue_segmentation(
        "JNJ", method="product", api_key="KEY"
    )

    # Every fiscal year keeps its own year, as in the income statement.
    assert segments.loc[("JNJ", "Pharmaceutical")].to_dict() == {
        pd.Period("2020", freq="Y"): 82.6,
        pd.Period("2021", freq="Y"): 93.8,
        pd.Period("2022", freq="Y"): 94.9,
    }

    # A fiscal year ending in January is labelled with the year before, and that is recorded
    # for the note on fiscal years, as for the statements.
    _answer(
        monkeypatch,
        [
            {"date": "2025-01-26", "data": {"Data Center": 115.2}},
            {"date": "2024-01-28", "data": {"Data Center": 47.5}},
        ],
    )
    adjustments: dict = {}
    segments, _ = fmp_model.get_revenue_segmentation(
        "NVDA", method="product", api_key="KEY", fiscal_year_adjustments=adjustments
    )

    assert list(segments.columns) == [
        pd.Period("2023", freq="Y"),
        pd.Period("2024", freq="Y"),
    ]
    assert {"fiscal_year": 2025, "calendar_year": 2024} in adjustments["NVDA"]

    # A fiscal quarter is labelled with the calendar quarter holding most of it.
    _answer(monkeypatch, [{"date": "2025-04-27", "data": {"Data Center": 39.1}}])
    segments, _ = fmp_model.get_revenue_segmentation(
        "NVDA", method="product", api_key="KEY", quarter=True
    )

    assert list(segments.columns) == [pd.Period("2025Q1", freq="Q")]


def test_revenue_segments_of_a_period_ending_after_the_end_date_are_left_out(
    monkeypatch,
):
    _answer(
        monkeypatch,
        [
            {"date": "2025-09-27", "data": {"iPhone": 209.6}},
            {"date": "2024-09-28", "data": {"iPhone": 201.2}},
        ],
    )

    # Apple's fiscal 2025 ends on 27 September 2025, so it is not known on 15 January 2025.
    segments, _ = fmp_model.get_revenue_segmentation(
        "AAPL", method="product", api_key="KEY", end_date="2025-01-15"
    )

    assert list(segments.columns) == [pd.Period("2024", freq="Y")]


def test_geographic_segments_keep_the_meaning_of_their_regions(monkeypatch):
    _answer(
        monkeypatch,
        [
            {
                "date": "2024-09-28",
                "data": {
                    "Greater China Segment": 66.9,
                    "Rest of Asia Pacific Segment": 30.7,
                    "Japan Segment": 25.1,
                },
            },
        ],
    )

    segments, _ = fmp_model.get_revenue_segmentation(
        "AAPL", method="geographic", api_key="KEY"
    )

    # Greater China includes Hong Kong and Taiwan, the rest of Asia Pacific leaves out Greater
    # China and Japan, so neither becomes a wider or narrower region.
    assert set(segments.loc["AAPL"].index) == {
        "Greater China",
        "Rest of Asia Pacific",
        "Japan",
    }


def test_an_unknown_segmentation_method_names_the_valid_ones():
    with pytest.raises(ValueError, match="'geographic' or 'product'"):
        fmp_model.get_revenue_segmentation("AAPL", method="income", api_key="KEY")


@pytest.mark.parametrize("actual_dates", [True, False])
def test_the_earnings_calendar_returns_dates_or_quarters(monkeypatch, actual_dates):
    _answer(
        monkeypatch,
        [
            {"date": "2024-05-02", "epsActual": 1.53, "epsEstimated": 1.5,
             "revenueActual": 90.8e9, "revenueEstimated": 90.3e9, "lastUpdated": "2024-05-03"},
            {"date": "2024-02-01", "epsActual": 2.18, "epsEstimated": 2.1,
             "revenueActual": 119.6e9, "revenueEstimated": 117.9e9, "lastUpdated": "2024-02-02"},
        ],
    )  # fmt: skip

    calendar, no_data = fmp_model.get_earnings_calendar(
        "AAPL", api_key="KEY", actual_dates=actual_dates
    )

    assert no_data == []
    dates = calendar.loc["AAPL"].index
    if actual_dates:
        assert list(dates) == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-05-02")]
    else:
        assert list(dates) == [pd.Period("2024Q1"), pd.Period("2024Q2")]
    assert calendar.loc["AAPL", "EPS"].tolist() == [2.18, 1.53]


def test_the_dividend_yield_is_a_decimal(monkeypatch):
    _answer(
        monkeypatch,
        [
            {"date": "2024-08-12", "adjDividend": 0.25, "dividend": 0.25, "yield": 0.44,
             "recordDate": "2024-08-12", "paymentDate": "2024-08-15",
             "declarationDate": "2024-08-01"},
            {"date": "2024-05-10", "adjDividend": 0.25, "dividend": 0.25, "yield": 0.52,
             "recordDate": "2024-05-13", "paymentDate": "2024-05-16",
             "declarationDate": "2024-05-02"},
        ],
    )  # fmt: skip

    calendar, no_data = fmp_model.get_dividend_calendar("AAPL", api_key="KEY")

    assert no_data == []
    assert calendar.loc["AAPL", "Yield"].tolist() == pytest.approx([0.0052, 0.0044])
    assert list(calendar.loc["AAPL"].index) == [
        pd.Period("2024-05-10", freq="D"),
        pd.Period("2024-08-12", freq="D"),
    ]


def test_analyst_estimates_count_the_analysts_and_stay_unrounded(monkeypatch):
    estimate = {
        "symbol": "AAPL",
        "revenueLow": 1.0e11, "revenueHigh": 1.2e11, "revenueAvg": 1.1e11,
        "ebitdaLow": 3.0e10, "ebitdaHigh": 3.5e10, "ebitdaAvg": 3.2e10,
        "ebitLow": 2.0e10, "ebitHigh": 2.5e10, "ebitAvg": 2.2e10,
        "netIncomeLow": 1.5e10, "netIncomeHigh": 1.9e10, "netIncomeAvg": 1.7e10,
        "sgaExpenseLow": 1.0e10, "sgaExpenseHigh": 1.1e10, "sgaExpenseAvg": 1.05e10,
        "epsAvg": 6.987654, "epsHigh": 7.2, "epsLow": 6.7,
        "numAnalystsRevenue": 30, "numAnalystsEps": 26,
    }  # fmt: skip
    _answer(monkeypatch, [{**estimate, "date": "2025-09-27"}])

    estimates, no_data = fmp_model.get_analyst_estimates(
        "AAPL", api_key="KEY", rounding=None
    )

    assert no_data == []
    period = pd.Period("2025", freq="Y")
    assert estimates.loc[("AAPL", "Number of Analysts Revenue"), period] == 30
    assert estimates.loc[("AAPL", "Number of Analysts EPS"), period] == 26
    assert estimates.loc[("AAPL", "Estimated EPS Average"), period] == 6.987654


def test_analyst_estimates_are_labelled_like_the_statements(monkeypatch):
    estimate = {
        "symbol": "NVDA",
        "epsAvg": 9.29,
        "numAnalystsRevenue": 41,
        "numAnalystsEps": 33,
    }
    _answer(monkeypatch, [{**estimate, "date": "2027-01-31"}])

    estimates, _ = fmp_model.get_analyst_estimates("NVDA", api_key="KEY")

    # A fiscal year ending in January is mostly the previous calendar year, as in the statements.
    assert list(estimates.columns) == [pd.Period("2026", freq="Y")]


def test_statements_of_a_52_53_week_year_keep_every_quarter(monkeypatch):
    # Home Depot's quarters end a few days into the month after the one they stand for.
    dates = ["2020-11-01", "2020-08-02", "2020-05-03", "2020-02-02"]
    _answer(
        monkeypatch,
        [
            {"symbol": "HD", "date": date, "revenue": 1.0 + index}
            for index, date in enumerate(dates)
        ],
    )

    statement = fmp_model.get_financial_statement(
        "HD", statement="income", api_key="KEY", quarter=True
    )

    assert [str(period) for period in statement.columns] == [
        "2020Q3",
        "2020Q2",
        "2020Q1",
        "2019Q4",
    ]
    # The Period End Date keeps the day the period actually ended.
    assert statement.loc["periodEndDate"].tolist() == dates


def test_the_calendars_keep_the_scheduled_dates_when_the_window_reaches_today(
    monkeypatch,
):
    upcoming = (pd.Timestamp.today() + pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    _answer(
        monkeypatch,
        [
            {"date": upcoming, "epsActual": None, "epsEstimated": 2.47,
             "revenueActual": None, "revenueEstimated": 108.7e9, "lastUpdated": today},
            {"date": "2026-08-26", "epsActual": 2.22, "epsEstimated": 2.09,
             "revenueActual": 96.2e9, "revenueEstimated": 92.3e9, "lastUpdated": today},
        ],
    )  # fmt: skip

    # The Toolkit's end date defaults to today; the next release comes after it.
    calendar, _ = fmp_model.get_earnings_calendar(
        "NVDA", api_key="KEY", start_date="2026-08-01", end_date=today
    )
    assert calendar.loc["NVDA"].index[-1] == pd.Timestamp(upcoming)
    assert np.isnan(calendar.loc["NVDA", "EPS"].iloc[-1])

    # A window that ends in the past stays cut off at its end date.
    calendar, _ = fmp_model.get_earnings_calendar(
        "NVDA", api_key="KEY", start_date="2026-08-01", end_date="2026-09-30"
    )
    assert list(calendar.loc["NVDA"].index) == [pd.Timestamp("2026-08-26")]


def test_the_commitment_of_traders_has_net_positions_and_decimal_shares(monkeypatch):
    # The gold report of 17 November 2026; the spread positions are not part of the net.
    _answer(
        monkeypatch,
        [
            {
                "date": "2026-11-17",
                "name": "Gold (GC)",
                "openInterestAll": 407834,
                "noncommPositionsLongAll": 210051,
                "noncommPositionsShortAll": 43919,
                "noncommPositionsSpreadAll": 73515,
                "commPositionsLongAll": 77005,
                "commPositionsShortAll": 270755,
                "nonreptPositionsLongAll": 47263,
                "nonreptPositionsShortAll": 19645,
                "pctOfOiNoncommLongAll": 51.5,
            }
        ],
    )

    report, no_data = fmp_model.get_commitment_of_traders(
        "GC", api_key="key", start_date="2026-11-01", end_date="2026-11-30"
    )
    gold = report.xs("GC", axis=1, level=1).iloc[-1]

    assert no_data == []
    assert gold["Non-Commercial Net"] == 166132  # noqa: PLR2004
    assert gold["Commercial Net"] == -193750  # noqa: PLR2004
    assert gold["Non-Reportable Net"] == 27618  # noqa: PLR2004
    # Every long contract has a short side.
    assert (
        gold[["Non-Commercial Net", "Commercial Net", "Non-Reportable Net"]].sum() == 0
    )
    assert gold["% OI Non-Commercial Long"] == pytest.approx(0.515)
    assert gold["% OI Non-Commercial Net"] == pytest.approx(166132 / 407834)
    assert (
        list(report.xs("GC", axis=1, level=1).columns).index("Non-Commercial Net")
        == list(report.xs("GC", axis=1, level=1).columns).index("Non-Reportable Short")
        + 1
    )


def test_statements_of_quarters_of_different_lengths_keep_every_quarter(
    monkeypatch, caplog
):
    # Kroger's 16, 12, 12 and 12-week quarters, counted back from the quarter reported as the
    # fourth of its fiscal year: the month rule alone puts the November and January quarters
    # both in 2024Q4 and leaves out one of them.
    quarters = [
        ("2025-05-24", "Q1"),
        ("2025-02-01", "Q4"),
        ("2024-11-09", "Q3"),
        ("2024-08-17", "Q2"),
        ("2024-05-25", "Q1"),
    ]
    _answer(
        monkeypatch,
        [
            {"symbol": "KR", "date": date, "period": period, "revenue": 1.0 + index}
            for index, (date, period) in enumerate(quarters)
        ],
    )

    statement = fmp_model.get_financial_statement(
        "KR", statement="income", api_key="KEY", quarter=True
    )

    assert [str(period) for period in statement.columns] == [
        "2025Q1",
        "2024Q4",
        "2024Q3",
        "2024Q2",
        "2024Q1",
    ]
    assert statement.loc["revenue"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert "in one calendar period" not in caplog.text


def test_a_window_without_a_payment_has_zero_dividends_not_missing(monkeypatch):
    """A window with no ex-dividend date reads 0 on each day, as a window with one does.

    The dividend history covers the whole listing, so only the payments in the window are
    matched to its days; the days without one are 0 (AAPL paid on 2024-02-09 in 0.24 per
    share, the window of 2024-01-02 to 2024-01-10 has none).
    """
    prices = [
        {
            "date": f"2024-01-{day:02d}",
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.5,
            "volume": 100,
        }
        for day in (2, 3, 4, 5, 8, 9, 10)
    ]
    adjusted = [
        {
            "date": row["date"],
            "adjClose": 10.5,
            "adjOpen": 10.0,
            "adjHigh": 11.0,
            "adjLow": 9.0,
            "volume": 100,
        }
        for row in prices
    ]
    dividends = [
        {"date": "2024-02-09", "adjDividend": 0.24, "dividend": 0.24},
        {"date": "2023-11-10", "adjDividend": 0.24, "dividend": 0.24},
    ]

    def fake(
        url, sleep_timer=False, raw=False, user_subscription="Free"
    ):  # noqa: ARG001
        if "dividend-adjusted" in url:
            return adjusted
        if "/dividends" in url:
            return dividends
        return prices

    monkeypatch.setattr(fmp_model, "get_financial_data", fake)

    data = fmp_model.get_historical_data(
        "AAPL",
        api_key="KEY",
        start="2024-01-02",
        end="2024-01-10",
        user_subscription="Starter",
        sleep_timer=False,
    )

    assert data["Dividends"].notna().all()
    assert (data["Dividends"] == 0).all()


def test_the_historical_statistics_name_the_ipo_date_as_first_trade_date(monkeypatch):
    profile = pd.DataFrame(
        {"AAPL": ["AAPL", "NASDAQ", "USD", "1980-12-12"]},
        index=["Symbol", "Exchange", "Currency", "IPO Date"],
    )
    monkeypatch.setattr(fmp_model, "get_profile", lambda **kwargs: (profile, []))

    statistics = fmp_model.get_historical_statistics("AAPL", api_key="KEY")

    assert statistics["First Trade Date"] == "1980-12-12"
    assert "IPO Date" not in statistics.index


def test_a_free_plan_window_before_its_dividends_has_unknown_dividends_not_zero(
    monkeypatch,
):
    """The Free plan returns only its latest payments, so a window before them is unknown.

    With no Yahoo Finance history either, the days before the first payment FMP returns are
    not known to be without a dividend, so they stay missing (the five payments start in
    March 2023, the window is in January 2023).
    """
    prices = [
        {
            "date": f"2023-01-{day:02d}",
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.5,
            "volume": 100,
        }
        for day in (3, 4, 5, 6, 9, 10, 11, 12)
    ]
    adjusted = [
        {
            "date": row["date"],
            "adjClose": 10.5,
            "adjOpen": 10.0,
            "adjHigh": 11.0,
            "adjLow": 9.0,
            "volume": 100,
        }
        for row in prices
    ]
    dividends = [
        {"date": f"2023-{month:02d}-15", "adjDividend": 0.24, "dividend": 0.24}
        for month in (3, 6, 9, 12)
    ] + [{"date": "2024-03-15", "adjDividend": 0.24, "dividend": 0.24}]

    def fake(
        url, sleep_timer=False, raw=False, user_subscription="Free"
    ):  # noqa: ARG001
        if "dividend-adjusted" in url:
            return adjusted
        if "/dividends" in url:
            return dividends
        return prices

    monkeypatch.setattr(fmp_model, "get_financial_data", fake)
    monkeypatch.setattr(
        fmp_model.yfinance_model,
        "get_dividends",
        lambda ticker, **kwargs: pd.Series(dtype=float),
    )

    data = fmp_model.get_historical_data(
        "AAPL",
        api_key="KEY",
        start="2023-01-03",
        end="2023-01-12",
        user_subscription="Free",
        sleep_timer=False,
    )

    assert data["Dividends"].isna().all()
