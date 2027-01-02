# ruff: noqa

"""Helpers Tests"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from financetoolkit import helpers
from financetoolkit.mcp_server.registry.diagnostics_model import (
    MISSING_DATA_PATTERN,
    qualifies_answer,
)
from financetoolkit.utilities import error_model


def test_enrich_historical_data_basic():
    """Test basic enrichment of historical data."""
    data = pd.DataFrame(
        {"Adj Close": [100, 110, 121, 133]},
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )

    result = helpers.enrich_historical_data(data)

    # Check new columns
    assert "Return" in result.columns
    assert "Cumulative Return" in result.columns

    # Volatility lives in the Risk module now (risk_model.get_volatility).
    assert "Volatility" not in result.columns

    # Check return calculation
    assert pd.isna(result["Return"].iloc[0])
    assert abs(result["Return"].iloc[1] - 0.1) < 0.01


def test_enrich_historical_data_with_date_range():
    """Test enrichment with start and end dates."""
    data = pd.DataFrame(
        {"Adj Close": [100, 110, 121, 133, 146]},
        index=pd.date_range("2020-01-01", periods=5, freq="D"),
    )

    result = helpers.enrich_historical_data(data, start="2020-01-02", end="2020-01-04")

    # Should still have all rows but calculations based on subset
    assert len(result) == 5
    assert "Return" in result.columns


def test_enrich_historical_data_custom_return_column():
    """Test enrichment with custom return column."""
    data = pd.DataFrame(
        {"Close": [100, 110, 121, 133], "Adj Close": [90, 99, 109, 120]},
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )

    result = helpers.enrich_historical_data(data, return_column="Close")

    # Should use Close for calculations
    assert abs(result["Return"].iloc[1] - 0.1) < 0.01


def test_handle_portfolio_decorator_basic():
    """Test handle_portfolio decorator basic functionality."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = False
            self._portfolio_weights = {
                "yearly": pd.DataFrame(
                    {"AAPL": [0.6, 0.6, 0.6], "MSFT": [0.4, 0.4, 0.4]},
                    index=pd.PeriodIndex(["2020", "2021", "2022"], freq="Y"),
                )
            }

    @helpers.handle_portfolio
    def test_function(self):
        return pd.DataFrame(
            {"AAPL": [10, 20, 30], "MSFT": [15, 25, 35]},
            index=pd.PeriodIndex(["2020", "2021", "2022"], freq="Y"),
        )

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should have Portfolio column
    assert "Portfolio" in result.columns

    # Check weighted average calculation
    expected_portfolio = 0.6 * 10 + 0.4 * 15  # First row: 0.6*10 + 0.4*15 = 12
    assert abs(result["Portfolio"].iloc[0] - expected_portfolio) < 0.01


def test_handle_portfolio_decorator_with_benchmark():
    """Test handle_portfolio decorator excludes benchmark."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = False
            self._portfolio_weights = {
                "yearly": pd.DataFrame(
                    {"AAPL": [0.6, 0.6], "MSFT": [0.4, 0.4]},
                    index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
                )
            }

    @helpers.handle_portfolio
    def test_function(self):
        return pd.DataFrame(
            {"AAPL": [10, 20], "MSFT": [15, 25], "Benchmark": [12, 22]},
            index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
        )

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should have Portfolio column
    assert "Portfolio" in result.columns
    # Should still have Benchmark column
    assert "Benchmark" in result.columns

    # Portfolio calculation should exclude benchmark
    expected_portfolio = 0.6 * 10 + 0.4 * 15  # Should be 12
    assert abs(result["Portfolio"].iloc[0] - expected_portfolio) < 0.01


def test_handle_portfolio_decorator_no_portfolio():
    """Test handle_portfolio decorator when Portfolio not in tickers."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT"]
            self._rounding = 4

    @helpers.handle_portfolio
    def test_function(self):
        return pd.DataFrame({"AAPL": [10, 20], "MSFT": [15, 25]})

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should not have Portfolio column
    assert "Portfolio" not in result.columns
    assert len(result.columns) == 2


def test_handle_portfolio_decorator_quarterly():
    """Test handle_portfolio decorator with quarterly data."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = True
            self._portfolio_weights = {
                "quarterly": pd.DataFrame(
                    {"AAPL": [0.6, 0.6], "MSFT": [0.4, 0.4]},
                    index=pd.PeriodIndex(["2020Q1", "2020Q2"], freq="Q"),
                )
            }

    @helpers.handle_portfolio
    def test_function(self):
        return pd.DataFrame(
            {"AAPL": [10, 20], "MSFT": [15, 25]},
            index=pd.PeriodIndex(["2020Q1", "2020Q2"], freq="Q"),
        )

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should have Portfolio column
    assert "Portfolio" in result.columns


def test_handle_portfolio_decorator_with_growth_warning():
    """Test handle_portfolio decorator shows warning for growth with multiple lags."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = False
            self._portfolio_weights = {
                "yearly": pd.DataFrame(
                    {"AAPL": [0.6], "MSFT": [0.4]},
                    index=pd.PeriodIndex(["2020"], freq="Y"),
                )
            }

    @helpers.handle_portfolio
    def test_function(self, growth=False, lag=1):
        return pd.DataFrame(
            {"AAPL": [10], "MSFT": [15]}, index=pd.PeriodIndex(["2020"], freq="Y")
        )

    mock_self = MockSelf()

    with patch("financetoolkit.helpers.logger") as mock_logger:
        result = test_function(mock_self, growth=True, lag=[1, 2])

        mock_logger.warning.assert_called_once()
        assert "multiple lags" in mock_logger.warning.call_args[0][0]


def test_handle_portfolio_decorator_non_dataframe_result():
    """Test handle_portfolio decorator with non-DataFrame result."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4

    @helpers.handle_portfolio
    def test_function(self):
        return "Not a DataFrame"

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should return original result unchanged
    assert result == "Not a DataFrame"


def test_handle_portfolio_decorator_multiindex_columns():
    """Test handle_portfolio decorator with MultiIndex columns."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = False
            self._portfolio_weights = {
                "yearly": pd.DataFrame(
                    {"AAPL": [0.6], "MSFT": [0.4]},
                    index=pd.PeriodIndex(["2020"], freq="Y"),
                )
            }

    @helpers.handle_portfolio
    def test_function(self):
        columns = pd.MultiIndex.from_tuples([("AAPL", "Value"), ("MSFT", "Value")])
        return pd.DataFrame(
            {("AAPL", "Value"): [10], ("MSFT", "Value"): [15]},
            index=pd.PeriodIndex(["2020"], freq="Y"),
            columns=columns,
        )

    mock_self = MockSelf()
    result = test_function(mock_self)

    # Should not add Portfolio column for MultiIndex columns
    assert len(result.columns) == 2


def test_run_in_parallel_preserves_order():
    """Test that results come back in the same order as the argument tuples."""
    result = helpers.run_in_parallel(
        lambda base, exponent: base**exponent,
        [(2, 3), (3, 2), (10, 0)],
    )

    assert result == [8, 9, 1]


def test_run_in_parallel_empty_items():
    """Test that an empty collection returns an empty list without spawning a pool."""
    assert helpers.run_in_parallel(lambda: None, []) == []


def test_run_in_parallel_collects_into_shared_dict():
    """Test the pattern the data collection functions use: workers mutate a shared dict."""
    collected: dict[str, int] = {}

    def worker(ticker, dataset_dictionary):
        dataset_dictionary[ticker] = len(ticker)

    helpers.run_in_parallel(
        worker, [(ticker, collected) for ticker in ["AAPL", "MSFT", "GOOGL"]]
    )

    assert collected == {"AAPL": 4, "MSFT": 4, "GOOGL": 5}


def test_run_in_parallel_propagates_worker_defects():
    """Test that a defect inside a worker surfaces instead of dying in its thread."""

    def worker(ticker):
        raise TypeError(f"unsupported type for {ticker}")

    with pytest.raises(TypeError):
        helpers.run_in_parallel(worker, [("AAPL",), ("MSFT",)])


@pytest.mark.parametrize("error", [KeyError, ValueError, IndexError, ZeroDivisionError])
def test_run_in_parallel_keeps_the_others_when_one_worker_fails(error, caplog):
    """Test that a worker failing on its data is logged and the other results are kept."""

    def worker(ticker, api_key):  # noqa: ARG001
        if ticker == "MSFT":
            raise error(f"https://example.com/quote?symbol={ticker}&apikey={api_key}")

        return ticker, len(ticker)

    with caplog.at_level("ERROR"):
        result = helpers.run_in_parallel(
            worker, [(ticker, "SECRET") for ticker in ["AAPL", "MSFT", "GOOGL"]]
        )

    assert result == [("AAPL", 4), ("GOOGL", 5)]
    assert "No data could be retrieved for MSFT" in caplog.text
    assert "SECRET" not in caplog.text


def test_run_in_parallel_raises_every_error_in_strict_mode(monkeypatch):
    """Test that strict error handling raises a worker's data error as well."""
    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")

    def worker(ticker):
        raise KeyError(f"no data for {ticker}")

    with pytest.raises(KeyError):
        helpers.run_in_parallel(worker, [("AAPL",)])


def test_determine_max_workers_default():
    """Test the default when the environment variable is not set."""
    with patch.dict("os.environ", {}, clear=True):
        assert helpers.determine_max_workers() == helpers.DEFAULT_MAX_WORKERS


def test_determine_max_workers_environment_variable():
    """Test that a positive integer in the environment variable is used."""
    with patch.dict(
        "os.environ", {helpers.MAX_WORKERS_ENVIRONMENT_VARIABLE: "3"}, clear=True
    ):
        assert helpers.determine_max_workers() == 3


def test_determine_max_workers_invalid_environment_variable():
    """Test that a non-positive or non-integer value falls back to the default."""
    for invalid in ["0", "-4", "many", "2.5"]:
        with patch.dict(
            "os.environ",
            {helpers.MAX_WORKERS_ENVIRONMENT_VARIABLE: invalid},
            clear=True,
        ):
            assert helpers.determine_max_workers() == helpers.DEFAULT_MAX_WORKERS


def test_handle_portfolio_weighs_the_tickers_with_a_value_by_the_result_period():
    """The portfolio row uses the weights of the result's period and skips missing values."""
    import numpy as np

    daily = pd.period_range("2024-01-01", periods=3, freq="D")
    yearly = pd.period_range("2024", periods=1, freq="Y")

    class Module:
        _tickers = ["A", "B", "Portfolio"]
        _rounding = 4
        _portfolio_weights = {
            "daily": pd.DataFrame({"A": 0.25, "B": 0.75}, index=daily),
            "yearly": pd.DataFrame({"A": 0.5, "B": 0.5}, index=yearly),
        }

        @helpers.handle_portfolio
        def get_metric(self, period: str | None = None):  # noqa: ARG002
            # Most risk metrics default to daily results.
            return pd.DataFrame(
                {"A": [1.0, 1.0, 1.0], "B": [3.0, np.nan, 3.0]}, index=daily
            )

    result = Module().get_metric()

    assert result["Portfolio"].tolist() == [2.5, 1.0, 2.5]


def test_enriching_a_response_without_prices_adds_no_row():
    """
    An empty response (a range before the listing) stays empty: it once gained a row
    labelled 0, which was cached and merged into the dates of the real prices.
    """
    columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    empty = pd.DataFrame(columns=columns, index=pd.PeriodIndex([], freq="D"))

    enriched = helpers.enrich_historical_data(empty, "1980-01-01", "1984-12-31")

    assert enriched.empty


def test_availability_dates_use_real_filings_only():
    periods = pd.PeriodIndex(["2023Q1", "2023Q2", "2023Q3"], freq="Q")
    period_end_dates = pd.DataFrame(
        [pd.to_datetime(["2023-03-31", "2023-06-30", "2023-09-30"])] * 2,
        index=["SEC", "NONSEC"],
        columns=periods,
    )
    statistics = pd.DataFrame(
        [
            ["2023-04-28 06:01:00", "2023-08-04 16:30:00", None],
            [None, None, "2023-10-25"],
            ["2023-03-30 19:00:00", "2023-07-02 19:00:00", "2023-09-29 20:00:00"],
            ["2023-03-31", "2023-07-02", "2023-09-30"],
        ],
        index=pd.MultiIndex.from_tuples(
            [
                ("SEC", "Accepted Date"),
                ("SEC", "Filing Date"),
                ("NONSEC", "Accepted Date"),
                ("NONSEC", "Filing Date"),
            ]
        ),
        columns=periods.astype(str),
    )

    availability = helpers.determine_availability_dates(period_end_dates, statistics)

    # Accepted before the close counts that day, after the close the next day, and a
    # filing date without a time from the day after it.
    assert availability.loc["SEC"].tolist() == list(
        pd.to_datetime(["2023-04-28", "2023-08-05", "2023-10-26"])
    )
    # Dates around the period end are not filings, so these periods have no date.
    assert availability.loc["NONSEC"].isna().all()


def test_availability_dates_without_statistics_are_empty():
    period_end_dates = pd.DataFrame(
        [pd.to_datetime(["2022-12-31"])],
        index=["AAPL"],
        columns=pd.PeriodIndex(["2022"], freq="Y"),
    )

    availability = helpers.determine_availability_dates(period_end_dates, None)

    assert availability.loc["AAPL"].isna().all()


def test_availability_dates_with_a_deadline_fill_the_periods_without_a_filing():
    periods = pd.PeriodIndex(["2022", "2023"], freq="Y")
    period_end_dates = pd.DataFrame(
        [pd.to_datetime(["2022-09-30", "2023-09-30"])] * 2,
        index=["SEC", "NONSEC"],
        columns=periods,
    )
    statistics = pd.DataFrame(
        [["2022-10-28", "2023-11-03"], ["2022-09-30", "2023-09-30"]],
        index=pd.MultiIndex.from_tuples(
            [("SEC", "Filing Date"), ("NONSEC", "Filing Date")]
        ),
        columns=periods.astype(str),
    )

    availability = helpers.determine_availability_dates(
        period_end_dates, statistics, deadline_months=4
    )

    # A real filing keeps its day; a period end given as the filing date counts from the deadline.
    assert availability.loc["SEC"].tolist() == list(
        pd.to_datetime(["2022-10-29", "2023-11-04"])
    )
    assert availability.loc["NONSEC"].tolist() == list(
        pd.to_datetime(["2023-01-30", "2024-01-30"])
    )
    assert helpers.determine_availability_dates(
        period_end_dates, None, deadline_months=3
    ).loc["SEC"].tolist() == list(pd.to_datetime(["2022-12-30", "2023-12-30"]))


def test_importing_the_package_keeps_runtime_warnings_visible():
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    # A fresh interpreter, as the test session itself may already have imported it.
    code = (
        "import warnings, financetoolkit.toolkit_controller, "
        "financetoolkit.ratios.ratios_controller, financetoolkit.risk.risk_controller, "
        "financetoolkit.performance.performance_controller\n"
        "assert not [f for f in warnings.filters if f[0] == 'ignore' and f[2] is RuntimeWarning]\n"
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.stdout.strip() == "ok", result.stderr


def test_round_half_up_rounds_a_half_away_from_zero():
    from decimal import Decimal

    # round() rounds these to even or misses them on the binary float.
    assert helpers.round_half_up(2.675, 2) == 2.68
    assert helpers.round_half_up(0.125, 2) == 0.13
    assert helpers.round_half_up(Decimal("17015150") / 1000, 1) == 17015.2
    assert pd.isna(helpers.round_half_up(float("nan"), 2))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (None, []),
        ("", []),
        (" a ,, b ,", ["a", "b"]),
        ([" a", "b ", "", None], ["a", "b"]),
        (("a",), ["a"]),
        ([1, 5, 10], [1, 5, 10]),
        (5, [5]),
        (0.5, [0.5]),
        (pd.Index(["a", "b"]), ["a", "b"]),
    ],
)
def test_split_values_returns_a_list_of_the_given_values(values, expected):
    assert helpers.split_values(values) == expected


# Fiscal period ends as FinancialModelingPrep reports them (the actual last day) next to the
# month end Yahoo Finance reports for the same period, with the calendar label both get.
FISCAL_PERIOD_ENDS = [
    # ticker, quarter, FinancialModelingPrep, Yahoo Finance, label
    ("AAPL", False, "2025-09-27", "2025-09-30", "2025"),
    ("NVDA", False, "2026-01-25", "2026-01-31", "2025"),
    ("MSFT", False, "2025-06-30", "2025-06-30", "2025"),
    ("WMT", False, "2026-01-31", "2026-01-31", "2025"),
    ("COST", False, "2023-09-03", "2023-08-31", "2023"),
    ("WDC", False, "2022-07-01", "2022-06-30", "2022"),
    ("HD", False, "2026-02-01", "2026-01-31", "2025"),
    ("TGT", False, "2024-02-03", "2024-01-31", "2023"),
    ("AAPL", True, "2025-12-27", "2025-12-31", "2025Q4"),
    ("NVDA", True, "2025-10-26", "2025-10-31", "2025Q3"),
    ("COST", True, "2025-05-11", "2025-05-31", "2025Q2"),
    ("WDC", True, "2026-01-02", "2025-12-31", "2025Q4"),
    ("HD", True, "2025-08-03", "2025-07-31", "2025Q2"),
    ("HD", True, "2026-05-03", "2026-04-30", "2026Q1"),
    ("TGT", True, "2025-11-01", "2025-10-31", "2025Q3"),
    ("TGT", True, "2026-08-01", "2026-07-31", "2026Q2"),
    ("LOW", True, "2025-08-01", "2025-07-31", "2025Q2"),
    ("DG", True, "2026-05-01", "2026-04-30", "2026Q1"),
]


@pytest.mark.parametrize(
    "ticker, quarter, fmp_date, yahoo_date, label", FISCAL_PERIOD_ENDS
)
def test_both_sources_label_a_fiscal_period_alike(
    ticker, quarter, fmp_date, yahoo_date, label
):
    fmp_label, yahoo_label = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime([fmp_date, yahoo_date]), quarter=quarter
    )

    assert str(fmp_label) == str(yahoo_label) == label, ticker


def test_consecutive_52_53_week_quarters_keep_their_own_calendar_quarter():
    # Home Depot's quarters end on a Sunday a few days into August, November, February and May.
    dates = pd.to_datetime(["2020-05-03", "2020-08-02", "2020-11-01", "2021-01-31"])
    adjustments = {}

    labels = helpers.convert_period_end_dates_to_calendar_periods(
        dates, quarter=True, ticker="HD", fiscal_year_adjustments=adjustments
    )

    assert [str(label) for label in labels] == ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]
    # Each quarter ends in the month after a calendar quarter (April, July, October, January).
    assert adjustments["HD"] == [
        {"fiscal_year": fiscal, "calendar_year": calendar}
        for fiscal, calendar in [
            ("2020Q2", "2020Q1"),
            ("2020Q3", "2020Q2"),
            ("2020Q4", "2020Q3"),
            ("2021Q1", "2020Q4"),
        ]
    ]


def test_twelve_week_quarters_ending_later_in_a_month_stay_in_that_month():
    # Costco's 12-week quarters ending 12 February and 7 May 2023.
    labels = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(["2023-02-12", "2023-05-07"]), quarter=True
    )

    assert [str(label) for label in labels] == ["2023Q1", "2023Q2"]


@pytest.mark.parametrize(
    "dates, fiscal_year_ends, labels",
    [
        # Kroger's 16, 12, 12 and 12-week quarters: the month rule puts the November and the
        # January quarter both in 2024Q4, and in other years the August and the November
        # quarter both in the third quarter.
        (
            ["2024-05-25", "2024-08-17", "2024-11-09", "2025-02-01", "2025-05-24"],
            ["2025-02-01"],
            ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1"],
        ),
        (
            ["2022-05-21", "2022-08-13", "2022-11-05", "2023-01-28"],
            ["2023-01-28"],
            ["2022Q1", "2022Q2", "2022Q3", "2022Q4"],
        ),
        # The current fiscal year, before its fourth quarter, from an earlier year end.
        (
            ["2026-05-23", "2026-08-15", "2026-11-07"],
            ["2026-01-31"],
            ["2026Q1", "2026Q2", "2026Q3"],
        ),
        # AutoZone's 12, 12, 16 and 12-week quarters ending in November, February, May and August.
        (
            ["2023-11-18", "2024-02-10", "2024-05-04", "2024-08-31"],
            ["2024-08-31"],
            ["2023Q4", "2024Q1", "2024Q2", "2024Q3"],
        ),
        # Costco's 12, 12, 12 and 16-week quarters, Home Depot's and Apple's 13-week ones and
        # calendar quarters keep the month rule's labels.
        (
            ["2025-11-23", "2026-02-15", "2026-05-10", "2026-08-30", "2026-11-22"],
            ["2026-08-30"],
            ["2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4"],
        ),
        (
            ["2020-05-03", "2020-08-02", "2020-11-01", "2021-01-31"],
            ["2021-01-31"],
            ["2020Q1", "2020Q2", "2020Q3", "2020Q4"],
        ),
        (
            ["2024-12-28", "2025-03-29", "2025-06-28", "2025-09-27"],
            ["2025-09-27"],
            ["2024Q4", "2025Q1", "2025Q2", "2025Q3"],
        ),
        (
            ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"],
            ["2024-12-31"],
            ["2025Q1", "2025Q2", "2025Q3", "2025Q4"],
        ),
    ],
)
def test_quarters_are_counted_back_from_the_end_of_their_fiscal_year(
    dates, fiscal_year_ends, labels
):
    # In the order a provider returns them, latest first.
    result = helpers.convert_period_end_dates_to_calendar_periods(
        pd.Series(pd.to_datetime(dates[::-1])),
        quarter=True,
        fiscal_year_ends=pd.to_datetime(fiscal_year_ends),
    )

    assert result.astype(str).tolist() == labels[::-1]


def test_a_change_of_fiscal_year_end_counts_each_quarter_in_its_own_year():
    # Best Buy's fiscal 2012 ended on 3 March 2012 and its fiscal 2013 on 2 February 2013, so
    # its quarters before and after the change both count back from their own year end. The
    # first quarter of the new year shares 2012Q1 with the last of the old, as it did before.
    dates = pd.to_datetime(
        [
            "2011-08-27",
            "2011-11-26",
            "2012-03-03",
            "2012-05-05",
            "2012-08-04",
            "2012-11-03",
            "2013-02-02",
        ]
    )

    labels = helpers.convert_period_end_dates_to_calendar_periods(
        dates,
        quarter=True,
        fiscal_year_ends=pd.to_datetime(["2012-03-03", "2013-02-02"]),
    )

    assert labels.astype(str).tolist() == [
        "2011Q3",
        "2011Q4",
        "2012Q1",
        "2012Q1",
        "2012Q2",
        "2012Q3",
        "2012Q4",
    ]


def test_a_quarter_a_year_before_the_fiscal_year_end_is_not_counted_into_that_year():
    # Apple's fiscal 2025 ended on 27 September 2025, and its last quarter (July to September 2025)
    # is labelled 2025Q3 by the month rule. The only year end given is fiscal 2026's, 26 September
    # 2026, 361 days after that quarter ends: it is a quarter of the year before, not a fourth quarter
    # back from it, so it must not collide with the December 2025 quarter (2025Q4).
    labels = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(
            ["2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"]
        ),
        quarter=True,
        fiscal_year_ends=pd.to_datetime(["2026-09-26"]),
    )

    assert labels.astype(str).tolist() == [
        "2025Q3",
        "2025Q4",
        "2026Q1",
        "2026Q2",
        "2026Q3",
    ]


def test_a_december_year_end_does_not_shift_the_quarter_of_the_year_before():
    # A December fiscal year ending on 31 December 2025, with the quarter of December 2024 one year
    # before it. Counting it four quarters back from the year end gave 2025Q1 for both quarters.
    labels = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(
            ["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
        ),
        quarter=True,
        fiscal_year_ends=pd.to_datetime(["2025-12-31"]),
    )

    assert labels.astype(str).tolist() == [
        "2024Q4",
        "2025Q1",
        "2025Q2",
        "2025Q3",
        "2025Q4",
    ]


def test_a_quarter_after_a_year_end_outside_the_given_years_is_counted_from_the_nearest_one():
    # A year ending on 28 December 2024 and the quarter ending 3 January 2026, six days after the
    # year ending 27 December 2025 (not given): the fourth quarter of that year, 2025Q4.
    labels = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(["2026-01-03"]),
        quarter=True,
        fiscal_year_ends=pd.to_datetime(["2024-12-28"]),
    )

    assert labels.astype(str).tolist() == ["2025Q4"]


def test_quarters_without_a_fiscal_year_end_take_the_month_rule():
    # The dates of several companies together, as a supplied dataset has them.
    dates = pd.to_datetime(["2024-11-09", "2024-11-23", "2025-02-01"])

    for fiscal_year_ends in (None, [], [None]):
        labels = helpers.convert_period_end_dates_to_calendar_periods(
            dates, quarter=True, fiscal_year_ends=fiscal_year_ends
        )
        assert labels.astype(str).tolist() == ["2024Q4", "2024Q4", "2024Q4"]


def test_count_quarters_to_fiscal_year_end():
    # Kroger's quarters, the 53-week year ending on 3 February 2024 and the one after it.
    year_end_months, remaining = helpers.count_quarters_to_fiscal_year_end(
        pd.to_datetime(
            ["2023-11-04", "2024-02-03", "2024-05-25", "2025-02-01", pd.NaT]
        ),
        pd.to_datetime(["2024-02-03", "2025-02-01"]),
    )

    assert remaining.tolist() == [1, 0, 3, 0, 0]
    assert year_end_months.astype(str).tolist()[:4] == [
        "2024-01",
        "2024-01",
        "2025-01",
        "2025-01",
    ]


def test_a_fiscal_year_ending_in_the_first_days_of_june_belongs_to_the_previous_year():
    labels = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(["2023-06-05", "2023-06-06"]), quarter=False
    )

    assert [str(label) for label in labels] == ["2022", "2023"]


def test_goodwill_and_intangible_assets_fall_back_on_the_separate_rows():
    """
    The combined row is used where it is reported; elsewhere goodwill and the other
    intangibles are added up with a missing one counting as zero, and only a period
    without any of the three is NaN.
    """
    nan = np.nan
    periods = ["2021", "2022", "2023", "2024"]
    rows = {
        ("A", "Goodwill and Intangible Assets"): [100, nan, nan, nan],
        ("A", "Goodwill"): [60, 70, nan, nan],
        ("A", "Intangible Assets"): [40, 20, 15, nan],
        ("B", "Goodwill and Intangible Assets"): [nan, nan, nan, 0],
        ("B", "Goodwill"): [5, nan, 3, nan],
        ("B", "Intangible Assets"): [nan, nan, 2, nan],
    }
    balance_sheet = pd.DataFrame.from_dict(rows, orient="index", columns=periods)
    balance_sheet.index = pd.MultiIndex.from_tuples(balance_sheet.index)

    result = helpers.get_goodwill_and_intangible_assets(balance_sheet)

    assert result.loc["A"].tolist()[:3] == [100, 90, 15]
    assert np.isnan(result.loc["A", "2024"])
    assert result.loc["B", "2021"] == 5
    assert np.isnan(result.loc["B", "2022"])
    assert result.loc["B", "2023"] == 5
    assert result.loc["B", "2024"] == 0


def test_goodwill_and_intangible_assets_without_some_of_the_rows():
    """
    A supplied balance sheet can hold the combined row without the separate ones, or the
    separate ones without the combined row: what is there is used.
    """
    periods = ["2022", "2023"]
    combined_only = pd.DataFrame(
        [[100.0, 110.0], [50.0, np.nan], [1000.0, 1100.0]],
        index=pd.MultiIndex.from_tuples(
            [
                ("A", "Goodwill and Intangible Assets"),
                ("B", "Goodwill and Intangible Assets"),
                ("A", "Total Assets"),
            ]
        ),
        columns=periods,
    )

    result = helpers.get_goodwill_and_intangible_assets(combined_only)

    assert result.loc["A"].tolist() == [100.0, 110.0]
    assert result.loc["B", "2022"] == 50.0
    assert np.isnan(result.loc["B", "2023"])

    separate_only = pd.DataFrame(
        [[60.0, 70.0], [40.0, np.nan]],
        index=pd.MultiIndex.from_tuples(
            [("A", "Goodwill"), ("A", "Intangible Assets")]
        ),
        columns=periods,
    )

    assert helpers.get_goodwill_and_intangible_assets(separate_only).loc[
        "A"
    ].tolist() == [100.0, 70.0]


def test_add_basket_total_leaves_out_a_ticker_without_statements(caplog):
    """A ticker with no statement at all is left out of every period, and named."""
    statement = pd.DataFrame(
        {"2023": [10.0, 30.0], "2024": [12.0, 33.0]},
        index=pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Revenue"]]),
    )

    result = helpers.add_basket_total(
        statement, ["AAPL", "MSFT", "NVDA"], not_summed=[]
    )

    assert result.loc[("Total", "Revenue")].tolist() == [40.0, 45.0]
    assert result.loc[("AAPL", "Revenue"), "2024"] == 12.0
    assert "leaves out the tickers without a statement" in caplog.text
    assert "NVDA (every period)" in caplog.text


def test_add_basket_total_sums_the_tickers_that_report_a_period(caplog):
    """
    A ticker that has not reported a period is left out of that period only, while a figure
    missing for a ticker that does report it leaves that figure of the Total empty.
    """
    nan = np.nan
    statement = pd.DataFrame(
        {
            "2024Q3": [10.0, 1.0, 30.0, 3.0, 50.0, 5.0],
            "2024Q4": [12.0, 1.2, 33.0, nan, 55.0, 5.5],
            "2025Q1": [14.0, 1.4, nan, nan, 60.0, 6.0],
        },
        index=pd.MultiIndex.from_product(
            [["COST", "KR", "WMT"], ["Revenue", "Net Income"]]
        ),
    )

    result = helpers.add_basket_total(statement, ["COST", "KR", "WMT"], not_summed=[])

    assert result.loc[("Total", "Revenue")].tolist() == [90.0, 100.0, 74.0]
    # KR reports 2024Q4 without a net income, so the Total has none: one over the revenue of
    # all three would be no margin of the basket. In 2025Q1 KR has no statement at all.
    net_income = result.loc[("Total", "Net Income")]
    assert net_income["2024Q3"] == 9.0
    assert np.isnan(net_income["2024Q4"])
    assert net_income["2025Q1"] == 7.4
    assert "KR (2025Q1)" in caplog.text
    assert "COST" not in caplog.text and "WMT" not in caplog.text

    from financetoolkit.mcp_server.registry import diagnostics_model

    note = caplog.records[-1].getMessage()
    assert diagnostics_model.MISSING_DATA_PATTERN.search(note)
    assert diagnostics_model.VALUE_NOTE_PATTERN.search(note)


def test_unreported_zeros_as_missing_leaves_out_a_single_zero(caplog):
    """
    A line item that is 0 in one period and has a value in every other one is a figure the
    statement does not report; zeros of an item 0 more often, or never reported, stay.
    """
    periods = pd.period_range("2025Q1", "2026Q2", freq="Q")
    rows = {
        # A partly read latest quarter: revenue filled, the rest 0.
        ("COST", "Revenue"): [62, 63, 86, 67, 69, 75],
        ("COST", "Net Income"): [1.8, 1.9, 2.6, 2.0, 2.0, 0],
        ("COST", "Cost of Goods Sold"): [55, 56, 75, 58, 60, 0],
        # Never reported, and genuinely 0 in two quarters.
        ("COST", "Research and Development Expenses"): [0, 0, 0, 0, 0, 0],
        ("COST", "Other Expenses"): [1, 0, 2, 0, 3, 4],
        # Too few other periods to tell.
        ("KR", "Net Income"): [np.nan, np.nan, np.nan, 0.6, 0.9, 0],
        ("KR", "Revenue"): [45, 34, 0, 34, 46, 35],
    }
    statement = pd.DataFrame.from_dict(rows, orient="index", columns=periods).astype(
        float
    )
    statement.index = pd.MultiIndex.from_tuples(statement.index)

    result = helpers.unreported_zeros_as_missing(statement, "income statement")

    assert np.isnan(result.loc[("COST", "Net Income"), periods[-1]])
    assert np.isnan(result.loc[("COST", "Cost of Goods Sold"), periods[-1]])
    assert np.isnan(result.loc[("KR", "Revenue"), periods[2]])
    unchanged = [
        ("COST", "Revenue"),
        ("COST", "Research and Development Expenses"),
        ("COST", "Other Expenses"),
        ("KR", "Net Income"),
    ]
    pd.testing.assert_frame_equal(result.loc[unchanged], statement.loc[unchanged])
    assert result.loc[("COST", "Net Income"), periods[0]] == 1.8

    notes = [record.getMessage() for record in caplog.records]
    assert notes == [
        "No income statement data is available for COST in 2026Q2 (Net Income, Cost of Goods Sold): "
        "the statement reports 0 where its other periods report a value, so it is left out.",
        "No income statement data is available for KR in 2025Q3 (Revenue): the statement reports 0 "
        "where its other periods report a value, so it is left out.",
    ]

    from financetoolkit.mcp_server.registry import diagnostics_model

    assert all(diagnostics_model.MISSING_DATA_PATTERN.search(note) for note in notes)

    # Periods before the start date are judged but not named.
    caplog.clear()
    helpers.unreported_zeros_as_missing(
        statement, "income statement", start_date="2026-01-01"
    )
    assert len(caplog.records) == 1
    assert (
        caplog.records[0]
        .getMessage()
        .startswith("No income statement data is available for COST in 2026Q2 (")
    )


def test_add_basket_total_sums_the_tickers_per_item():
    statement = pd.DataFrame(
        {
            "2023": [10.0, 2.0, 5.0, 30.0, 4.0, np.nan],
            "2024": [12.0, 2.0, 6.0, 33.0, 4.0, 7.0],
        },
        index=pd.MultiIndex.from_product(
            [["AAPL", "MSFT"], ["Revenue", "EPS", "Capex"]]
        ),
    )

    result = helpers.add_basket_total(statement, ["AAPL", "MSFT"], not_summed=["EPS"])

    # The tickers stay as they are and the Total follows them.
    pd.testing.assert_frame_equal(result.loc[["AAPL", "MSFT"]], statement)
    assert result.loc["Total"].index.tolist() == ["Revenue", "EPS", "Capex"]
    assert result.loc[("Total", "Revenue")].tolist() == [40.0, 45.0]
    # A per-share figure does not add up, and a missing value leaves the Total empty.
    assert result.loc[("Total", "EPS")].isna().all()
    assert np.isnan(result.loc[("Total", "Capex"), "2023"])
    assert result.loc[("Total", "Capex"), "2024"] == 13.0


def test_deflate_with_price_index_uses_the_latest_month_as_base():
    months = pd.period_range("2024-01", "2024-04", freq="M")
    values = pd.DataFrame({"Gold": [100.0, 100.0, 100.0, 100.0]}, index=months)
    price_index = pd.Series([50.0, np.nan, 100.0], index=months[[0, 1, 2]])

    real = helpers.deflate_with_price_index(values, price_index)

    # January's prices were worth twice as much in March money; a month the index skipped
    # has no real value and a month after its latest keeps its nominal value.
    assert real["Gold"].iloc[0] == 200.0
    assert np.isnan(real["Gold"].iloc[1])
    assert real["Gold"].iloc[2:].tolist() == [100.0, 100.0]


def test_change_over_periods_compares_the_same_period_a_year_earlier():
    from financetoolkit.economics.helpers import change_over_periods

    months = pd.period_range("2024-01", "2025-12", freq="M").delete(21)
    index = pd.DataFrame({"Japan": range(100, 100 + len(months))}, index=months)

    change = change_over_periods(index, 12)

    # October 2025 is missing: it and the month a year later are not compared with
    # whichever row is twelve places back.
    assert pd.isna(change.loc[pd.Period("2025-10", "M"), "Japan"])
    assert change.loc[pd.Period("2025-11", "M"), "Japan"] == pytest.approx(
        121 / 110 - 1
    )


def test_add_score_zone_names_the_zone_of_each_score():
    results = pd.DataFrame(
        {"2024": [0.5, 1.5, 0.1, 3.0], "2025": [0.6, 2.99, 0.2, np.nan]},
        index=pd.MultiIndex.from_product([["BA", "AAPL"], ["X1", "Altman Z-Score"]]),
    )

    zoned = helpers.add_score_zone(
        results, "Altman Z-Score", [1.81, 2.99], ["Distress", "Grey", "Safe"]
    )

    assert zoned.index.tolist() == [
        ("BA", "X1"),
        ("BA", "Altman Z-Score"),
        ("BA", "Zone"),
        ("AAPL", "X1"),
        ("AAPL", "Altman Z-Score"),
        ("AAPL", "Zone"),
    ]
    assert zoned.loc[("BA", "Zone")].tolist() == ["Distress", "Safe"]
    assert zoned.loc[("AAPL", "Zone"), "2024"] == "Safe"
    # A period without a score has no zone.
    assert pd.isna(zoned.loc[("AAPL", "Zone"), "2025"])


def test_rank_across_tickers_compares_with_the_neighbour_toward_the_middle():
    returns = pd.DataFrame(
        {
            "^KS11": [-0.162, 0.01],
            "BTC-USD": [-0.073, 0.02],
            "^HSI": [-0.054, np.nan],
            "BZ=F": [0.136, 0.03],
            "GC=F": [0.02, 0.01],
        },
        index=pd.PeriodIndex(["2026-10", "2026-11"], freq="M", name="Date"),
    )

    ranking = helpers.rank_across_tickers(returns)
    october = ranking.loc["2026-10"]

    assert october.index.tolist() == ["BZ=F", "GC=F", "^HSI", "BTC-USD", "^KS11"]
    assert october["Rank"].tolist() == [1, 2, 3, 4, 5]
    # The best is compared with the second, the worst with the next worst.
    assert october.loc["BZ=F", "Compared With"] == "GC=F"
    assert october.loc["^KS11", "Compared With"] == "BTC-USD"
    assert october.loc["^KS11", "Difference"] == pytest.approx(-0.089)
    assert october.loc["^KS11", "Multiple"] == pytest.approx(0.162 / 0.073)
    # A gain against a loss has no multiple.
    assert pd.isna(october.loc["GC=F", "Multiple"])
    # A ticker without a value is left out of that period; ties share the higher rank.
    november = ranking.loc["2026-11"]
    assert "^HSI" not in november.index
    assert november.loc[["^KS11", "GC=F"], "Rank"].tolist() == [3, 3]


def test_round_half_up_returns_an_infinity_unchanged():
    assert helpers.round_half_up(float("inf"), 2) == float("inf")
    assert helpers.round_half_up("-inf", 2) == float("-inf")


def test_a_may_year_end_spreads_its_quarters_over_two_year_labels():
    from financetoolkit import helpers

    # Oracle's fiscal 2024 runs from June 2023 to May 2024.
    quarters = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(["2023-08-31", "2023-11-30", "2024-02-29", "2024-05-31"]), True
    )
    year = helpers.convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(["2024-05-31"]), False
    )

    assert year.astype(str).tolist() == ["2023"]
    assert quarters.astype(str).tolist() == ["2023Q3", "2023Q4", "2024Q1", "2024Q2"]


def test_trailing_windows_count_calendar_periods():
    # A company reporting half-yearly: the first and third quarters are not columns.
    quarters = pd.PeriodIndex(["2023Q2", "2023Q4", "2024Q2", "2024Q4"], freq="Q")
    frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=["XYZ"], columns=quarters)

    pd.testing.assert_index_equal(
        helpers.calendar_periods(frame).columns,
        pd.period_range("2023Q2", "2024Q4", freq="Q"),
    )

    # Every window of four quarters holds an unreported quarter, rather than two years.
    assert helpers.trailing_sum(frame, 4).isna().all().all()
    pd.testing.assert_index_equal(helpers.trailing_sum(frame, 4).columns, quarters)
    assert helpers.trailing_mean(frame, 2).isna().all().all()

    # Without gaps the windows are the usual rolling ones.
    full = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, 5.0]],
        index=["XYZ"],
        columns=pd.period_range("2023Q1", periods=5, freq="Q"),
    )
    assert helpers.trailing_sum(full, 4).iloc[0].tolist()[3:] == [10.0, 14.0]
    assert helpers.trailing_mean(full, 2).iloc[0].tolist()[1:] == [1.5, 2.5, 3.5, 4.5]
    assert helpers.trailing_mean(full, 4).iloc[0].tolist()[3:] == [2.5, 3.5]
    assert helpers.trailing_sum(full, None) is full

    # A missing year: 2022 is not summed with 2020.
    years = pd.PeriodIndex(["2019", "2020", "2022", "2023"], freq="Y")
    annual = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=["XYZ"], columns=years)
    summed = helpers.trailing_sum(annual, 2).iloc[0]
    assert summed.isna().tolist() == [True, False, True, False]
    assert summed.iloc[[1, 3]].tolist() == [3.0, 7.0]


def test_handle_portfolio_keeps_the_portfolios_own_values():
    """A Portfolio calculated from its own return series is not replaced by a weighted average."""

    class MockSelf:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Portfolio"]
            self._rounding = 4
            self._quarterly = False
            self._portfolio_weights = {
                "yearly": pd.DataFrame(
                    {"AAPL": [0.5, 0.5], "MSFT": [0.5, 0.5]},
                    index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
                )
            }

    @helpers.handle_portfolio
    def by_columns(self):
        return pd.DataFrame(
            {"AAPL": [0.2, 0.3], "MSFT": [0.2, 0.3], "Portfolio": [0.01, 0.02]},
            index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
        )

    @helpers.handle_portfolio
    def by_rows(self):
        return pd.DataFrame(
            {"AAPL": [0.2, 0.2], "MSFT": [0.3, 0.3], "Portfolio": [0.01, np.nan]},
            index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
        ).T

    @helpers.handle_portfolio
    def without_values(self):
        return pd.DataFrame(
            {"AAPL": [0.2, 0.3], "MSFT": [0.4, 0.5], "Portfolio": [np.nan, np.nan]},
            index=pd.PeriodIndex(["2020", "2021"], freq="Y"),
        )

    assert by_columns(MockSelf())["Portfolio"].tolist() == [0.01, 0.02]
    assert by_rows(MockSelf()).loc["Portfolio"].iloc[0] == 0.01
    # Without values of its own (e.g. the ratios of financial statements) it is the weighted average.
    assert without_values(MockSelf())["Portfolio"].tolist() == pytest.approx([0.3, 0.4])


def test_fill_diluted_shares_uses_the_basic_shares_where_the_diluted_are_missing(
    caplog,
):
    columns = pd.period_range("2021", periods=3, freq="Y")
    statement = pd.DataFrame(
        [
            [10.0, 20.0, 30.0],
            [9.0, 19.0, 29.0],
            [11.0, np.nan, 31.0],
            [1.0, 2.0, 3.0],
            [5.0, 6.0, 7.0],
        ],
        index=pd.MultiIndex.from_tuples(
            [
                ("AAPL", "Revenue"),
                ("AAPL", "Weighted Average Shares"),
                ("AAPL", "Weighted Average Shares Diluted"),
                ("MSFT", "Revenue"),
                ("MSFT", "Weighted Average Shares"),
            ]
        ),
        columns=columns,
    )

    filled = helpers.fill_diluted_shares(statement)

    assert filled.loc[("AAPL", "Weighted Average Shares Diluted")].tolist() == [
        11.0,
        19.0,
        31.0,
    ]
    assert filled.loc[("MSFT", "Weighted Average Shares Diluted")].tolist() == [
        5.0,
        6.0,
        7.0,
    ]
    # The rows of a ticker stay together, and the statement itself is left as it is.
    assert list(filled.index.get_level_values(0)) == ["AAPL"] * 3 + ["MSFT"] * 3
    assert ("MSFT", "Weighted Average Shares Diluted") not in statement.index
    assert "for AAPL, MSFT" in caplog.text

    # Nothing missing: the same statement, without a log.
    caplog.clear()
    assert helpers.fill_diluted_shares(filled) is filled
    assert caplog.text == ""


def test_require_input_raises_for_an_empty_input():
    helpers.require_input(pd.DataFrame({"A": [1.0]}), "market cap")

    with pytest.raises(ValueError, match="The market cap is not available"):
        helpers.require_input(pd.Series(dtype=object), "market cap")


def test_fill_diluted_shares_keeps_the_statement_numeric():
    statement = pd.DataFrame(
        [[10.0, 20.0], [9.0, 19.0]],
        index=pd.MultiIndex.from_tuples(
            [("AAPL", "Revenue"), ("AAPL", "Weighted Average Shares")]
        ),
        columns=pd.period_range("2022", periods=2, freq="Y"),
    )

    filled = helpers.fill_diluted_shares(statement)

    assert (filled.dtypes == "float64").all()


def test_run_in_parallel_names_a_failed_fetch_without_its_function(caplog):
    """A worker handed a function per source is named in words, not by its repr."""

    def failing():
        raise ValueError("The source answered with something other than JSON.")

    assert helpers.run_in_parallel(lambda fetch: fetch(), [(failing,)]) == []
    assert "No data could be retrieved for one of the requests" in caplog.text
    assert "<function" not in caplog.text


def test_consensus_estimates_leave_out_thin_coverage():
    from financetoolkit.helpers import consensus_estimates  # noqa: PLC0415

    columns = pd.period_range("2026", periods=2, freq="Y")
    estimates = pd.DataFrame(
        [[5.0, 6.0], [10.0, 2.0], [6.0, 7.0]],
        index=pd.MultiIndex.from_tuples(
            [
                ("A", "Estimated EPS Average"),
                ("A", "Number of Analysts EPS"),
                ("A", "Estimated EPS High"),
            ]
        ),
        columns=columns,
    )

    assert consensus_estimates(estimates, None).loc["A"].tolist() == [5.0, 6.0]
    thin = consensus_estimates(estimates, 3, "Estimated EPS High").loc["A"]
    assert thin.iloc[0] == 6.0
    assert pd.isna(thin.iloc[1])


def test_leading_sum_sums_each_period_with_the_next_ones():
    from financetoolkit.helpers import leading_sum  # noqa: PLC0415

    quarters = pd.PeriodIndex(
        ["2026Q1", "2026Q2", "2026Q3", "2026Q4", "2027Q2"], freq="Q"
    )
    frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 6.0]], index=["A"], columns=quarters)

    result = leading_sum(frame, 4)

    assert result.loc["A", pd.Period("2026Q1", freq="Q")] == 10.0
    # 2027Q1 is missing, so the windows that include it are NaN.
    assert pd.isna(result.loc["A", pd.Period("2026Q2", freq="Q")])
    assert pd.Period("2027Q1", freq="Q") in result.columns


def test_holdings_are_matched_on_an_identifier_both_funds_give():
    holdings = pd.DataFrame(
        {
            "Weight": [0.3, 0.2, 0.1, 0.4, 0.5, 0.25, 0.2, 0.05, 0.6, 0.4],
            "Name": [
                "Pool 5%",
                "Pool 5%",
                "Apple",
                "Ferrari",
                "Pool 5%",
                "Pool 5%",
                "Apple",
            ]
            + ["Ferrari", "Ferrari", "Pool 5%"],
            "ISIN": ["", "", "", "", "US31371AAA11", "US31371BBB22", "US0378331005"]
            + ["NL0011585146", "NL0011585146", ""],
            "CUSIP": ["31371AAA1", "31371BBB2", "", "", "31371AAA1", "31371BBB2", ""]
            + ["N3167Y103", "", ""],
        },
        index=pd.MultiIndex.from_tuples(
            [("BND", ""), ("BND", ""), ("BND", "AAPL"), ("BND", "RACE")]
            + [("AGG", ""), ("AGG", ""), ("AGG", "AAPL"), ("AGG", "RACE.MI")]
            + [("IWDA", "2FE.DE"), ("IWDA", "")],
            names=[None, "Asset"],
        ),
    )

    labels = list(helpers.match_holdings(holdings))

    # The pools share a name but not a CUSIP, so each is its own holding, the same one in
    # BND (by CUSIP) and AGG (by ISIN); Apple matches on its symbol, as only AGG has an ISIN;
    # Ferrari matches on its ISIN under three tickers; a pool without any identifier keeps
    # its name.
    assert labels[0] == labels[4] == "Pool 5% (31371AAA1)"
    assert labels[1] == labels[5] == "Pool 5% (31371BBB2)"
    assert labels[2] == labels[6] == "AAPL"
    assert labels[7] == labels[8] == "RACE.MI"
    assert labels[3] == "RACE"
    assert labels[9] == "Pool 5%"


def _quarterly_statement(reported):
    """A statement of 2024Q1 to 2025Q4 in which each ticker reports the given quarters."""
    columns = pd.period_range("2024Q1", "2025Q4", freq="Q")
    return pd.DataFrame(
        {
            (ticker, "Interest Expense"): [
                1.0 if str(column) in quarters else np.nan for column in columns
            ]
            for ticker, quarters in reported.items()
        },
        index=columns,
    ).T


def test_reporting_spans_follow_how_often_each_ticker_reports():
    every_quarter = [f"{year}Q{q}" for year in (2024, 2025) for q in range(1, 5)]
    statement = _quarterly_statement(
        {
            "QUARTERLY": every_quarter,
            "HALF_YEARLY": ["2024Q2", "2024Q4", "2025Q2", "2025Q4"],
            "IRREGULAR": ["2024Q1", "2024Q4", "2025Q1", "2025Q3"],
            "ONE_MISSING": [q for q in every_quarter if q != "2025Q2"],
            "ONCE": ["2025Q4"],
        }
    )

    spans = helpers.get_reporting_spans(statement)

    assert spans.loc["QUARTERLY"].dropna().tolist() == [1.0] * 7
    assert spans.loc["HALF_YEARLY"].dropna().tolist() == [2.0] * 3
    assert spans.loc["IRREGULAR"].dropna().tolist() == [3.0, 1.0, 2.0]
    assert spans.loc["ONE_MISSING"].dropna().tolist() == [1.0] * 4 + [2.0, 1.0]
    assert spans.loc["ONCE"].isna().all()
    # How often each reports: a missing filing leaves a quarterly reporter quarterly.
    assert spans.median(axis=1).to_dict() == pytest.approx(
        {
            "HALF_YEARLY": 2.0,
            "IRREGULAR": 2.0,
            "ONCE": np.nan,
            "ONE_MISSING": 1.0,
            "QUARTERLY": 1.0,
        },
        nan_ok=True,
    )


def test_reporting_spans_need_periods_as_columns():
    statement = pd.DataFrame(
        [[1.0, 2.0]],
        index=pd.MultiIndex.from_tuples([("A", "Revenue")]),
        columns=["2024", "2025"],
    )

    assert helpers.get_reporting_spans(statement).isna().all().all()


def test_common_size_statement_has_no_shares_of_a_base_that_is_not_positive():
    index = pd.MultiIndex.from_product([["AAA"], ["Net Income"]])
    statement = pd.DataFrame([[10.0, 10.0, 10.0, 10.0]], index=index, columns=range(4))
    base = pd.DataFrame([[200.0, 0.0, -50.0, np.nan]], index=["AAA"], columns=range(4))

    shares = helpers.common_size_statement(statement, base)

    assert shares.iloc[0, 0] == 0.05
    assert shares.iloc[0, 1:].isna().all()


def test_latest_period_values_takes_the_latest_period_of_each_ticker():
    """A ticker that has not reported the newest period is shown with its own latest one."""
    periods = pd.period_range("2025Q1", periods=3, freq="Q")
    statement = pd.DataFrame(
        [[1.0, 2.0, 3.0], [10.0, 20.0, np.nan], [5.0, np.nan, np.nan]],
        index=pd.MultiIndex.from_tuples(
            [("AAA", "Revenue"), ("BBB", "Revenue"), ("BBB", "Net Income")]
        ),
        columns=periods,
    )

    values, latest = helpers.latest_period_values(statement)

    assert latest == {"AAA": periods[2], "BBB": periods[1]}
    assert values.iloc[:, 0].tolist()[0] == 3.0
    assert values.loc[("BBB", "Revenue")].iloc[0] == 20.0
    assert np.isnan(values.loc[("BBB", "Net Income")].iloc[0])


def test_latest_period_values_without_data_is_empty():
    statement = pd.DataFrame(
        [[np.nan, np.nan]],
        index=pd.MultiIndex.from_tuples([("AAA", "Revenue")]),
        columns=pd.period_range("2025Q1", periods=2, freq="Q"),
    )

    values, latest = helpers.latest_period_values(statement)

    assert values.empty
    assert latest == {}


def test_slice_periods_sorts_periods_that_come_out_of_order():
    """Frames built from statements covering different periods can hold their periods out of order."""
    periods = pd.PeriodIndex(["2022", "2023", "2021"], freq="Y")
    frame = pd.DataFrame([[2.0, 3.0, 1.0]], columns=periods)

    sliced = helpers.slice_periods(frame, "2020-01-01", "2022-12-31")

    assert list(sliced.columns) == list(pd.PeriodIndex(["2021", "2022"], freq="Y"))
    assert sliced.iloc[0].tolist() == [1.0, 2.0]
    assert list(helpers.slice_periods(frame, None, None).columns) == sorted(periods)


def test_calculate_each_leaves_out_only_the_names_without_a_result(caplog):
    def calculate(name):
        if name == "B":
            raise ValueError("it has no data.")
        return name * 2

    with caplog.at_level("WARNING"):
        result = helpers.calculate_each(["A", "B", "C"], calculate, "sign bias test")

    assert result == {"A": "AA", "C": "CC"}
    assert "No sign bias test for B, which is left out: it has no data." in caplog.text
    # The MCP server names it beside the answer, which it still caches.
    assert MISSING_DATA_PATTERN.search(caplog.records[-1].getMessage())
    assert not qualifies_answer(caplog.records[-1])


def test_calculate_each_raises_when_nothing_has_a_result_or_the_call_is_wrong(
    monkeypatch,
):
    def without_data(name):
        raise ValueError(f"{name} has no data.")

    with pytest.raises(ValueError, match="A has no data"):
        helpers.calculate_each(["A", "B"], without_data, "test")

    def mistaken(name):
        if name == "B":
            raise error_model.InvalidArgumentError("alpha")
        return 1

    with pytest.raises(error_model.InvalidArgumentError):
        helpers.calculate_each(["A", "B"], mistaken, "test")

    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")
    with pytest.raises(ZeroDivisionError):
        helpers.calculate_each([1, 0], lambda value: 1 / value, "test")


def test_add_target_changes_handles_empty_object_dates():
    empty = pd.DataFrame(columns=["Date", "Analyst Company", "Price Target"])

    result = helpers.add_target_changes(empty)

    assert result.empty
    assert list(result.columns) == [
        "Date",
        "Analyst Company",
        "Price Target",
        "Previous Target",
        "Previous Date",
        "Target Change",
    ]
    assert pd.api.types.is_string_dtype(result["Previous Date"])
    assert "Previous Date" not in empty.columns
