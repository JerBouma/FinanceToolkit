"""Yahoo Finance Model Tests"""

import logging
import time
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from financetoolkit import yfinance_model
from financetoolkit.utilities import error_model
from financetoolkit.yfinance_model import get_reported_currencies


def metadata_ticker(meta: dict | Exception):
    """A stand-in for yfinance.Ticker whose chart metadata is the given dict or raises the given error."""

    class MetadataTicker:
        requested: list[str] = []

        def __init__(self, ticker):
            MetadataTicker.requested.append(ticker)

        def get_history_metadata(self, repair):
            assert repair is False
            if isinstance(meta, Exception):
                raise meta
            return dict(meta)

    return MetadataTicker


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(yfinance_model, "get_active_cache", lambda: None)


@pytest.mark.parametrize("timezone", ["Asia/Tokyo", "America/Los_Angeles", "UTC"])
def test_statistics_dates_are_the_exchange_dates_on_any_machine(monkeypatch, timezone):
    # 21:00 in New York on 14 November 2023 is already 15 November in Tokyo.
    meta = {
        "currency": "USD",
        "firstTradeDate": 1700010000,
        "regularMarketTime": 1700010000,
        "gmtoffset": -18000,
    }
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(meta))
    monkeypatch.setenv("TZ", timezone)
    time.tzset()

    try:
        statistics = yfinance_model.get_historical_statistics("AAPL")
    finally:
        monkeypatch.undo()
        time.tzset()

    assert statistics["First Trade Date"] == "2023-11-14"
    assert statistics["Regular Market Time"] == "2023-11-14"


def test_statistics_dates_given_as_exchange_timestamps(monkeypatch):
    # yfinance 1.6 and newer give the dates as timestamps in the exchange's time zone.
    meta = {
        "currency": "USD",
        "firstTradeDate": pd.Timestamp("1980-12-12 09:30", tz="America/New_York"),
        "regularMarketTime": pd.Timestamp("2023-11-14 21:00", tz="America/New_York"),
        "gmtoffset": -18000,
    }
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(meta))

    statistics = yfinance_model.get_historical_statistics("AAPL")

    assert statistics["First Trade Date"] == "1980-12-12"
    assert statistics["Regular Market Time"] == "2023-11-14"
    assert statistics["Currency"] == "USD"


class WindowsDatetime(yfinance_model.datetime):
    """A datetime that, as on Windows, cannot convert a timestamp before 1970."""

    @classmethod
    def fromtimestamp(cls, timestamp, tz=None):
        if timestamp < 0:
            raise OSError(22, "Invalid argument")
        return super().fromtimestamp(timestamp, tz=tz)


def test_statistics_of_a_stock_first_traded_before_1970(monkeypatch):
    # KO's first trade date as Yahoo Finance reports it: 09:30 in New York on 2 January 1962.
    meta = {
        "currency": "USD",
        "firstTradeDate": -252322200,
        "regularMarketTime": 1700010000,
        "gmtoffset": -18000,
    }
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(meta))
    monkeypatch.setattr(yfinance_model, "datetime", WindowsDatetime)

    statistics = yfinance_model.get_historical_statistics("KO")

    assert statistics["First Trade Date"] == "1962-01-02"
    assert statistics["Regular Market Time"] == "2023-11-14"


def test_statistics_of_a_ticker_that_times_out_are_empty(monkeypatch):
    from curl_cffi.requests.exceptions import Timeout

    monkeypatch.setattr(
        yfinance_model.yf, "Ticker", metadata_ticker(Timeout("Operation timed out"))
    )
    failures = error_model.get_request_failures()

    assert yfinance_model.get_historical_statistics("AAPL").empty
    assert error_model.get_request_failures() == failures + 1


def test_a_statement_of_an_invalid_ticker_is_empty_rather_than_an_error(monkeypatch):
    # NOSUCHTKR123 has the shape of an ISIN, which yfinance rejects when the ticker is created (it
    # raises ValueError before any price or statement request). The statement documents an empty
    # frame for an invalid ticker, as the other requests of this module give.
    def invalid_ticker(symbol):
        raise ValueError(f"Invalid ISIN number: {symbol}")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", invalid_ticker)
    failures = error_model.get_request_failures()

    assert yfinance_model.get_financial_statement("NOSUCHTKR123", "income").empty
    assert error_model.get_request_failures() == failures + 1


def test_statistics_keep_their_labels_and_types(monkeypatch):
    # The metadata of AAPL as Yahoo Finance reports it, with fields the statistics leave out.
    meta = {
        "currency": "USD",
        "symbol": "AAPL",
        "exchangeName": "NMS",
        "fullExchangeName": "NasdaqGS",
        "instrumentType": "EQUITY",
        "firstTradeDate": 345479400,
        "regularMarketTime": 1795554001,
        "hasPrePostMarketData": True,
        "gmtoffset": -18000,
        "timezone": "EST",
        "exchangeTimezoneName": "America/New_York",
        "regularMarketPrice": 276.97,
    }
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(meta))

    statistics = yfinance_model.get_historical_statistics("AAPL")

    assert statistics.to_dict() == {
        "Currency": "USD",
        "Symbol": "AAPL",
        "Exchange Name": "NMS",
        "Instrument Type": "EQUITY",
        "First Trade Date": "1980-12-12",
        "Regular Market Time": "2026-11-24",
        "GMT Offset": -18000,
        "Timezone": "EST",
        "Exchange Timezone Name": "America/New_York",
    }
    assert statistics.dtype == object


def test_statistics_of_a_currency_pair_are_requested_as_yahoo_finance_writes_it(
    monkeypatch,
):
    ticker = metadata_ticker({"currency": "USD", "symbol": "EURUSD=X"})
    monkeypatch.setattr(yfinance_model.yf, "Ticker", ticker)

    yfinance_model.get_historical_statistics("EURUSD")

    assert ticker.requested == ["EURUSD=X"]


@pytest.mark.parametrize(
    "error",
    [
        # yfinance's answer to a symbol Yahoo Finance does not know, such as "Portfolio".
        KeyError("exchangeTimezoneName"),
        yfinance_model.yf.exceptions.YFRateLimitError(),
    ],
    ids=["unknown symbol", "rate limit"],
)
def test_statistics_yahoo_finance_cannot_give_are_a_failed_request(monkeypatch, error):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(error))
    failures = error_model.get_request_failures()

    assert yfinance_model.get_historical_statistics("Portfolio").empty
    assert error_model.get_request_failures() == failures + 1


def test_statistics_with_a_broken_cache_database_are_a_failed_request(
    monkeypatch, caplog
):
    import peewee

    monkeypatch.setattr(
        yfinance_model.yf,
        "Ticker",
        metadata_ticker(peewee.OperationalError("no such table: _kv")),
    )
    failures = error_model.get_request_failures()

    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert yfinance_model.get_historical_statistics("AAPL").empty

    assert error_model.get_request_failures() == failures + 1
    assert "no such table: _kv" in caplog.text


def test_statistics_mute_the_log_of_yfinance(monkeypatch, caplog):
    class LoggingTicker:
        def __init__(self, ticker):
            pass

        def get_history_metadata(self, repair):  # noqa: ARG002
            logging.getLogger("yfinance").error("$PORTFOLIO: possibly delisted")
            raise KeyError("exchangeTimezoneName")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", LoggingTicker)

    with caplog.at_level("DEBUG"):
        assert yfinance_model.get_historical_statistics("Portfolio").empty

    assert "possibly delisted" not in caplog.text

    # Outside the call the log of yfinance is written again.
    with caplog.at_level("DEBUG"):
        logging.getLogger("yfinance").error("$XYZ: possibly delisted")
    assert "$XYZ: possibly delisted" in caplog.text


def test_statistics_are_cached(monkeypatch):
    stored = {}

    class Cache:
        def get(self, **kwargs):
            return stored.get(kwargs["entity"])

        def set(self, **kwargs):
            stored[kwargs["entity"]] = kwargs["data"]

    ticker = metadata_ticker({"currency": "EUR", "symbol": "ASML.AS"})
    monkeypatch.setattr(yfinance_model, "get_active_cache", Cache)
    monkeypatch.setattr(yfinance_model.yf, "Ticker", ticker)

    first = yfinance_model.get_historical_statistics("ASML.AS")
    second = yfinance_model.get_historical_statistics("ASML.AS")

    assert first.equals(second)
    assert ticker.requested == ["ASML.AS"]


def test_a_curl_timeout_from_yfinance_is_no_data(monkeypatch):
    """yfinance's curl_cffi transport raises its own errors, which are OSErrors."""
    from curl_cffi.requests.exceptions import Timeout

    class SlowTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_balance_sheet(self, freq):  # noqa: ARG002
            raise Timeout("Operation timed out")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", SlowTicker)

    assert yfinance_model.get_financial_statement("AAPL", statement="balance").empty


def test_a_currency_pair_is_requested_as_yahoo_finance_writes_it(monkeypatch):
    requested = []

    class FakeTicker:
        def __init__(self, ticker):
            requested.append(ticker)

        def history(self, **kwargs):  # noqa: ARG002
            raise OSError("offline")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)

    yfinance_model.get_historical_data("EURUSD", start="2025-01-01", end="2025-01-31")

    assert requested == ["EURUSD=X"]


def apple_balance_sheet():
    """A Yahoo Finance balance sheet with Apple's September fiscal year ends."""
    import pandas as pd

    return pd.DataFrame(
        {
            pd.Timestamp("2023-09-30"): [352583e6, 29965e6],
            pd.Timestamp("2022-09-24"): [352755e6, 23646e6],
            pd.Timestamp("2021-09-25"): [351002e6, 34940e6],
        },
        index=["TotalAssets", "CashAndCashEquivalents"],
    )


@pytest.mark.parametrize("quarter", [False, True])
def test_the_yahoo_period_end_dates_are_the_fiscal_period_ends(monkeypatch, quarter):
    import pandas as pd

    from financetoolkit import normalization_model
    from financetoolkit.helpers import determine_period_end_dates

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_balance_sheet(self, freq):  # noqa: ARG002
            return apple_balance_sheet()

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "USD", "lastFiscalYearEnd": ""},
    )

    statement = yfinance_model.get_financial_statement(
        "AAPL", statement="balance", quarter=quarter
    )

    # Labelled with calendar periods, while the row keeps the dates Yahoo Finance reported.
    expected_labels = (
        ["2023Q3", "2022Q3", "2021Q3"] if quarter else ["2023", "2022", "2021"]
    )
    assert [str(period) for period in statement.columns] == expected_labels
    assert statement.loc["periodEndDate"].tolist() == [
        "2023-09-30",
        "2022-09-24",
        "2021-09-25",
    ]

    statistics = yfinance_model.get_statistics_statement(
        "AAPL", periods=statement.columns, financial_statement=statement
    )

    assert statistics.loc["financialCurrency"].tolist() == ["USD"] * 3

    # Normalized as the Toolkit normalizes the Yahoo Finance statistics.
    statistics_format = normalization_model.read_normalization_file("statistics_yf")
    normalized = normalization_model.convert_financial_statements(
        financial_statements=pd.concat({"AAPL": statistics}, axis=0),
        statement_format=statistics_format,
        adjust_financial_statements=False,
    )

    period_end_dates = determine_period_end_dates(
        periods=normalized.columns,
        tickers=["AAPL"],
        quarter=quarter,
        statistics_statement=normalized,
    )

    assert period_end_dates.loc["AAPL"].dt.strftime("%Y-%m-%d").tolist() == [
        "2021-09-25",
        "2022-09-24",
        "2023-09-30",
    ]


def test_a_yahoo_statement_without_period_end_dates_leaves_the_statistic_out(
    monkeypatch,
):
    import pandas as pd

    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "USD", "lastFiscalYearEnd": ""},
    )
    periods = pd.PeriodIndex(["2023", "2022"], freq="Y")

    statistics = yfinance_model.get_statistics_statement(
        "AAPL",
        periods=periods,
        financial_statement=pd.DataFrame(
            {period: [1.0] for period in periods}, index=["TotalAssets"]
        ),
    )

    assert statistics.index.tolist() == ["financialCurrency"]

    # Without a reporting currency the period end dates still make a statistics statement.
    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "", "lastFiscalYearEnd": ""},
    )
    statement = pd.DataFrame(
        {periods[0]: ["2023-09-30"], periods[1]: ["2022-09-24"]},
        index=["periodEndDate"],
    )

    statistics = yfinance_model.get_statistics_statement(
        "AAPL", periods=periods, financial_statement=statement
    )

    assert statistics.loc["periodEndDate"].tolist() == ["2023-09-30", "2022-09-24"]


@pytest.mark.parametrize("meta", [{}, {"chart": None, "gmtoffset": "x"}])
def test_statistics_from_an_unexpected_answer_are_empty(monkeypatch, meta):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", metadata_ticker(meta))

    assert yfinance_model.get_historical_statistics("AAPL").empty


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'sklearn'"),
        ImportError(
            "Price repair (repair=True) requires scikit-learn. "
            "Install with: pip install 'yfinance[repair]'"
        ),
    ],
)
def test_prices_come_unrepaired_without_the_repair_extra(monkeypatch, error):
    import pandas as pd

    repairs = []

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, repair, **kwargs):  # noqa: ARG002
            repairs.append(repair)
            if repair:
                # Older yfinance versions fail on the scikit-learn import, newer ones
                # check for the 'repair' extra up front and raise an ImportError.
                raise error
            return pd.DataFrame(
                {
                    "Open": 1.0,
                    "High": 1.0,
                    "Low": 1.0,
                    "Close": [1.0, 2.0],
                    "Volume": 1,
                },
                index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)

    data = yfinance_model.get_historical_data(
        "ASML.AS", start="2025-01-02", end="2025-01-03"
    )

    assert repairs == [True, False]
    assert not data.empty


def test_unrepaired_prices_hold_the_whole_dividend_in_the_return(monkeypatch):
    import pandas as pd

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, repair, **kwargs):  # noqa: ARG002
            if repair:
                raise ModuleNotFoundError("No module named 'sklearn'")
            # Imperial Brands in pence around its ex-dividend date of 2024-02-15: Yahoo
            # Finance's unrepaired adjusted close holds 0.5182p of the 51.82p dividend.
            close = [1888.0, 1890.5, 1830.0, 1844.5]
            dividends = [0.0, 0.0, 51.82, 0.0]
            return pd.DataFrame(
                {
                    "Open": close,
                    "High": close,
                    "Low": close,
                    "Close": close,
                    "Adj Close": [c * (1 - 0.5182 / 1890.5) for c in close[:2]]
                    + close[2:],
                    "Volume": 1,
                    "Dividends": dividends,
                },
                index=pd.to_datetime(
                    ["2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16"]
                ),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)

    data = yfinance_model.get_historical_data(
        "IMB.L", start="2024-02-13", end="2024-02-16"
    )

    assert data["Return"].iloc[2] == pytest.approx(1830.0 / (1890.5 - 51.82) - 1)
    assert data["Return"].iloc[1] == pytest.approx(1890.5 / 1888.0 - 1)


def test_a_52_53_week_company_is_labelled_and_dated_as_from_fmp(monkeypatch):
    import pandas as pd

    from financetoolkit import normalization_model
    from financetoolkit.helpers import (
        convert_period_end_dates_to_calendar_periods,
        determine_availability_dates,
        determine_period_end_dates,
    )

    # Yahoo Finance reports Home Depot's quarters ending 4 May, 3 August, 2 November 2025
    # and 1 February 2026 at the end of the month before.
    yahoo_dates = ["2026-01-31", "2025-10-31", "2025-07-31", "2025-04-30"]
    fmp_dates = ["2026-02-01", "2025-11-02", "2025-08-03", "2025-05-04"]

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_income_stmt(self, freq):  # noqa: ARG002
            return pd.DataFrame(
                {pd.Timestamp(date): [1.0] for date in yahoo_dates},
                index=["TotalRevenue"],
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "USD", "lastFiscalYearEnd": "2026-02-01"},
    )

    statement = yfinance_model.get_financial_statement(
        "HD", statement="income", quarter=True
    )
    fmp_labels = convert_period_end_dates_to_calendar_periods(
        pd.to_datetime(fmp_dates), quarter=True
    )

    assert list(statement.columns) == list(fmp_labels)
    assert [str(period) for period in statement.columns] == [
        "2025Q4",
        "2025Q3",
        "2025Q2",
        "2025Q1",
    ]

    statistics = yfinance_model.get_statistics_statement(
        "HD", periods=statement.columns, financial_statement=statement
    )

    # The quarter ending in the month the fiscal year ends closes the fiscal year.
    assert statistics.loc["period"].tolist() == ["Q4", "Q3", "Q2", "Q1"]

    normalized = normalization_model.convert_financial_statements(
        financial_statements=pd.concat({"HD": statistics}, axis=0),
        statement_format=normalization_model.read_normalization_file("statistics_yf"),
        adjust_financial_statements=False,
    )
    period_ends = determine_period_end_dates(
        periods=normalized.columns,
        tickers=["HD"],
        quarter=True,
        statistics_statement=normalized,
    )
    availability = determine_availability_dates(
        period_ends, statistics_statement=normalized
    )

    # Yahoo Finance reports no filing dates, so no period has a point-in-time date.
    assert availability.loc["HD"].isna().all()


def test_reported_currencies_are_those_of_the_figures(monkeypatch, caplog):
    def figure(date, currency):
        return {"asOfDate": date, "currencyCode": currency}

    class Client:
        def get_raw_json(self, url, params):
            assert url.endswith("/YPF") and params["symbol"] == "YPF"
            return {
                "timeseries": {
                    "result": [
                        {
                            "meta": {"type": ["annualTotalAssets"]},
                            "annualTotalAssets": [
                                None,
                                figure("2022-12-31", "ARS"),
                                figure("2023-12-31", "USD"),
                            ],
                        },
                        {"meta": {"type": ["quarterlyTotalAssets"]}},
                    ]
                }
            }

    monkeypatch.setattr(yfinance_model, "YfData", Client)
    currencies = get_reported_currencies("YPF")
    assert currencies == {"annual": {"2022-12-31": "ARS", "2023-12-31": "USD"}}

    class Unreachable:
        def get_raw_json(self, url, params):
            raise OSError("timeout")

    monkeypatch.setattr(yfinance_model, "YfData", Unreachable)
    assert get_reported_currencies("YPF") is None

    # The quote summary names one currency for the company, and not always the right one.
    monkeypatch.setattr(yfinance_model, "get_reported_currencies", lambda _: currencies)
    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "ARS", "lastFiscalYearEnd": ""},
    )
    periods = pd.PeriodIndex(["2021", "2022", "2023", "2024"], freq="Y")
    statement = pd.DataFrame(
        [[f"{period}-12-31" for period in periods]],
        index=["periodEndDate"],
        columns=periods,
    )
    statistics = yfinance_model.get_statistics_statement("YPF", periods, statement)
    assert statistics.loc["financialCurrency"].tolist() == ["ARS", "ARS", "USD", "USD"]

    # Without the end of the periods, the latest currency.
    statistics = yfinance_model.get_statistics_statement("YPF", periods)
    assert statistics.loc["financialCurrency"].eq("USD").all()

    # The quarters have the currency of their own figures.
    currencies["quarterly"] = {"2022-12-31": "USD"}
    quarters = pd.PeriodIndex(["2022Q4"], freq="Q")
    statistics = yfinance_model.get_statistics_statement("YPF", quarters)
    assert statistics.loc["financialCurrency"].tolist() == ["USD"]
    statistics = yfinance_model.get_statistics_statement("YPF", periods, statement)
    assert statistics.loc["financialCurrency"].tolist() == ["ARS", "ARS", "USD", "USD"]

    # Without an answer the currency of the company, with a warning that it can be wrong.
    monkeypatch.setattr(yfinance_model, "get_reported_currencies", lambda _: None)
    statistics = yfinance_model.get_statistics_statement("YPF", periods)
    assert statistics.loc["financialCurrency"].eq("ARS").all()
    assert "The currency of the figures of YPF could not be retrieved" in caplog.text


def test_a_yearly_yahoo_statement_is_a_full_fiscal_year(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(
        yfinance_model,
        "get_company_information",
        lambda _: {"financialCurrency": "USD", "lastFiscalYearEnd": "2025-09-27"},
    )
    periods = pd.PeriodIndex(["2025", "2024"], freq="Y")
    statement = pd.DataFrame(
        {periods[0]: ["2025-09-30"], periods[1]: ["2024-09-30"]},
        index=["periodEndDate"],
    )

    statistics = yfinance_model.get_statistics_statement(
        "AAPL", periods=periods, financial_statement=statement
    )

    assert statistics.loc["period"].tolist() == ["FY", "FY"]


def test_futures_without_daily_bars_are_built_from_hourly_bars(monkeypatch):
    import pandas as pd

    intervals = []

    class FakeTicker:
        def __init__(self, ticker):
            pass

        def history(self, interval, **kwargs):  # noqa: ARG002
            intervals.append(interval)
            if interval == "1d":
                # Only the latest bar, as Yahoo Finance answers for TTF=F.
                return pd.DataFrame(
                    {
                        "Open": 87.0,
                        "High": 87.0,
                        "Low": 81.0,
                        "Close": [82.33],
                        "Volume": 1,
                    },
                    index=pd.DatetimeIndex(["2026-11-09"], tz="America/New_York"),
                )
            return pd.DataFrame(
                {
                    "Open": [31.0, 31.5, 32.0, 43.0, 44.0],
                    "High": [31.6, 32.1, 32.2, 44.0, 45.0],
                    "Low": [30.9, 31.4, 31.9, 42.9, 43.5],
                    "Close": [31.5, 32.0, 31.975, 44.0, 43.45],
                    "Volume": [10, 20, 30, 40, 50],
                },
                index=pd.DatetimeIndex(
                    [
                        "2026-02-27 03:00",
                        "2026-02-27 09:00",
                        "2026-02-27 11:00",
                        "2026-03-02 03:00",
                        "2026-03-02 11:00",
                    ],
                    tz="America/New_York",
                ),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FakeTicker)

    data = yfinance_model.get_historical_data(
        "TTF=F", start="2026-02-27", end="2026-03-02"
    )

    assert intervals == ["1d", "1h"]
    # A bar per exchange day: the first open, the highest high, the lowest low, the last
    # trade as the close and the volume summed.
    assert list(data.index.astype(str)) == ["2026-02-27", "2026-03-02"]
    assert list(data["Close"]) == [31.975, 43.45]
    assert list(data["Open"]) == [31.0, 43.0]
    assert list(data["High"]) == [32.2, 45.0]
    assert list(data["Low"]) == [30.9, 42.9]
    assert list(data["Volume"]) == [60, 90]


@pytest.mark.parametrize("locks", [1, 2])
def test_a_locked_cache_database_is_retried_once_then_a_failed_download(
    monkeypatch, locks
):
    """
    yfinance's SQLite caches are shared by the download threads, so one of them can find a
    database locked by another: the download is tried once more and a second lock counts as
    a failed download rather than an error that ends the calculation.
    """
    import sqlite3

    import pandas as pd
    import peewee

    attempts = []

    class LockedTicker:
        def __init__(self, ticker):
            pass

        def history(self, **kwargs):  # noqa: ARG002
            attempts.append(1)
            if len(attempts) <= locks:
                error = (
                    peewee.OperationalError if locks == 1 else sqlite3.OperationalError
                )
                raise error("database is locked")
            return pd.DataFrame(
                {
                    "Open": 1.0,
                    "High": 1.0,
                    "Low": 1.0,
                    "Close": [1.0, 2.0],
                    "Volume": 1,
                },
                index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", LockedTicker)

    data = yfinance_model.get_historical_data(
        "ASML.AS", start="2025-01-02", end="2025-01-03"
    )

    assert len(attempts) == 2
    assert data.empty == (locks == 2)


def test_a_locked_cache_database_leaves_a_statement_empty(monkeypatch):
    import peewee

    class LockedTicker:
        def __init__(self, ticker):
            pass

        def get_balance_sheet(self, freq):  # noqa: ARG002
            raise peewee.OperationalError("database is locked")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", LockedTicker)

    assert yfinance_model.get_financial_statement("AAPL", statement="balance").empty


@pytest.mark.parametrize(
    ("message", "retried"),
    [
        ("database is busy", True),
        ("no such table: _kv", False),
        ("attempt to write a readonly database", False),
        ("disk I/O error", False),
    ],
)
def test_only_a_locked_cache_database_is_retried(monkeypatch, caplog, message, retried):
    """
    A lock or busy database is passing and tried once more; a missing table, a read-only file
    or a disk error is lasting, so it is reported with yfinance's own text and not retried.
    """
    import peewee

    attempts = []

    class BrokenTicker:
        def __init__(self, ticker):
            pass

        def history(self, **kwargs):  # noqa: ARG002
            attempts.append(1)
            raise peewee.OperationalError(message)

    monkeypatch.setattr(yfinance_model.yf, "Ticker", BrokenTicker)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        data = yfinance_model.get_historical_data(
            "ASML.AS", start="2025-01-02", end="2025-01-03"
        )

    assert data.empty
    assert len(attempts) == (2 if retried else 1)
    assert ("yfinance's cache database could not be used" in caplog.text) != retried
    if not retried:
        assert message in caplog.text


def test_a_broken_cache_database_is_reported_once_per_call(monkeypatch, caplog):
    import peewee

    from financetoolkit import historical_model

    class BrokenTicker:
        def __init__(self, ticker):
            pass

        def history(self, **kwargs):  # noqa: ARG002
            raise peewee.OperationalError("no such table: _kv")

        def get_balance_sheet(self, freq):  # noqa: ARG002
            raise peewee.OperationalError("no such table: _kv")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", BrokenTicker)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        historical_model.get_historical_data(
            ["ASML.AS", "SAP.DE", "AIR.PA"],
            enforce_source="YahooFinance",
            start="2025-01-02",
            end="2025-01-03",
            sleep_timer=False,
        )

    assert caplog.text.count("yfinance's cache database could not be used") == 1

    # A statement reports the same fault.
    caplog.clear()
    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert yfinance_model.get_financial_statement("AAPL", statement="balance").empty
    assert "no such table: _kv" in caplog.text


def search_returning(quotes: list | Exception):
    """A stand-in for yfinance.Search whose quotes are the given list or which raises the given error."""

    class Search:
        queries: list[dict] = []

        def __init__(self, query, **kwargs):
            Search.queries.append({"query": query, **kwargs})
            if isinstance(quotes, Exception):
                raise quotes
            self.quotes = quotes

    return Search


def test_an_isin_is_converted_to_the_ticker_of_the_best_match(monkeypatch, caplog):
    search = search_returning([{"symbol": "AAPL", "exchange": "NMS"}])
    monkeypatch.setattr(yfinance_model.yf, "Search", search)

    with caplog.at_level("INFO", logger="financetoolkit"):
        assert yfinance_model.convert_isin_to_ticker("US0378331005") == "AAPL"

    assert search.queries[0]["query"] == "US0378331005"
    assert search.queries[0]["max_results"] == 1
    assert "Converted ISIN US0378331005 to ticker AAPL" in caplog.text


def test_a_ticker_is_not_searched_as_an_isin(monkeypatch):
    search = search_returning(AssertionError("A ticker is not searched."))
    monkeypatch.setattr(yfinance_model.yf, "Search", search)

    assert yfinance_model.convert_isin_to_ticker("AAPL") == "AAPL"
    assert yfinance_model.convert_isin_to_ticker("INVALID") == "INVALID"


def test_an_isin_without_a_match_is_returned_with_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(yfinance_model.yf, "Search", search_returning([]))

    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert yfinance_model.convert_isin_to_ticker("XS0000000000") == "XS0000000000"

    assert "Could not find a ticker for ISIN XS0000000000" in caplog.text


@pytest.mark.parametrize(
    ("error", "message", "failed_request"),
    [
        (OSError("Could not resolve host"), "Request failed for ISIN", True),
        (
            yfinance_model.yf.exceptions.YFRateLimitError(),
            "Request failed for ISIN",
            True,
        ),
        (KeyError("symbol"), "Could not parse response for ISIN", False),
    ],
    ids=["unreachable", "rate limit", "unexpected answer"],
)
def test_an_isin_that_cannot_be_searched_is_returned_with_a_warning(
    monkeypatch, caplog, error, message, failed_request
):
    monkeypatch.setattr(yfinance_model.yf, "Search", search_returning(error))
    failures = error_model.get_request_failures()

    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert yfinance_model.convert_isin_to_ticker("US0378331005") == "US0378331005"

    assert message in caplog.text
    assert error_model.get_request_failures() == failures + failed_request


def test_tickers_given_as_isins_are_converted_when_validated(monkeypatch):
    from financetoolkit.utilities import validation_model

    monkeypatch.setattr(
        yfinance_model.yf, "Search", search_returning([{"symbol": "ASML.AS"}])
    )

    tickers = validation_model.validate_toolkit_parameters(
        tickers=["NL0010273215", "AAPL"],
        start_date=None,
        end_date=None,
        risk_free_rate="10y",
        enforce_source=None,
        api_key="",
        intraday_period=None,
        benchmark_ticker=None,
    )

    assert tickers == ["ASML.AS", "AAPL"]


class OptionsTicker:
    """A stand-in for yfinance.Ticker with the options of one expiry date."""

    def __init__(self, ticker):
        self.ticker = ticker

    @property
    def options(self):
        return ("2026-12-18",)

    def option_chain(self, expiration_date):
        chain = pd.DataFrame({"contractSymbol": ["X"], "strike": [100.0]})
        return type(
            "Chain",
            (),
            {
                "calls": chain,
                "puts": chain.assign(strike=90.0),
                "underlying": {"regularMarketPrice": 101.5},
            },
        )()


def test_option_expiry_dates_and_chains_come_from_yahoo_finance(monkeypatch):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", OptionsTicker)

    assert yfinance_model.get_option_expiry_dates("AAPL") == ["2026-12-18"]

    calls, underlying_price = yfinance_model.get_option_chain("AAPL", "2026-12-18")
    puts, _ = yfinance_model.get_option_chain("AAPL", "2026-12-18", put_option=True)

    assert calls["strike"].tolist() == [100.0]
    assert puts["strike"].tolist() == [90.0]
    assert underlying_price == 101.5


def test_options_of_a_share_class_are_asked_with_a_dash(monkeypatch):
    asked = []

    class NamedTicker(OptionsTicker):
        def __init__(self, ticker):
            asked.append(ticker)
            super().__init__(ticker)

    monkeypatch.setattr(yfinance_model.yf, "Ticker", NamedTicker)
    yfinance_model.get_option_expiry_dates("BRK.B")
    yfinance_model.get_option_chain("BRK.B", "2026-12-18")

    assert asked == ["BRK-B", "BRK-B"]


@pytest.mark.parametrize(
    ("error", "failed_request"),
    [
        (OSError("Could not resolve host"), True),
        (ValueError("Expiration `2026-12-18` cannot be found."), False),
    ],
    ids=["unreachable", "no such expiry"],
)
def test_options_yahoo_finance_cannot_give_are_left_out(
    monkeypatch, caplog, error, failed_request
):
    class FailingTicker:
        def __init__(self, ticker):
            pass

        @property
        def options(self):
            raise error

        def option_chain(self, expiration_date):  # noqa: ARG002
            raise error

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FailingTicker)
    failures = error_model.get_request_failures()

    with caplog.at_level("INFO", logger="financetoolkit"):
        assert yfinance_model.get_option_expiry_dates("AAPL") == []
        chain, underlying_price = yfinance_model.get_option_chain("AAPL", "2026-12-18")

    assert chain.empty
    assert np.isnan(underlying_price)
    assert "Yahoo Finance has no options of AAPL" in caplog.text
    assert (
        "No options data is available for AAPL expiring on 2026-12-18, so it is left out"
        in caplog.text
    )
    assert error_model.get_request_failures() == failures + 2 * failed_request


def test_dividends_come_as_daily_periods(monkeypatch):
    dividends = pd.Series(
        [0.2, 0.25],
        index=pd.DatetimeIndex(["2023-05-01", "2023-08-01"], tz="America/New_York"),
    )
    requested = []

    class DividendTicker:
        def __init__(self, ticker):
            requested.append(ticker)

        def history(self, **_):
            return pd.DataFrame({"Dividends": dividends})

    monkeypatch.setattr(yfinance_model.yf, "Ticker", DividendTicker)

    result = yfinance_model.get_dividends("KO")

    assert requested == ["KO"]
    assert result.index.astype(str).tolist() == ["2023-05-01", "2023-08-01"]
    assert result.tolist() == [0.2, 0.25]


def test_dividends_yahoo_finance_cannot_give_are_empty(monkeypatch):
    class RateLimitedTicker:
        def __init__(self, ticker):
            pass

        def history(self, **_):
            raise yfinance_model.yf.exceptions.YFRateLimitError()

    monkeypatch.setattr(yfinance_model.yf, "Ticker", RateLimitedTicker)
    failures = error_model.get_request_failures()

    assert yfinance_model.get_dividends("KO").empty
    assert error_model.get_request_failures() == failures + 1


def test_a_muted_call_does_not_mute_a_concurrent_one(caplog):
    import threading

    muted, written = threading.Event(), threading.Event()

    def muted_call():
        with yfinance_model.quiet_yfinance():
            logging.getLogger("yfinance").error("muted call")
            muted.set()
            written.wait(timeout=5)

    thread = threading.Thread(target=muted_call)

    with caplog.at_level("DEBUG"):
        thread.start()
        muted.wait(timeout=5)
        logging.getLogger("yfinance").error("concurrent call")
        written.set()
        thread.join()

    assert "concurrent call" in caplog.text
    assert "muted call" not in caplog.text


def statement_ticker(rows: dict):
    """A stand-in for yfinance.Ticker whose income statement and balance sheet hold the rows."""
    dates = pd.to_datetime(["2023-12-31", "2024-12-31"])

    class StatementTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_income_stmt(self, freq):
            return pd.DataFrame(rows, index=dates).T

        def get_balance_sheet(self, freq):
            return pd.DataFrame(rows, index=dates).T

    return StatementTicker


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # SAP's 2024: restructuring left out of Yahoo's own line.
        (
            {
                "OperatingIncome": [8.0, 7808.0],
                "TotalOperatingIncomeAsReported": [6.0, 4665.0],
            },
            [6.0, 4665.0],
        ),
        # The reported figure where it is there, Yahoo's own line where it is not.
        (
            {
                "OperatingIncome": [8.0, 14022.0],
                "TotalOperatingIncomeAsReported": [np.nan, 9992.0],
            },
            [8.0, 9992.0],
        ),
        ({"TotalOperatingIncomeAsReported": [6.0, 9992.0]}, [6.0, 9992.0]),
        ({"OperatingIncome": [8.0, 14022.0]}, [8.0, 14022.0]),
    ],
    ids=["both", "partly reported", "only reported", "only yahoo"],
)
def test_operating_income_is_the_reported_figure_where_yahoo_has_it(
    monkeypatch, rows, expected
):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", statement_ticker(rows))

    income = yfinance_model.get_financial_statement("SAP.SG", "income")

    assert income.loc["OperatingIncome"].astype(float).tolist() == expected


def test_the_balance_sheet_keeps_its_rows(monkeypatch):
    rows = {
        "OperatingIncome": [8.0, 7808.0],
        "TotalOperatingIncomeAsReported": [6.0, 4665.0],
    }
    monkeypatch.setattr(yfinance_model.yf, "Ticker", statement_ticker(rows))

    balance = yfinance_model.get_financial_statement("SAP.SG", "balance")

    assert balance.loc["OperatingIncome"].astype(float).tolist() == [8.0, 7808.0]


def test_total_revenue_is_gross_profit_plus_cost_of_revenue_where_yahoo_omits_it():
    statement = pd.DataFrame(
        {"2025": [np.nan, 40.0, 60.0], "2024": [90.0, 30.0, 59.0]},
        index=["TotalRevenue", "GrossProfit", "CostOfRevenue"],
    )

    filled = yfinance_model.fill_total_revenue(statement, "AAPL")

    # The period Yahoo reports keeps its figure, only the missing one is derived.
    assert filled.loc["TotalRevenue"].tolist() == [100.0, 90.0]
    without_row = yfinance_model.fill_total_revenue(
        statement.drop(index="TotalRevenue"), "AAPL"
    )
    assert without_row.loc["TotalRevenue"].tolist() == [100.0, 89.0]


def test_total_revenue_stays_empty_without_a_gross_profit(caplog):
    statement = pd.DataFrame({"2025": [50.0]}, index=["OperatingRevenue"])

    filled = yfinance_model.fill_total_revenue(statement, "JPM")

    assert "TotalRevenue" not in filled.index
    assert "no total revenue for JPM" in caplog.text


class ShareCountTicker:
    """A stand-in for yfinance.Ticker with a balance sheet share count and a traded one."""

    def __init__(self, balance_sheet_shares, traded_shares):
        self.info = {"sharesOutstanding": traded_shares}
        self.balance_sheet = pd.DataFrame(
            {"2025": [balance_sheet_shares]}, index=["OrdinarySharesNumber"]
        )

    def get_balance_sheet(self, freq):
        return self.balance_sheet


def test_share_counts_come_from_the_balance_sheet_where_yahoo_omits_them():
    statement = pd.DataFrame({"2025": [100.0]}, index=["TotalRevenue"])

    filled = yfinance_model.fill_share_counts(
        statement, ShareCountTicker(1000.0, 1010.0), "yearly", "AAPL"
    )

    assert filled.loc["BasicAverageShares", "2025"] == 1000.0
    assert filled.loc["DilutedAverageShares", "2025"] == 1000.0


@pytest.mark.parametrize("traded_shares", [200.0, 1_500_000.0, None])
def test_share_counts_in_other_units_than_the_traded_shares_stay_empty(
    traded_shares, caplog
):
    statement = pd.DataFrame({"2025": [100.0]}, index=["TotalRevenue"])

    filled = yfinance_model.fill_share_counts(
        statement, ShareCountTicker(1000.0, traded_shares), "yearly", "TSM"
    )

    assert "BasicAverageShares" not in filled.index
    assert "does not match the traded shares" in caplog.text


def test_fill_absent_items_reports_none_as_zero_in_the_reported_periods():
    """Preferred stock and minority interest Yahoo Finance leaves out are 0 where the balance sheet is reported."""
    columns = pd.to_datetime(["2023-09-30", "2024-09-30", "2025-09-30"])
    statement = pd.DataFrame(
        [[1.0, 2.0, np.nan], [5.0, 6.0, 7.0]],
        index=["TotalAssets", "TotalDebt"],
        columns=columns,
    )

    filled = yfinance_model.fill_absent_items(statement, "balance")

    assert filled.loc["PreferredStock"].tolist()[:2] == [0.0, 0.0]
    assert np.isnan(filled.loc["PreferredStock"].iloc[2])
    assert filled.loc["MinorityInterest"].tolist()[:2] == [0.0, 0.0]
    assert "PreferredStock" not in statement.index


def test_fill_absent_items_keeps_the_gaps_of_a_company_that_reports_the_item():
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    statement = pd.DataFrame(
        [[1.0, 2.0], [np.nan, 10.0], [3.0, 4.0]],
        index=["TotalAssets", "MinorityInterest", "PreferredStock"],
        columns=columns,
    )

    filled = yfinance_model.fill_absent_items(statement, "balance")

    assert np.isnan(filled.loc["MinorityInterest"].iloc[0])
    assert filled.loc["PreferredStock"].tolist() == [3.0, 4.0]


def test_fill_absent_items_fills_the_preferred_dividends_of_the_cash_flow_statement():
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    statement = pd.DataFrame([[1.0, 2.0]], index=["OperatingCashFlow"], columns=columns)

    filled = yfinance_model.fill_absent_items(statement, "cashflow")

    assert filled.loc["PreferredStockDividendPaid"].tolist() == [0.0, 0.0]
    assert yfinance_model.fill_absent_items(statement, "income").equals(statement)


def test_fill_absent_items_leaves_an_item_empty_when_the_company_has_it_under_another_name():
    """A bank with preferred equity reported as another line keeps the item empty."""
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    balance = pd.DataFrame(
        [[1.0, 2.0], [5.0, 6.0]],
        index=["TotalAssets", "PreferredStockEquity"],
        columns=columns,
    )
    cash = pd.DataFrame(
        [[1.0, 2.0], [-5.0, -6.0]],
        index=["OperatingCashFlow", "PreferredStockPayments"],
        columns=columns,
    )

    assert (
        "PreferredStock"
        not in yfinance_model.fill_absent_items(balance, "balance").index
    )
    assert (
        "MinorityInterest" in yfinance_model.fill_absent_items(balance, "balance").index
    )
    assert (
        "PreferredStockDividendPaid"
        not in yfinance_model.fill_absent_items(cash, "cashflow").index
    )


def test_fill_absent_items_leaves_a_statement_with_duplicate_lines_as_it_is():
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    statement = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]], index=["TotalAssets", "TotalAssets"], columns=columns
    )

    assert yfinance_model.fill_absent_items(statement, "balance").equals(statement)


def test_fill_absent_items_does_not_take_an_item_it_filled_as_a_sign_of_another():
    """The preferred dividends filled with 0 do not make the preferred issuance count as reported."""
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    statement = pd.DataFrame([[1.0, 2.0]], index=["OperatingCashFlow"], columns=columns)

    filled = yfinance_model.fill_absent_items(statement, "cashflow")

    assert filled.loc["PreferredStockDividendPaid"].tolist() == [0.0, 0.0]
    assert filled.loc["NetPreferredStockIssuance"].tolist() == [0.0, 0.0]
    assert filled.loc["NetBusinessPurchaseAndSale"].tolist() == [0.0, 0.0]
    assert filled.loc["CommonStockIssuance"].tolist() == [0.0, 0.0]
    assert filled.loc["NetShortTermDebtIssuance"].tolist() == [0.0, 0.0]


def test_fill_absent_items_reports_the_research_and_the_working_capital_lines_a_company_does_not_have_as_0():
    """A company without research spending or prepaid assets gets 0 for them, as the other source reports."""
    columns = pd.to_datetime(["2023-09-30", "2024-09-30"])
    income = pd.DataFrame([[10.0, 12.0]], index=["TotalRevenue"], columns=columns)
    balance = pd.DataFrame([[5.0, 6.0]], index=["TotalAssets"], columns=columns)

    assert yfinance_model.fill_absent_items(income, "income").loc[
        "ResearchAndDevelopment"
    ].tolist() == [0.0, 0.0]

    filled = yfinance_model.fill_absent_items(balance, "balance")

    assert filled.loc["PrepaidAssets"].tolist() == [0.0, 0.0]
    assert filled.loc["Goodwill"].tolist() == [0.0, 0.0]


def test_fill_absent_items_keeps_the_goodwill_of_a_company_that_reports_it_combined_with_intangibles():
    columns = pd.to_datetime(["2023-09-30"])
    balance = pd.DataFrame(
        [[5.0], [2.0]],
        index=["TotalAssets", "GoodwillAndOtherIntangibleAssets"],
        columns=columns,
    )

    assert "Goodwill" not in yfinance_model.fill_absent_items(balance, "balance").index


def test_company_rows_take_the_first_field_that_holds_a_value_and_make_the_change_a_decimal(
    monkeypatch,
):
    information = {
        "AAPL": {
            "symbol": "AAPL",
            "longName": "Apple Inc.",
            "regularMarketPrice": 340.5,
            "regularMarketChangePercent": 1.25,
            "quoteType": "EQUITY",
        }
    }
    monkeypatch.setattr(
        yfinance_model, "get_info_of_ticker", lambda ticker: information.get(ticker, {})
    )

    quote, without_data = yfinance_model.get_company_rows(
        ["AAPL", "NOPE"], yfinance_model.QUOTE_FIELDS
    )

    assert without_data == ["NOPE"]
    assert list(quote.columns) == ["AAPL"]
    assert quote.loc["Price", "AAPL"] == 340.5
    assert quote.loc["Change %", "AAPL"] == 0.0125
    assert pd.isna(quote.loc["Year High", "AAPL"])
    assert list(quote.index) == [row for row, _ in yfinance_model.QUOTE_FIELDS]


def test_company_rows_mark_a_fund_so_the_portfolio_can_tell_it_from_a_stock(
    monkeypatch,
):
    information = {
        "SPY": {"symbol": "SPY", "longName": "SPDR S&P 500", "quoteType": "ETF"}
    }
    monkeypatch.setattr(
        yfinance_model, "get_info_of_ticker", lambda ticker: information.get(ticker, {})
    )

    profile, _ = yfinance_model.get_company_rows(["SPY"], yfinance_model.PROFILE_FIELDS)

    assert bool(profile.loc["isEtf", "SPY"]) is True
    assert bool(profile.loc["isFund", "SPY"]) is False


def test_company_rows_without_any_ticker_known_are_empty(monkeypatch):
    monkeypatch.setattr(yfinance_model, "get_info_of_ticker", lambda ticker: {})

    quote, without_data = yfinance_model.get_company_rows(
        ["NOPE"], yfinance_model.QUOTE_FIELDS
    )

    assert quote.empty
    assert without_data == ["NOPE"]


def test_company_rows_leave_a_ticker_that_could_not_be_reached_out_of_the_unknown_ones(
    monkeypatch,
):
    results = {
        "AAPL": {"symbol": "AAPL", "longName": "Apple"},
        "FAILED": None,
        "NOPE": {},
    }
    monkeypatch.setattr(
        yfinance_model, "get_info_of_ticker", lambda ticker: results[ticker]
    )

    quote, without_data = yfinance_model.get_company_rows(
        ["AAPL", "FAILED", "NOPE"], yfinance_model.QUOTE_FIELDS
    )

    assert list(quote.columns) == ["AAPL"]
    assert without_data == ["NOPE"]


class _IntradayTicker:
    """Hourly bars of the last three days in New York time, as Yahoo Finance gives them."""

    requested: ClassVar[list] = []

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, **parameters):
        self.requested.append((self.symbol, parameters))
        today = pd.Timestamp.now(tz="America/New_York").normalize()
        index = pd.date_range(
            today - pd.Timedelta(days=3), today, freq="h", inclusive="left"
        )
        return pd.DataFrame(
            {
                column: np.arange(len(index), dtype=float) + 1
                for column in ("Open", "High", "Low", "Close", "Volume")
            },
            index=index,
        )


def test_intraday_prices_of_yahoo_finance_are_in_utc(monkeypatch, caplog):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", _IntradayTicker)
    day = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    prices = yfinance_model.get_intraday_data("CLUSD", day, day, "1hour")

    # The commodity under Yahoo Finance's own symbol, one UTC day from its first hour.
    assert _IntradayTicker.requested[-1][0] == "CL=F"
    assert str(prices.index[0]) == f"{day} 00:00"
    assert len(prices) == 24
    assert {"Close", "Volume", "Return", "Cumulative Return"} <= set(prices.columns)

    # A range longer than Yahoo Finance keeps says from when the prices are.
    assert not yfinance_model.get_intraday_data("IBM", "2015-01-01", None, "5min").empty
    assert "keeps the 5min prices of the last 59 days" in caplog.text
    assert yfinance_model.get_intraday_data("IBM", None, None, "4hour").empty


def test_dividends_and_splits_of_yahoo_finance(monkeypatch):
    dates = pd.DatetimeIndex(
        ["2014-04-03 09:30", "2022-07-18 09:30"], tz="America/New_York"
    )

    class Ticker:
        def __init__(self, symbol):
            pass

        def history(self, **_):
            return pd.DataFrame(
                {"Stock Splits": [1.998, 20.0], "Dividends": [0.5, 0.6]}, index=dates
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", Ticker)

    splits = yfinance_model.get_stock_splits("GOOGL")
    assert splits["Numerator"].tolist() == [999, 20]
    assert splits["Denominator"].tolist() == [500, 1]
    assert str(splits.index[1].date()) == "2022-07-18"

    dividends = yfinance_model.get_dividend_calendar("GOOGL")
    assert dividends["Adj Dividend"].tolist() == [0.5, 0.6]
    assert dividends["Dividend"].isna().all()


def test_reverse_splits_keep_their_size(monkeypatch):
    class Ticker:
        def __init__(self, symbol):
            pass

        def history(self, **_):
            return pd.DataFrame(
                {"Stock Splits": [1 / 2500, 0.125, 0.0]},
                index=pd.date_range("2020-01-01", periods=3, tz="UTC"),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", Ticker)

    splits = yfinance_model.get_stock_splits("XYZ")
    assert splits["Numerator"].tolist() == [1, 1]
    assert splits["Denominator"].tolist() == [2500, 8]


@pytest.mark.parametrize(
    "information, unknown",
    [({}, True), ({"longName": "Coca-Cola"}, False), (OSError(), False)],
)
def test_a_failed_request_is_no_ticker_without_dividends(
    monkeypatch, information, unknown
):
    """yfinance answers a failed request with empty prices, as it does an unknown ticker."""

    class Ticker:
        def __init__(self, symbol):
            pass

        def history(self, **_):
            return pd.DataFrame()

        def get_info(self):
            if isinstance(information, OSError):
                raise information
            return information

    monkeypatch.setattr(yfinance_model.yf, "Ticker", Ticker)

    for retrieve in (
        yfinance_model.get_dividend_calendar,
        yfinance_model.get_stock_splits,
    ):
        events = retrieve("KO")
        assert events.empty if unknown else events is None


def test_get_fund_information(monkeypatch):
    fund = {
        "quoteType": "ETF",
        "longName": "SPDR S&P 500",
        "fundInceptionDate": 727660800,
        "netExpenseRatio": 0.0945,
        "navPrice": 700.5,
        "totalAssets": 1000,
        "currency": "USD",
    }
    information = {
        "SPY": fund,
        # The net asset value of a fund listed in pence can be in dollars, which is not given.
        "IUSA.L": {**fund, "currency": "GBp"},
        # An inception date after the first trade, which cannot be.
        "VOO": {**fund, "firstTradeDateMilliseconds": 700000000000},
        "AAPL": {"quoteType": "EQUITY", "longName": "Apple Inc."},
        "GONE": {},
        "DOWN": None,
    }
    monkeypatch.setattr(yfinance_model, "get_info_of_ticker", information.get)
    assert pd.isna(yfinance_model.get_fund_information("VOO")["Inception Date"])

    spy = yfinance_model.get_fund_information("SPY")
    assert spy["Expense Ratio"] == pytest.approx(0.000945)
    assert spy["Inception Date"] == "1993-01-22"
    assert spy["NAV"] == 700.5  # noqa: PLR2004
    assert "isEtf" not in spy.index

    london = yfinance_model.get_fund_information("IUSA.L")
    assert london["Name"] == "SPDR S&P 500"
    assert london[["NAV", "NAV Currency", "Assets Under Management"]].isna().all()

    assert yfinance_model.get_fund_information("AAPL").empty
    assert yfinance_model.get_fund_information("GONE").empty
    assert yfinance_model.get_fund_information("DOWN") is None


def test_get_fund_portfolio(monkeypatch):
    class FundTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def funds_data(self):
            if self.symbol in ("DOWN", "GONE"):
                error = OSError("no answer")
                error.response = SimpleNamespace(
                    status_code=404 if self.symbol == "GONE" else 503
                )
                raise error
            return self

        @property
        def asset_classes(self):
            return {"stockPosition": 0.5 if self.symbol == "SPY" else 0.0}

        @property
        def sector_weightings(self):
            if self.symbol == "AAPL":
                raise yfinance_model.yf.exceptions.YFDataException(
                    "No Fund data found."
                )
            return {"technology": 0.6, "financial_services": 0.4}

        @property
        def top_holdings(self):
            return pd.DataFrame(
                {"Name": ["Apple Inc"], "Holding Percent": [0.08]},
                index=pd.Index(["AAPL"], name="Symbol"),
            )

    monkeypatch.setattr(yfinance_model.yf, "Ticker", FundTicker)

    sectors, holdings = yfinance_model.get_fund_portfolio("SPY")
    # Half of the fund is in stocks.
    assert sectors.to_dict() == {"Technology": 0.3, "Financial Services": 0.2}
    assert holdings.loc["AAPL"].to_dict() == {"Name": "Apple Inc", "Weight": 0.08}

    sectors, holdings = yfinance_model.get_fund_portfolio("AAPL")
    assert sectors.empty and holdings.empty
    assert yfinance_model.get_fund_portfolio("DOWN") is None
    assert yfinance_model.get_fund_sectors("GONE").empty
    # A bond fund.
    assert yfinance_model.get_fund_sectors("BND").empty
    assert not yfinance_model.get_fund_holdings("BND").empty


class AnalystTicker:
    """Stands in for a ticker with a 10-for-1 split on 2024-06-10."""

    def __init__(self, symbol):
        self.symbol = symbol

    @property
    def upgrades_downgrades(self):
        return pd.DataFrame(
            {
                "Firm": ["Baird", "Baird", "Wedbush"],
                "ToGrade": ["Buy", "Buy", "Hold"],
                "FromGrade": ["Buy", "Hold", ""],
                "Action": ["main", "up", "init"],
                "currentPriceTarget": [150.0, 1200.0, 0.0],
            },
            index=pd.DatetimeIndex(
                ["2024-06-20 10:00", "2024-05-20 09:50", "2024-05-21 09:50"],
                name="GradeDate",
            ),
        )

    @property
    def recommendations(self):
        return pd.DataFrame(
            {
                "period": ["0m", "-1m"],
                "strongBuy": [1, 0],
                "buy": [2, 1],
                "hold": [1, 1],
                "sell": [0, 0],
                "strongSell": [0, 0],
            }
        )

    def history(self, **_):
        return pd.DataFrame(
            {"Close": [100.0, 110.0, 120.0], "Stock Splits": [0.0, 10.0, 0.0]},
            index=pd.DatetimeIndex(["2024-05-17", "2024-06-10", "2024-06-20"]),
        )


def test_published_price_targets_are_adjusted_for_splits(monkeypatch):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", AnalystTicker)

    history = yfinance_model.get_price_target_history("NVDA")

    # 1200 before the split is 120 of today; a target of zero is none.
    assert history["Price Target"].tolist() == [120.0, 150.0]
    # The close of the day before, not of the day itself.
    assert history["Price When Posted"].tolist() == [100.0, 110.0]
    assert history["Implied Upside"].tolist() == pytest.approx([0.2, 150 / 110 - 1])
    assert history["Target Change"].iloc[1] == pytest.approx(0.25)
    assert len(yfinance_model.get_price_target_history("NVDA", "2024-06-01")) == 1

    monkeypatch.setattr(
        yfinance_model,
        "get_info_of_ticker",
        lambda ticker: {"targetMeanPrice": 140.0, "targetHighPrice": 150.0},
    )
    targets = yfinance_model.get_price_targets("NVDA")
    assert targets["Target Consensus"] == 140.0  # noqa: PLR2004
    assert targets["All Time Average"] == pytest.approx(135)
    assert targets["Last Month Count"] == 0
    assert targets["Latest Target Date"] == "2024-06-20"


def test_stock_grades_and_recommendations(monkeypatch):
    monkeypatch.setattr(yfinance_model.yf, "Ticker", AnalystTicker)

    grades = yfinance_model.get_stock_grades("NVDA", "2024-05-20", "2024-05-21")
    assert grades["Action"].tolist() == ["Upgrade", "Initiate"]
    assert pd.isna(grades["Previous Grade"].iloc[1])

    recommendations = yfinance_model.get_analyst_recommendations("NVDA")
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    assert recommendations.index[-1] == this_month
    assert recommendations["Analysts"].tolist() == [2, 4]

    consensus = yfinance_model.get_analyst_consensus("NVDA")
    assert consensus["Buy Share"] == pytest.approx(0.75)
    assert consensus["Consensus"] == "Buy"


def test_a_price_target_is_adjusted_on_the_basis_it_is_given():
    splits = pd.Series([4.0], index=pd.DatetimeIndex(["2020-08-31"]))
    targets = pd.DataFrame(
        [
            # As published before the split, already adjusted, and of before it shortly after it.
            ("2019-01-02", "BMO", 160.0, 38.0),
            ("2019-01-30", "BMO", 38.25, 38.67),
            ("2020-08-03", "Truist", 480.0, 110.0),
            ("2020-09-02", "Truist", 520.0, 125.0),
            # Far from the price for its own sake, as every target of the company is.
            ("2019-01-30", "Bear", 38.0, 38.67),
            ("2019-06-30", "Bear", 40.0, 45.0),
        ],
        columns=["Date", "Analyst Company", "Price Target", "Price When Posted"],
    )
    targets["Date"] = pd.to_datetime(targets["Date"])

    adjusted = yfinance_model.adjust_targets_for_splits(targets, splits)
    assert adjusted.tolist() == [40.0, 38.25, 120.0, 130.0, 9.5, 10.0]
    # Without a split nothing changes.
    unchanged = yfinance_model.adjust_targets_for_splits(targets, splits.iloc[:0])
    assert unchanged.tolist() == targets["Price Target"].tolist()


def test_an_empty_analyst_table_of_a_failed_request_is_told_apart(monkeypatch):
    class EmptyTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def recommendations(self):
            return pd.DataFrame()

        @property
        def upgrades_downgrades(self):
            raise yfinance_model.yf.exceptions.YFDataException("No history found")

    monkeypatch.setattr(yfinance_model.yf, "Ticker", EmptyTicker)
    monkeypatch.setattr(
        yfinance_model, "get_info_of_ticker", {"SPY": {"a": 1}, "DOWN": None}.get
    )

    assert yfinance_model.get_analyst_consensus("SPY").empty
    assert yfinance_model.get_analyst_consensus("DOWN") is None
    assert yfinance_model.get_stock_grades("SPY").empty


def test_two_targets_of_a_company_on_a_day_keep_their_order(monkeypatch):
    views = pd.DataFrame(
        {"Firm": ["UBS", "UBS"], "currentPriceTarget": [72.0, 62.0]},
        index=pd.DatetimeIndex(["2024-05-20 15:22", "2024-05-20 12:11"]),
    )
    monkeypatch.setattr(yfinance_model, "get_analyst_table", lambda *_: views)
    monkeypatch.setattr(
        yfinance_model,
        "get_price_history",
        lambda ticker: AnalystTicker(ticker).history().assign(**{"Stock Splits": 0.0}),
    )

    history = yfinance_model.get_price_target_history("PANW")
    assert history["Price Target"].tolist() == [62.0, 72.0]
    assert history["Previous Target"].iloc[1] == 62.0  # noqa: PLR2004
