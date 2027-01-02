"""Portfolio Model Tests"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from financetoolkit.portfolio.helpers import get_trading_day_locations
from financetoolkit.portfolio.portfolio_model import (
    align_exchange_rate,
    convert_historical_data,
    convert_prices,
    format_portfolio_dataset,
    get_base_currency,
    get_exchange_rate_ticker,
    get_price_unit,
    get_split_factors,
    read_portfolio_dataset,
)


@pytest.fixture
def sample_portfolio_data():
    """Sample portfolio data for testing"""
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
            "Name": ["Apple Inc", "Microsoft Corp", "Amazon.com Inc"],
            "Ticker": ["AAPL", "MSFT", "AMZN"],
            "Price": [150.0, 250.0, 100.0],
            "Volume": [100, 50, 200],
            "Currency": ["USD", "USD", "USD"],
            "Costs": [1.0, 2.0, 3.0],
        }
    )


@pytest.fixture
def sample_excel_file(sample_portfolio_data):
    """Create a temporary Excel file for testing"""
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        sample_portfolio_data.to_excel(tmp.name, index=False)
        yield tmp.name
    os.unlink(tmp.name)


@pytest.fixture
def sample_csv_file(sample_portfolio_data):
    """Create a temporary CSV file for testing"""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        sample_portfolio_data.to_csv(tmp.name, index=False)
        yield tmp.name
    os.unlink(tmp.name)


def test_folder_ignores_the_files_of_excel_and_macos(tmp_path, sample_portfolio_data):
    sample_portfolio_data.to_excel(tmp_path / "trades.xlsx", index=False)
    for name in ("~$trades.xlsx", "._trades.xlsx", "._trades.csv"):
        (tmp_path / name).write_bytes(b"not a spreadsheet")

    dataset = read_portfolio_dataset(
        excel_location=[str(tmp_path)],
        adjust_duplicates=False,
        date_column=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        ticker_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            column.lower(): column
            for column in ["Date", "Name", "Price", "Volume", "Costs", "Currency"]
        }
        | {"identifier": "Ticker"},
    )[0]

    assert len(dataset) == len(sample_portfolio_data)


def test_read_portfolio_dataset_missing_file():
    """Test reading portfolio dataset with missing file"""
    with pytest.raises(FileNotFoundError):
        read_portfolio_dataset(
            excel_location=["non_existent_file.xlsx"],
            adjust_duplicates=False,
            date_column=["Date"],
            date_format_options=["%Y-%m-%d"],
            name_columns=["Name"],
            ticker_columns=["Ticker"],
            price_columns=["Price"],
            volume_columns=["Volume"],
            currency_columns=["Currency"],
            costs_columns=["Costs"],
            column_mapping={},
        )


def test_format_portfolio_dataset_with_invalid_date():
    """Test formatting portfolio dataset with invalid date format"""
    data = pd.DataFrame(
        {
            "Date": ["invalid-date"],
            "Name": ["Apple Inc"],
            "Ticker": ["AAPL"],
            "Price": [150.0],
            "Volume": [100],
            "Currency": ["USD"],
            "Costs": [1.0],
        }
    )

    with pytest.raises(ValueError):
        format_portfolio_dataset(
            dataset=data,
            date_columns=["Date"],
            date_format_options=["%Y-%m-%d"],
            name_columns=["Name"],
            tickers_columns=["Ticker"],
            price_columns=["Price"],
            volume_columns=["Volume"],
            currency_columns=["Currency"],
            costs_columns=["Costs"],
            column_mapping={
                "date": "Date",
                "name": "Name",
                "identifier": "Ticker",
                "price": "Price",
                "volume": "Volume",
                "currency": "Currency",
                "costs": "Costs",
            },
        )


def test_format_portfolio_dataset_with_missing_columns():
    """Test formatting portfolio dataset with missing required columns"""
    data = pd.DataFrame(
        {
            "Date": ["2023-01-01"],
            "Name": ["Apple Inc"],
            # Missing Ticker column
            "Price": [150.0],
            "Volume": [100],
            "Currency": ["USD"],
            "Costs": [1.0],
        }
    )

    with pytest.raises(ValueError):
        format_portfolio_dataset(
            dataset=data,
            date_columns=["Date"],
            date_format_options=["%Y-%m-%d"],
            name_columns=["Name"],
            tickers_columns=["Ticker"],  # Column doesn't exist
            price_columns=["Price"],
            volume_columns=["Volume"],
            currency_columns=["Currency"],
            costs_columns=["Costs"],
            column_mapping={
                "date": "Date",
                "name": "Name",
                "identifier": "Ticker",
                "price": "Price",
                "volume": "Volume",
                "currency": "Currency",
                "costs": "Costs",
            },
        )


def test_format_portfolio_dataset_with_mixed_length_currency_codes():
    """Test that an invalid-length currency code is rejected even when it shares a
    column with valid 3-letter codes.

    Regression test for a bug where only the *maximum* string length in the currency
    column was checked against CURRENCY_CODE_LENGTH, so a single valid 3-letter code
    (e.g. "USD") masked an invalid code elsewhere in the same column (e.g. "EU"),
    letting it silently pass validation.
    """
    data = pd.DataFrame(
        {
            "Date": ["2023-01-01", "2023-01-02"],
            "Name": ["Apple Inc", "Microsoft Corp"],
            "Ticker": ["AAPL", "MSFT"],
            "Price": [150.0, 250.0],
            "Volume": [100, 50],
            "Currency": ["USD", "EU"],
            "Costs": [1.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="3-letter currency codes"):
        format_portfolio_dataset(
            dataset=data,
            date_columns=["Date"],
            date_format_options=["%Y-%m-%d"],
            name_columns=["Name"],
            tickers_columns=["Ticker"],
            price_columns=["Price"],
            volume_columns=["Volume"],
            currency_columns=["Currency"],
            costs_columns=["Costs"],
            column_mapping={
                "date": "Date",
                "name": "Name",
                "identifier": "Ticker",
                "price": "Price",
                "volume": "Volume",
                "currency": "Currency",
                "costs": "Costs",
            },
        )


def test_read_portfolio_dataset_edge_cases():
    """Test edge cases for read_portfolio_dataset"""
    # Empty file
    empty_data = pd.DataFrame()

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        empty_data.to_excel(tmp.name, index=False)

        with pytest.raises(Exception):  # Should raise some exception for empty data
            read_portfolio_dataset(
                excel_location=[tmp.name],
                adjust_duplicates=False,
                date_column=["Date"],
                date_format_options=["%Y-%m-%d"],
                name_columns=["Name"],
                ticker_columns=["Ticker"],
                price_columns=["Price"],
                volume_columns=["Volume"],
                currency_columns=["Currency"],
                costs_columns=["Costs"],
                column_mapping={},
            )

    os.unlink(tmp.name)


def test_currency_codes_keep_the_case_of_fractional_units():
    """GBp is pence and GBP pounds, so only the major currencies are written in capitals."""
    data = pd.DataFrame(
        {
            "Date": ["2023-01-01", "2023-01-02", "2023-01-03"],
            "Name": ["Vodafone", "Apple Inc", "Naspers"],
            "Ticker": ["VOD.L", "AAPL", "NPN.JO"],
            "Price": [70.0, 150.0, 3000.0],
            "Volume": [100, 50, 10],
            "Currency": ["GBp", "usd", "ZAc"],
            "Costs": [1.0, 2.0, 3.0],
        }
    )

    dataset = format_portfolio_dataset(
        dataset=data,
        date_columns=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        tickers_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            "date": "Date",
            "name": "Name",
            "identifier": "Ticker",
            "price": "Price",
            "volume": "Volume",
            "currency": "Currency",
            "costs": "Costs",
        },
    )[0]

    assert dataset["Currency"].tolist() == ["GBp", "USD", "ZAc"]


def test_price_units_and_exchange_rates():
    assert get_price_unit("GBp") == ("GBP", 100)
    assert get_price_unit("GBX") == ("GBP", 100)
    assert get_price_unit("ILA") == ("ILS", 100)
    assert get_price_unit("eur") == ("EUR", 1)

    assert get_exchange_rate_ticker("USD", "GBp") == "USDGBP=X"
    assert get_exchange_rate_ticker("USD", "EUR") == "USDEUR=X"
    # Pence and pounds are one currency: a factor of 100, no exchange rate.
    assert get_exchange_rate_ticker("GBP", "GBp") is None
    assert get_exchange_rate_ticker("USD", "USD") is None

    assert (
        get_base_currency(
            {"VTI": "USD", "IEGA.AS": "EUR", "IGLT.L": "GBP"},
            {"VTI": 0.1, "IEGA.AS": 0.5, "IGLT.L": 0.4},
        )
        == "EUR"
    )
    assert get_base_currency({}, {"VTI": 1.0}) == "USD"


def test_base_currency_ignores_tickers_without_a_currency():
    # A missing currency (NaN in a pandas column, or None) is no currency: the rest decide,
    # and USD is the answer when none is known (portfolio_model.get_base_currency).
    assert (
        get_base_currency(
            {"VTI": np.nan, "IEGA.AS": "EUR"},
            {"VTI": 0.9, "IEGA.AS": 0.1},
        )
        == "EUR"
    )
    assert get_base_currency({"VTI": np.nan}, {"VTI": 1.0}) == "USD"
    assert (
        get_base_currency({"VTI": None, "IEGA.AS": "EUR"}, {"VTI": 0.9, "IEGA.AS": 0.1})
        == "EUR"
    )


def test_convert_prices_divides_by_the_units_and_the_rate_of_the_day():
    days = pd.period_range("2023-01-02", "2023-01-06", freq="D")
    prices = pd.DataFrame(
        {"AAPL": 150.0, "VOD.L": 70.0, "IGLT.L": 10.0, "BARC.L": 200.0}, index=days
    )
    # No rate on the third day: the rate of the day before applies.
    rates = pd.DataFrame(
        {"USDGBP=X": [0.8, 0.8, None, 0.5, 0.5]}, index=days, dtype=float
    )

    converted = convert_prices(
        prices,
        {"AAPL": "USD", "VOD.L": "GBp", "IGLT.L": "GBP", "BARC.L": "GBX"},
        "USD",
        rates,
    )

    assert converted["AAPL"].tolist() == pytest.approx([150.0] * 5)
    assert converted["VOD.L"].tolist() == pytest.approx([0.875, 0.875, 0.875, 1.4, 1.4])
    assert converted["IGLT.L"].tolist() == pytest.approx([12.5, 12.5, 12.5, 20, 20])
    assert converted["BARC.L"].tolist() == pytest.approx([2.5, 2.5, 2.5, 4, 4])

    # A price in pence valued in pounds needs no exchange rate.
    assert convert_prices(prices[["VOD.L"]], {"VOD.L": "GBp"}, "GBP")[
        "VOD.L"
    ].tolist() == pytest.approx([0.7] * 5)

    with pytest.raises(ValueError, match="USDEUR=X"):
        convert_prices(prices[["AAPL"]], {"AAPL": "EUR"}, "USD", rates)


def test_convert_historical_data_recalculates_the_returns():
    days = pd.period_range("2023-01-02", "2023-01-04", freq="D")
    columns = pd.MultiIndex.from_product(
        [["Close", "Adj Close", "Dividends", "Return", "Cumulative Return"], ["VOD.L"]]
    )
    historical = pd.DataFrame(
        [
            [100.0, 100.0, 0.0, 0.0, 1.0],
            [100.0, 100.0, 5.0, 0.0, 1.0],
            [110.0, 110.0, 0.0, 0.1, 1.1],
        ],
        index=days,
        columns=columns,
    )
    rates = pd.DataFrame({"USDGBP=X": [0.8, 0.5, 0.5]}, index=days)

    converted = convert_historical_data(
        historical,
        {"VOD.L": ("GBp", "USD")},
        rates,
        ["Close", "Adj Close", "Dividends"],
    )

    assert converted[("Adj Close", "VOD.L")].tolist() == pytest.approx([1.25, 2, 2.2])
    assert converted[("Dividends", "VOD.L")].tolist() == pytest.approx([0, 0.1, 0])
    # In dollars the stock rose with the pound as well as in price.
    assert converted[("Return", "VOD.L")].iloc[1:].tolist() == pytest.approx([0.6, 0.1])
    assert converted[("Cumulative Return", "VOD.L")].tolist() == pytest.approx(
        [1, 1.6, 1.76]
    )


def test_benchmark_data_is_aligned_with_carried_forward_prices():
    """A missing benchmark date carries the previous quote with a zero return; a dividend on a date
    the portfolio lacks moves to the next date, so nothing is counted twice or lost."""
    from financetoolkit.portfolio.portfolio_model import (  # noqa: PLC0415
        align_benchmark_data,
    )

    benchmark = pd.DataFrame(
        {
            "Close": [10.0, 11.0, 12.0, 13.0],
            "Adj Close": [10.0, 11.0, 12.0, 13.0],
            "Dividends": [0.0, 0.5, 0.0, 0.0],
            "Return": [0.0, 0.1, 0.0909, 0.0833],
        },
        index=pd.PeriodIndex(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-08"], freq="D"
        ),
    )
    dates = pd.PeriodIndex(
        ["2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08"], freq="D"
    )

    aligned = align_benchmark_data(benchmark, dates)

    assert list(aligned.columns) == list(benchmark.columns)
    assert aligned["Close"].tolist() == [10.0, 12.0, 12.0, 13.0]
    assert aligned["Dividends"].tolist() == [0.0, 0.5, 0.0, 0.0]
    assert aligned["Return"].tolist() == pytest.approx([0.0, 0.2, 0.0, 13 / 12 - 1])


def _format(data: pd.DataFrame) -> pd.DataFrame:
    """The transactions formatted with the column names of the template."""
    return format_portfolio_dataset(
        dataset=data,
        date_columns=["Date"],
        date_format_options=["%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"],
        name_columns=["Name"],
        tickers_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            "date": "Date",
            "name": "Name",
            "identifier": "Ticker",
            "price": "Price",
            "volume": "Volume",
            "currency": "Currency",
            "costs": "Costs",
        },
    )[0]


@pytest.mark.parametrize(
    "dates",
    [
        ["05-06-2024", "07-06-2024"],
        ["2024/06/05", "2024/06/07"],
        ["2024-06-05 00:00:00", "2024-06-07 00:00:00"],
    ],
)
def test_transaction_dates_are_parsed_with_one_format(dates):
    data = pd.DataFrame(
        {
            "Date": dates,
            "Ticker": ["AAPL", "AAPL"],
            "Price": [100.0, 101.0],
            "Volume": [1, 1],
            "Currency": ["USD", "USD"],
            "Costs": [0.0, 0.0],
        }
    )

    formatted = _format(data)

    assert [str(date) for date in formatted["Date"]] == ["2024-06-05", "2024-06-07"]


def _one_transaction(price: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": ["2024-06-05"],
            "Ticker": ["AAPL"],
            "Price": [price],
            "Volume": [1],
            "Currency": ["USD"],
            "Costs": [0.0],
        }
    )


def test_a_negative_price_is_refused():
    with pytest.raises(ValueError, match="negative price"):
        _format(_one_transaction(-100.0))


def test_a_price_of_zero_is_accepted():
    # A gift, spin-off or stock dividend is booked at zero cost.
    assert _format(_one_transaction(0.0))["Price"].tolist() == [0.0]


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("-4.587,24", -4587.24),
        ("-4,587.24", -4587.24),
        ("1,000", 1.0),
        ("2,500", 2.5),
        ("-1,500", -1.5),
        ("1,234,567", 1234567.0),
        ("1.234.567", 1234567.0),
        ("1,234,567.89", 1234567.89),
        ("1 234,56", 1234.56),
        ("1'234.56", 1234.56),
        ("1234,56", 1234.56),
        ("0,125", 0.125),
        ("4,5", 4.5),
        ("1.234", 1.234),
        ("+1,5", 1.5),
        ("+1,234.56", 1234.56),
        ("+1.234,56", 1234.56),
        ("\u22124.587,24", -4587.24),
        ("1\u2019234.56", 1234.56),
        ("1\u202f234,56", 1234.56),
        ("1.5e-3", 0.0015),
        (".5", 0.5),
        (",5", 0.5),
        ("-,5", -0.5),
        (",5e2", 50.0),
        ("5.", 5.0),
        ("5,", 5.0),
        ("1,234.", 1234.0),
        ("1.234,", 1234.0),
    ],
)
def test_numbers_with_thousands_separators_are_read(text, number):
    from financetoolkit.portfolio.helpers import convert_to_float  # noqa: PLC0415

    assert convert_to_float(text) == pytest.approx(number)


def test_duplicates_in_another_case_are_merged(tmp_path):
    data = pd.DataFrame(
        {
            "Date": ["2023-01-03", "2023-01-03"],
            "Name": ["Apple Inc", "Apple Inc"],
            "Ticker": ["aapl", "AAPL"],
            "Price": [150.0, 150.0],
            "Volume": [10, 10],
            "Currency": ["USD", "USD"],
            "Costs": [1.0, 1.0],
        }
    )
    location = tmp_path / "transactions.csv"
    data.to_csv(location, index=False)

    dataset = read_portfolio_dataset(
        excel_location=[str(location)],
        adjust_duplicates=True,
        date_column=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        ticker_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            "date": "Date",
            "name": "Name",
            "identifier": "Identifier",
            "price": "Price",
            "volume": "Volume",
            "currency": "Currency",
            "costs": "Costs",
        },
    )[0]

    assert len(dataset) == 1
    assert dataset["Identifier"].iloc[0] == "AAPL"
    assert dataset["Volume"].iloc[0] == 20


@pytest.mark.parametrize(
    ("column", "numbers"),
    [
        (["1,500", "2,500", "1,234.50"], [1500.0, 2500.0, 1234.5]),
        (["1,500", "1,234,567"], [1500.0, 1234567.0]),
        (["1,500", "2,5"], [1.5, 2.5]),
        (["1.234,56", "2,500"], [1234.56, 2.5]),
        (["1.234,56", "2.500", "-1.500"], [1234.56, 2500.0, -1500.0]),
        (["1.234.567", "2.500"], [1234567.0, 2500.0]),
        (["12,5", "2.500", "0.125"], [12.5, 2500.0, 0.125]),
        # "1234,500" and "0,125" cannot hold a thousands comma, so their comma is decimal
        # and a dot in the same column separates thousands.
        (["1234,500", "2.500"], [1234.5, 2500.0]),
        (["0,125", "2.500"], [0.125, 2500.0]),
        (["2,500", "1.234"], [2.5, 1.234]),
        (["1,234.50", "1.234"], [1234.5, 1.234]),
        (["2,500", float("nan"), 3.0], [2.5, float("nan"), 3.0]),
        (["+1,500", "1,234.50"], [1500.0, 1234.5]),
        (["+12,5", "2.500"], [12.5, 2500.0]),
        # A number that shows its thousands separator says more than any that does not.
        (["1,234.56", "2,500", "3,75", "4,25"], [1234.56, 2500.0, 3.75, 4.25]),
        (["1.234.567", "0.5", "12.5", "2.500"], [1234567.0, 0.5, 12.5, 2500.0]),
        # A decimal point anywhere makes the comma one of thousands.
        (["12.5", "2,500"], [12.5, 2500.0]),
        (["0.5", "2,500"], [0.5, 2500.0]),
        ([",5", "2.500"], [0.5, 2500.0]),
        ([".5", "2,500"], [0.5, 2500.0]),
    ],
)
def test_a_column_reads_its_separators_once(column, numbers):
    from financetoolkit.portfolio.helpers import (
        convert_column_to_float,
    )  # noqa: PLC0415

    converted = convert_column_to_float(pd.Series(column, dtype=object))

    assert converted.tolist() == pytest.approx(numbers, nan_ok=True)


def test_a_transaction_is_located_on_its_own_tickers_next_trading_day():
    # Friday 2021-01-29 to Tuesday 2021-02-02: the stock carries Friday's close over the weekend the cryptocurrency trades on, without a return.  # noqa: E501
    dates = pd.period_range("2021-01-29", "2021-02-02", freq="D")
    close = pd.DataFrame(
        {"AAPL": [100.0, 100.0, 100.0, 102.0, 103.0], "BTC": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {
            "AAPL": [0.01, None, None, 0.02, 0.01],
            "BTC": [0.1, 1.0, 0.5, 0.33, 0.25],
        },
        index=dates,
    )
    historical_data = pd.concat({"Close": close, "Return": returns}, axis=1)
    transaction_dates = pd.PeriodIndex(
        ["2021-01-30", "2021-01-30", "2021-01-31", "2021-02-03"], freq="D"
    )
    tickers = pd.Index(["AAPL", "BTC", "UNKNOWN", "AAPL"])

    locations = get_trading_day_locations(historical_data, transaction_dates, tickers)

    # The stock waits for Monday, the cryptocurrency trades on Saturday, a ticker without data takes the first date on or after it and a transaction after the data its last date.  # noqa: E501
    assert dates[locations].astype(str).tolist() == [
        "2021-02-01",
        "2021-01-30",
        "2021-01-31",
        "2021-02-02",
    ]


def test_transactions_on_the_same_day_take_the_rate_of_that_day():
    rate = pd.Series(
        [1.04, 1.05, 1.06],
        index=pd.PeriodIndex(["2025-02-28", "2025-03-03", "2025-03-04"], freq="D"),
    )
    # Two trades on a Monday and two on the Saturday before it.
    dates = pd.PeriodIndex(
        ["2025-03-03", "2025-03-03", "2025-03-01", "2025-03-01"], freq="D"
    )

    assert align_exchange_rate(rate, dates).tolist() == [1.05, 1.05, 1.04, 1.04]


def test_a_holding_whose_exchange_is_closed_takes_the_rate_of_the_day():
    dates = pd.PeriodIndex(["2025-01-16", "2025-01-17", "2025-01-20"], freq="D")
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Adj Close", "Return"], ["AAPL"]]
    )
    data = pd.DataFrame(
        [
            [228.0, 229.0, 227.0, 228.26, 228.26, np.nan],
            [229.0, 230.0, 228.0, 229.98, 229.98, 0.0075],
            # New York is closed on the last date, which another ticker traded.
            [np.nan] * 6,
        ],
        index=dates,
        columns=columns,
    )
    # USD per euro on each day.
    rates = pd.DataFrame({"EURUSD=X": [1.03, 1.02669, 1.04159]}, index=dates)

    converted = convert_historical_data(
        data,
        {"AAPL": ("USD", "EUR")},
        rates,
        ["Open", "High", "Low", "Close", "Adj Close", "Dividends"],
    )

    # The last close in dollars at the rate of that day, not the euro value of the day before.
    assert converted[("Close", "AAPL")].iloc[-1] == pytest.approx(229.98 / 1.04159)
    assert converted[("Open", "AAPL")].iloc[-1] == pytest.approx(229.98 / 1.04159)
    assert converted[("Close", "AAPL")].iloc[1] == pytest.approx(229.98 / 1.02669)


def test_a_transaction_from_before_a_split_is_restated_to_todays_basis():
    splits = {
        "NVDA": pd.Series(
            [4.0, 10.0], index=pd.to_datetime(["2021-07-20", "2024-06-10"])
        ),
        "XYZ": pd.Series([0.1], index=pd.to_datetime(["2023-01-02"])),
    }
    dates = pd.PeriodIndex(
        [
            "2024-05-01",
            "2024-05-01",
            "2020-06-01",
            "2020-06-01",
            "2024-07-01",
            "2022-06-01",
        ],
        freq="D",
    )
    tickers = pd.Index(["NVDA", "NVDA", "NVDA", "NVDA", "NVDA", "XYZ"])
    # Split-adjusted closes of the days.
    closes = pd.Series([83.04, 83.04, 8.8, 8.8, 124.3, 50.0])
    prices = pd.Series(
        [
            830.4,  # as confirmed before the ten for one split
            83.6,  # already on today's basis
            352.0,  # before both splits, as confirmed: 4 x 10
            88.0,  # restated by the broker for the four for one split only
            124.0,  # after both splits
            5.0,  # before a one for ten reverse split
        ]
    )

    factors = get_split_factors(prices, closes, dates, tickers, splits)

    assert factors.tolist() == pytest.approx([10.0, 1.0, 40.0, 10.0, 1.0, 0.1])


def test_overlapping_files_count_each_fill_as_often_as_one_file_holds_it(tmp_path):
    fill = {
        "Date": "2024-01-02",
        "Ticker": "AAPL",
        "Price": 185.0,
        "Volume": 1,
        "Costs": 0.0,
        "Currency": "USD",
    }
    other = {**fill, "Date": "2024-01-03", "Price": 184.0}
    # The second file covers the first and holds a second, identical fill of that day.
    pd.DataFrame([fill]).to_csv(tmp_path / "first.csv", index=False)
    pd.DataFrame([fill, fill, other]).to_csv(tmp_path / "second.csv", index=False)

    dataset = read_portfolio_dataset(
        excel_location=[str(tmp_path)],
        adjust_duplicates=True,
        date_column=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        ticker_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        column_mapping={
            "date": "Date",
            "name": "Name",
            "identifier": "Ticker",
            "price": "Price",
            "volume": "Volume",
            "currency": "Currency",
            "costs": "Costs",
        },
        currency_columns=["Currency"],
        costs_columns=["Costs"],
    )[0]

    assert dataset["Volume"].sum() == 3
    assert dataset.loc[dataset["Price"] == 185.0, "Volume"].tolist() == [2]


def test_transactions_with_a_time_are_in_the_order_they_were_made():
    data = pd.DataFrame(
        {
            "Date": [
                "2022-01-03 15:59:00",
                "2022-01-03 09:30:00",
                "2021-01-04 10:00:00",
            ],
            "Ticker": ["AAPL", "AAPL", "AAPL"],
            "Price": [182.01, 177.83, 129.41],
            "Volume": [10, -10, 10],
            "Currency": ["USD", "USD", "USD"],
            "Costs": [0.0, 0.0, 0.0],
        }
    )

    dataset = _format(data)

    assert dataset["Volume"].tolist() == [10, -10, 10]
    assert dataset["Price"].tolist() == [129.41, 177.83, 182.01]
    assert dataset.attrs["ordered_by_time"]
    assert not _format(data.assign(Date=data["Date"].str[:10])).attrs["ordered_by_time"]


def test_a_semicolon_file_with_decimal_commas_on_some_rows_is_read(tmp_path):
    from financetoolkit.portfolio.helpers import read_excel

    location = tmp_path / "transactions.csv"
    location.write_text(
        "Date;Price\n2024-01-02;650\n2024-01-03;1150,50\n2024-01-04;650,40\n"
    )

    assert read_excel(str(location))["Price"].tolist() == ["650", "1150,50", "650,40"]


def test_a_csv_with_a_byte_order_mark_is_read(tmp_path):
    # Excel writes one at the start of a CSV; it is no part of the first column's name.
    from financetoolkit.portfolio.helpers import read_excel

    location = tmp_path / "transactions.csv"
    location.write_bytes(b"\xef\xbb\xbfDate,Price\n2024-01-02,650.40\n")

    dataset = read_excel(str(location))
    assert list(dataset.columns) == ["Date", "Price"]
    assert dataset["Price"].tolist() == [650.40]


def test_currency_codes_padded_with_spaces_are_read():
    data = pd.DataFrame(
        {
            "Date": ["2023-01-01", "2023-01-02"],
            "Name": ["Vodafone", "Apple Inc"],
            "Ticker": ["VOD.L", "AAPL"],
            "Price": [70.0, 150.0],
            "Volume": [100, 50],
            "Currency": [" GBp ", " usd"],
            "Costs": [1.0, 2.0],
        }
    )

    dataset = format_portfolio_dataset(
        dataset=data,
        date_columns=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        tickers_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            "date": "Date",
            "name": "Name",
            "identifier": "Ticker",
            "price": "Price",
            "volume": "Volume",
            "currency": "Currency",
            "costs": "Costs",
        },
    )[0]

    assert dataset["Currency"].tolist() == ["GBp", "USD"]


def test_a_single_currency_padded_with_spaces_is_read():
    columns = {
        "date": "Date",
        "name": "Name",
        "identifier": "Ticker",
        "price": "Price",
        "volume": "Volume",
        "currency": "Currency",
        "costs": "Costs",
    }
    dataset = format_portfolio_dataset(
        dataset=pd.DataFrame(
            [["2023-01-01", "Apple Inc", "AAPL", 150.0, 50, 2.0]]
        ).set_axis(["Date", "Name", "Ticker", "Price", "Volume", "Costs"], axis=1),
        date_columns=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        tickers_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=" eur ",
        costs_columns=["Costs"],
        column_mapping=columns,
    )[0]

    assert dataset["Currency"].tolist() == ["EUR"]


def test_a_file_with_an_uppercase_extension_is_read(tmp_path):
    from financetoolkit.portfolio.helpers import read_excel

    location = tmp_path / "transactions.CSV"
    location.write_text("Date,Price\n2024-01-02,650.40\n")

    assert read_excel(str(location))["Price"].tolist() == [650.40]


@pytest.mark.parametrize(
    "values, expected",
    [
        (["00,125", "2.500"], [0.125, 2500.0]),
        # A comma separating thousands elsewhere in the column keeps the dot decimal, while a
        # thousands group never starts with a zero.
        (["1,234.50", "0,125", "2.500"], [1234.5, 0.125, 2.5]),
    ],
)
def test_a_leading_zero_reads_as_a_decimal_comma_only_without_other_evidence(
    values, expected
):
    from financetoolkit.portfolio.helpers import convert_column_to_float

    assert convert_column_to_float(pd.Series(values)).tolist() == expected


def test_an_uppercase_extension_is_found_in_a_file_and_a_folder(tmp_path):
    from financetoolkit.portfolio.portfolio_model import read_portfolio_dataset

    location = tmp_path / "transactions.CSV"
    location.write_text(
        "Date,Name,Ticker,Price,Volume,Currency,Costs\n2024-01-02,Apple,AAPL,185.64,2,USD,-1\n"
    )

    for source in (str(location), str(tmp_path)):
        dataset = read_portfolio_dataset(
            excel_location=[source],
            adjust_duplicates=False,
            date_column=["Date"],
            date_format_options=["%Y-%m-%d"],
            name_columns=["Name"],
            ticker_columns=["Ticker"],
            price_columns=["Price"],
            volume_columns=["Volume"],
            currency_columns=["Currency"],
            costs_columns=["Costs"],
            column_mapping={
                column.lower(): column
                for column in ["Date", "Name", "Price", "Volume", "Costs", "Currency"]
            }
            | {"identifier": "Ticker"},
        )[0]

        assert len(dataset) == 1


@pytest.mark.parametrize("separators", [(",", "."), (".", ","), (" ", ","), ("'", ".")])
def test_a_column_written_in_one_notation_reads_back(separators):
    """Whatever the notation, a column with one number that shows it reads back exactly."""
    from financetoolkit.portfolio.helpers import convert_column_to_float

    thousands, decimal = separators
    generator = np.random.default_rng(11)
    numbers = [1234.5, *generator.uniform(-2e6, 2e6, 200).round(3)]
    numbers += [float(number) for number in generator.integers(-5000, 5000, 200)]
    written = [
        f"{number:,.3f}".rstrip("0")
        .rstrip(".")
        .translate(str.maketrans({",": thousands, ".": decimal}))
        for number in numbers
    ]

    assert convert_column_to_float(pd.Series(written)).tolist() == numbers


def test_text_that_is_no_number_is_refused():
    from financetoolkit.portfolio.helpers import convert_to_float

    for text in (
        "1,23,456",
        "1.234,5.6",
        "12a",
        "",
        "inf",
        "-inf",
        "nan",
        "1_000",
        "1e999",
    ):
        with pytest.raises(ValueError, match="Cannot convert"):
            convert_to_float(text)


@pytest.mark.parametrize("decimal", [".", ","])
def test_portfolio_csv_with_scientific_numbers(tmp_path, decimal):
    location = tmp_path / "transactions.csv"
    source = pd.DataFrame(
        {
            "Date": ["2024-01-02"] * 3,
            "Name": ["Asset"] * 3,
            "Ticker": ["BTC-USD"] * 3,
            "Price": [1.2e-8, 2.5e-7, 3.0e-9],
            "Volume": [1.5e8, -2.5e7, 3.0e6],
            "Currency": ["USD"] * 3,
            "Costs": [0.0] * 3,
        }
    )
    source.to_csv(location, sep=";", decimal=decimal, float_format="%.2e", index=False)
    result = read_portfolio_dataset(
        excel_location=[str(location)],
        adjust_duplicates=False,
        date_column=["Date"],
        date_format_options=["%Y-%m-%d"],
        name_columns=["Name"],
        ticker_columns=["Ticker"],
        price_columns=["Price"],
        volume_columns=["Volume"],
        currency_columns=["Currency"],
        costs_columns=["Costs"],
        column_mapping={
            column.lower(): column
            for column in ["Date", "Name", "Price", "Volume", "Costs", "Currency"]
        }
        | {"identifier": "Ticker"},
    )[0]
    np.testing.assert_allclose(result["Price"], source["Price"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["Volume"], source["Volume"], rtol=1e-12, atol=0)


@pytest.mark.parametrize("text", ["1,2e", "1,2e+", "1,2e1,5"])
def test_scientific_numbers_need_a_whole_exponent(text):
    from financetoolkit.portfolio.helpers import convert_to_float

    with pytest.raises(ValueError, match="Cannot convert"):
        convert_to_float(text)
