"""Currencies Model Tests"""

import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# Suppress FutureWarning from pandas in currency conversion
warnings.filterwarnings(
    "ignore",
    message="Setting an item of incompatible dtype is deprecated",
    category=FutureWarning,
)
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

from financetoolkit import currencies_model


def test_determine_currencies_basic():
    """Test basic currency determination."""
    statement_currencies = pd.DataFrame(
        {
            "2020": ["EUR", "USD", "GBP"],
            "2021": ["EUR", "USD", "GBP"],
            "2022": ["EUR", "USD", "GBP"],
        },
        index=["ASML", "AAPL", "LLOY"],
    )

    historical_currencies = pd.Series(
        ["USD", "USD", "USD"], index=["ASML", "AAPL", "LLOY"]
    )

    result_currencies, currencies_list = currencies_model.determine_currencies(
        statement_currencies, historical_currencies
    )

    # Check result structure
    assert isinstance(result_currencies, pd.Series)
    assert isinstance(currencies_list, list)

    # Check values
    assert result_currencies.loc["ASML"] == "EURUSD=X"
    assert result_currencies.loc["AAPL"] == "USDUSD=X"
    assert result_currencies.loc["LLOY"] == "GBPUSD=X"

    # Check currencies list
    assert "EURUSD=X" in currencies_list
    assert "USDUSD=X" in currencies_list
    assert "GBPUSD=X" in currencies_list


def test_determine_currencies_with_nans():
    """Test currency determination with NaN values."""
    statement_currencies = pd.DataFrame(
        {
            "2020": ["EUR", np.nan, "GBP"],
            "2021": ["EUR", "USD", "GBP"],
            "2022": ["EUR", "USD", "GBP"],
        },
        index=["ASML", "AAPL", "LLOY"],
    )

    historical_currencies = pd.Series(
        ["USD", "USD", "USD"], index=["ASML", "AAPL", "LLOY"]
    )

    result_currencies, currencies_list = currencies_model.determine_currencies(
        statement_currencies, historical_currencies
    )

    # Should forward fill and backward fill NaN values
    assert result_currencies.loc["AAPL"] == "USDUSD=X"

    # NaN values should not be in currencies list
    assert len([c for c in currencies_list if pd.isna(c)]) == 0


def test_determine_currencies_missing_data():
    """Test currency determination with missing data handling."""
    statement_currencies = pd.DataFrame(
        {"2020": ["EUR", "USD"], "2021": [np.nan, "USD"], "2022": ["EUR", np.nan]},
        index=["ASML", "AAPL"],
    )

    historical_currencies = pd.Series(["USD", "USD"], index=["ASML", "AAPL"])

    result_currencies, currencies_list = currencies_model.determine_currencies(
        statement_currencies, historical_currencies
    )

    # Should use last available column
    assert result_currencies.loc["ASML"] == "EURUSD=X"
    assert result_currencies.loc["AAPL"] == "USDUSD=X"


def test_determine_currencies_same_currency():
    """Test currency determination when statement and historical currencies are same."""
    statement_currencies = pd.DataFrame(
        {"2020": ["USD", "USD"], "2021": ["USD", "USD"]}, index=["AAPL", "MSFT"]
    )

    historical_currencies = pd.Series(["USD", "USD"], index=["AAPL", "MSFT"])

    result_currencies, currencies_list = currencies_model.determine_currencies(
        statement_currencies, historical_currencies
    )

    # Should create USDUSD=X for both
    assert result_currencies.loc["AAPL"] == "USDUSD=X"
    assert result_currencies.loc["MSFT"] == "USDUSD=X"
    assert "USDUSD=X" in currencies_list


def test_convert_currencies_basic():
    """Test basic currency conversion."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {
            "2020": [1000, 500, 2000, 1000],
            "2021": [1100, 550, 2200, 1100],
            "2022": [1200, 600, 2400, 1200],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("ASML", "Revenue"),
                ("ASML", "Profit"),
                ("AAPL", "Revenue"),
                ("AAPL", "Profit"),
            ]
        ),
    )

    # Create currency mapping
    currencies = pd.Series(["EURUSD=X", "USDUSD=X"], index=["ASML", "AAPL"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame(
        {"EURUSD=X": [1.2, 1.15, 1.1], "USDUSD=X": [1.0, 1.0, 1.0]},
        index=["2020", "2021", "2022"],
    )

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check ASML values are converted (multiplied by exchange rate)
        assert result.loc[("ASML", "Revenue"), "2020"] == 1000 * 1.2
        assert result.loc[("ASML", "Revenue"), "2021"] == 1100 * 1.15

        # Check AAPL values are unchanged (same currency)
        assert result.loc[("AAPL", "Revenue"), "2020"] == 2000
        assert result.loc[("AAPL", "Revenue"), "2021"] == 2200

        # Check logger was called
        mock_logger.info.assert_called_once()
        ticker_info = mock_logger.info.call_args[0][2]
        assert "ASML (EUR to USD)" in ticker_info


def test_convert_currencies_with_items_not_to_adjust():
    """Test currency conversion excluding certain items."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000, 500, 100], "2021": [1100, 550, 110]},
        index=pd.MultiIndex.from_tuples(
            [("ASML", "Revenue"), ("ASML", "Profit"), ("ASML", "Shares Outstanding")]
        ),
    )

    # Create currency mapping
    currencies = pd.Series(["EURUSD=X"], index=["ASML"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame({"EURUSD=X": [1.2, 1.15]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data,
            currencies,
            exchange_rates,
            items_not_to_adjust=["Shares Outstanding"],
        )

        # Check revenue and profit are converted
        assert result.loc[("ASML", "Revenue"), "2020"] == 1000 * 1.2
        assert result.loc[("ASML", "Profit"), "2020"] == 500 * 1.2

        # Check shares outstanding is not converted
        assert result.loc[("ASML", "Shares Outstanding"), "2020"] == 100


def test_convert_currencies_with_financial_statement_name():
    """Test currency conversion with custom financial statement name."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000], "2021": [1100]},
        index=pd.MultiIndex.from_tuples([("ASML", "Revenue")]),
    )

    # Create currency mapping
    currencies = pd.Series(["EURUSD=X"], index=["ASML"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame({"EURUSD=X": [1.2, 1.15]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data,
            currencies,
            exchange_rates,
            financial_statement_name="income statement",
        )

        # Check logger message includes custom name
        mock_logger.info.assert_called_once()
        assert "income statement" in mock_logger.info.call_args[0][1]


def test_convert_currencies_no_conversion_needed():
    """Test currency conversion when no conversion is needed."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000], "2021": [1100]},
        index=pd.MultiIndex.from_tuples([("AAPL", "Revenue")]),
    )

    # Create currency mapping (same currency)
    currencies = pd.Series(["USDUSD=X"], index=["AAPL"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame({"USDUSD=X": [1.0, 1.0]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check values are unchanged
        assert result.loc[("AAPL", "Revenue"), "2020"] == 1000
        assert result.loc[("AAPL", "Revenue"), "2021"] == 1100

        # Check no conversion message
        mock_logger.info.assert_not_called()


def test_convert_currencies_missing_currency_data():
    """Test currency conversion with missing currency data."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000], "2021": [1100]},
        index=pd.MultiIndex.from_tuples([("ASML", "Revenue")]),
    )

    # Create currency mapping with NaN
    currencies = pd.Series([np.nan], index=["ASML"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame({"EURUSD=X": [1.2, 1.15]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check warning is logged
        mock_logger.warning.assert_called_once()
        assert "ASML" in mock_logger.warning.call_args[0][1]

        # Check values are unchanged
        assert result.loc[("ASML", "Revenue"), "2020"] == 1000


def test_convert_currencies_key_error():
    """Test currency conversion with KeyError (missing exchange rate)."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000], "2021": [1100]},
        index=pd.MultiIndex.from_tuples([("ASML", "Revenue")]),
    )

    # Create currency mapping
    currencies = pd.Series(["EURUSD=X"], index=["ASML"])

    # Create exchange rate data without the required currency
    exchange_rates = pd.DataFrame({"GBPUSD=X": [1.3, 1.25]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check warning is logged
        mock_logger.warning.assert_called_once()
        assert "ASML" in mock_logger.warning.call_args[0][1]

        # Check values are unchanged
        assert result.loc[("ASML", "Revenue"), "2020"] == 1000


def test_convert_currencies_value_error():
    """Test currency conversion with ValueError."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {"2020": [1000], "2021": [1100]},
        index=pd.MultiIndex.from_tuples([("ASML", "Revenue")]),
    )

    # Create currency mapping with invalid format
    currencies = pd.Series(["INVALID"], index=["ASML"])

    # Create exchange rate data
    exchange_rates = pd.DataFrame({"EURUSD=X": [1.2, 1.15]}, index=["2020", "2021"])

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check warning is logged
        mock_logger.warning.assert_called_once()
        assert "ASML" in mock_logger.warning.call_args[0][1]


def test_convert_currencies_multiple_tickers():
    """Test currency conversion with multiple tickers."""
    # Create financial statement data
    financial_data = pd.DataFrame(
        {
            "2020": [1000, 500, 2000, 1000, 3000, 1500],
            "2021": [1100, 550, 2200, 1100, 3300, 1650],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("ASML", "Revenue"),
                ("ASML", "Profit"),
                ("AAPL", "Revenue"),
                ("AAPL", "Profit"),
                ("LLOY", "Revenue"),
                ("LLOY", "Profit"),
            ]
        ),
    )

    # Create currency mapping
    currencies = pd.Series(
        ["EURUSD=X", "USDUSD=X", "GBPUSD=X"], index=["ASML", "AAPL", "LLOY"]
    )

    # Create exchange rate data
    exchange_rates = pd.DataFrame(
        {"EURUSD=X": [1.2, 1.15], "USDUSD=X": [1.0, 1.0], "GBPUSD=X": [1.3, 1.25]},
        index=["2020", "2021"],
    )

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check ASML values are converted
        assert result.loc[("ASML", "Revenue"), "2020"] == 1000 * 1.2

        # Check AAPL values are unchanged
        assert result.loc[("AAPL", "Revenue"), "2020"] == 2000

        # Check LLOY values are converted
        assert result.loc[("LLOY", "Revenue"), "2020"] == 3000 * 1.3

        # Check logger message includes all converted tickers
        mock_logger.info.assert_called_once()
        ticker_info = mock_logger.info.call_args[0][2]
        assert "ASML (EUR to USD)" in ticker_info
        assert "LLOY (GBP to USD)" in ticker_info


def test_convert_currencies_empty_dataframe():
    """Test currency conversion with empty DataFrame."""
    # Create empty financial statement data
    financial_data = pd.DataFrame()

    # Create currency mapping
    currencies = pd.Series([], dtype=object)

    # Create exchange rate data
    exchange_rates = pd.DataFrame()

    with patch("financetoolkit.currencies_model.logger") as mock_logger:
        result = currencies_model.convert_currencies(
            financial_data, currencies, exchange_rates
        )

        # Check result is empty
        assert result.empty

        # Check no logger calls
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()


def test_determine_currencies_single_period():
    """Test determine_currencies with single period."""
    statement_currencies = pd.DataFrame(
        {"2020": ["EUR", "USD"]}, index=["ASML", "AAPL"]
    )

    historical_currencies = pd.Series(["USD", "USD"], index=["ASML", "AAPL"])

    result_currencies, currencies_list = currencies_model.determine_currencies(
        statement_currencies, historical_currencies
    )

    # Check results
    assert result_currencies.loc["ASML"] == "EURUSD=X"
    assert result_currencies.loc["AAPL"] == "USDUSD=X"
    assert len(currencies_list) == 2


# ruff: noqa


@pytest.mark.parametrize(
    ("symbol", "financial_modeling_prep", "yahoo_finance"),
    [
        ("EURUSD=X", "EURUSD", "EURUSD=X"),
        ("EURUSD", "EURUSD", "EURUSD=X"),
        ("BTC-USD", "BTCUSD", "BTC-USD"),
        ("ETH-BTC", "ETHBTC", "ETH-BTC"),
        ("BTCUSD", "BTCUSD", "BTC-USD"),
        # Yahoo Finance's XAU-USD is a token rather than gold.
        ("XAUUSD", "XAUUSD", "XAUUSD"),
        ("XAU-USD", "XAUUSD", "XAUUSD"),
        ("SOLEUR", "SOLEUR", "SOL-EUR"),
        ("CLUSD", "CLUSD", "CL=F"),
        ("CL=F", "CL=F", "CL=F"),
        # Yahoo Finance's ARB-USD is another token (ARbit).
        ("ARBUSD", "ARBUSD", "ARB11841-USD"),
        ("ARB-USD", "ARBUSD", "ARB11841-USD"),
        # A share class has a dash, however it is written.
        ("BRK-B", "BRK-B", "BRK-B"),
        ("BRK.B", "BRK-B", "BRK-B"),
        ("brk/b", "BRK-B", "BRK-B"),
        # Exchanges have a suffix of one letter as well, but never A or B.
        ("VOD.L", "VOD.L", "VOD.L"),
        ("7203.T", "7203.T", "7203.T"),
        ("NOVO-B.CO", "NOVO-B.CO", "NOVO-B.CO"),
        ("AAPL", "AAPL", "AAPL"),
        ("^AEX", "^AEX", "^AEX"),
        ("IWDA.AS", "IWDA.AS", "IWDA.AS"),
    ],
)
def test_symbols_are_written_as_each_provider_writes_them(
    symbol, financial_modeling_prep, yahoo_finance
):
    assert (
        currencies_model.to_financial_modeling_prep_symbol(symbol)
        == financial_modeling_prep
    )
    assert currencies_model.to_yahoo_finance_symbol(symbol) == yahoo_finance


def test_convert_currencies_uses_the_rate_of_each_item():
    """Cash balances take their own rate; the cash flows the average rate."""
    periods = ["2020", "2021", "2022"]
    items = [
        "Cash Flow from Operations",
        "Forex Changes on Cash",
        "Net Change in Cash",
        "Cash Beginning of Period",
        "Cash End of Period",
    ]
    financial_data = pd.DataFrame(
        [
            [100.0, 100.0, 100.0],
            [0.0, 0.0, 0.0],
            [100.0, 100.0, 100.0],
            [1000.0, 1100.0, 1200.0],
            [1100.0, 1200.0, 1300.0],
        ],
        index=pd.MultiIndex.from_tuples([("ASML", item) for item in items]),
        columns=periods,
    )
    currencies = pd.Series(["EURUSD=X"], index=["ASML"])
    average_rates = pd.DataFrame({"EURUSD=X": [1.1, 1.2, 1.3]}, index=periods)
    closing_rates = pd.DataFrame({"EURUSD=X": [1.15, 1.25, 1.35]}, index=periods)

    result = currencies_model.convert_currencies(
        financial_data,
        currencies,
        average_rates,
        item_exchange_rate_data={
            "Cash End of Period": closing_rates,
            "Cash Beginning of Period": closing_rates.shift(1),
        },
    )

    assert result.loc[("ASML", "Cash Flow from Operations"), "2021"] == 100 * 1.2
    assert result.loc[("ASML", "Cash End of Period"), "2021"] == 1200 * 1.25
    # The cash at the beginning equals the converted cash at the end of the period before.
    assert result.loc[("ASML", "Cash Beginning of Period"), "2021"] == (
        result.loc[("ASML", "Cash End of Period"), "2020"]
    )
    assert pd.isna(result.loc[("ASML", "Cash Beginning of Period"), "2020"])

    # Net Change in Cash is the change in the converted cash, and Forex Changes on Cash
    # the part of it the converted cash flows do not explain (IAS 7.28).
    net_change = result.loc[("ASML", "Net Change in Cash"), "2021"]
    assert net_change == pytest.approx(1200 * 1.25 - 1100 * 1.15)
    assert result.loc[("ASML", "Forex Changes on Cash"), "2021"] == pytest.approx(
        net_change - 100 * 1.2
    )
    # Without a beginning balance the period keeps its converted values.
    assert result.loc[("ASML", "Net Change in Cash"), "2020"] == pytest.approx(110)


def _cash_statement(rows, ticker="SAP"):
    periods = ["2020", "2021", "2022"]
    return pd.DataFrame(
        list(rows.values()),
        index=pd.MultiIndex.from_tuples([(ticker, item) for item in rows]),
        columns=periods,
        dtype=float,
    )


def test_cash_flows_excluding_forex_follow_the_source_convention():
    # FinancialModelingPrep: Net Change in Cash includes the exchange rate effect.
    fmp = _cash_statement(
        {
            "Net Change in Cash": [6.0, -1.0, 3.0],
            "Forex Changes on Cash": [1.0, 2.0, -1.0],
            "Cash Beginning of Period": [100.0, 106.0, 105.0],
            "Cash End of Period": [106.0, 105.0, 108.0],
        }
    )
    # Yahoo Finance: Net Change in Cash excludes it.
    yahoo = fmp.copy()
    yahoo.loc[("SAP", "Net Change in Cash")] = [5.0, -3.0, 4.0]

    expected = [5.0, -3.0, 4.0]
    assert (
        currencies_model.get_cash_flows_excluding_forex(fmp, "SAP").tolist() == expected
    )
    assert (
        currencies_model.get_cash_flows_excluding_forex(yahoo, "SAP").tolist()
        == expected
    )


def test_convert_currencies_reconciles_cash_without_a_forex_row():
    statement = _cash_statement(
        {
            "Net Change in Cash": [5.0, -3.0, 4.0],
            "Cash Beginning of Period": [100.0, 105.0, 102.0],
            "Cash End of Period": [105.0, 102.0, 106.0],
        }
    )
    periods = statement.columns
    average_rates = pd.DataFrame({"SAP": [1.1, 1.2, 1.3]}, index=periods)
    closing_rates = pd.DataFrame({"SAP": [1.15, 1.25, 1.35]}, index=periods)

    result = currencies_model.convert_currencies(
        statement,
        pd.Series({"SAP": "EURUSD=X"}),
        average_rates,
        item_exchange_rate_data={
            "Cash End of Period": closing_rates,
            "Cash Beginning of Period": closing_rates.shift(1),
        },
    )

    # The ticker columns are used as the rates of that ticker, and the missing Forex Changes
    # on Cash row is added with the exchange rate effect.
    forex = result.loc[("SAP", "Forex Changes on Cash"), "2021"]
    assert forex == pytest.approx(102 * 1.25 - 105 * 1.15 - (-3) * 1.2)
    assert result.loc[("SAP", "Net Change in Cash"), "2021"] == pytest.approx(
        102 * 1.25 - 105 * 1.15
    )


def test_statement_exchange_rates_follow_the_fiscal_period():
    days = pd.period_range("2019-01-01", "2022-12-31", freq="D")
    daily = pd.DataFrame({"EURUSD=X": np.linspace(1, 2, len(days))}, index=days)
    reference = daily["EURUSD=X"].set_axis(days.to_timestamp())
    periods = pd.PeriodIndex(["2020", "2021", "2022"], freq="Y")
    end_dates = pd.DataFrame(
        [pd.to_datetime(["2020-06-30", "2021-06-30", "2022-06-30"])],
        index=["MSFT"],
        columns=periods,
    )
    currencies = pd.Series({"MSFT": "EURUSD=X", "NONE": np.nan})

    closing, average, opening = (
        currencies_model.get_statement_exchange_rates(
            daily, end_dates, currencies, quarter=False, rate=rate
        )["MSFT"]
        for rate in ["closing", "average", "opening"]
    )

    assert closing.iloc[1] == pytest.approx(reference["2021-06-30"])
    assert average.iloc[1] == pytest.approx(reference["2020-07-01":"2021-06-30"].mean())
    assert opening.iloc[1] == pytest.approx(reference["2020-06-30"])
    # A weekend end date takes the last rate before it.
    weekend = end_dates.copy()
    weekend.iloc[0, 0] = pd.Timestamp("2020-06-28")
    daily_weekdays = daily[days.to_timestamp().dayofweek < 5]
    assert currencies_model.get_statement_exchange_rates(
        daily_weekdays, weekend, currencies, quarter=False
    )["MSFT"].iloc[0] == pytest.approx(reference["2020-06-26"])


def test_minor_currency_units_convert_by_their_factor():
    # A rate from pounds to pence is 100 times the rate to pounds, and the other way round.
    assert currencies_model.get_minor_unit_factor("GBP", "GBp") == 100
    assert currencies_model.get_minor_unit_factor("GBp", "GBP") == pytest.approx(0.01)
    assert currencies_model.get_minor_unit_factor("EUR", "USD") == 1
    # The native USD/ZAc quote is in cents already.
    assert currencies_model.get_minor_unit_factor("USD", "ZAc") == 1

    assert currencies_model.get_major_currency("GBp") == "GBP"
    assert currencies_model.get_major_currency("ILA") == "ILS"
    assert currencies_model.get_major_currency("USD") == "USD"

    assert currencies_model.is_same_currency("EUR", "EUR")
    assert not currencies_model.is_same_currency("GBP", "GBp")


def test_get_fx_ticker_uses_the_native_symbol_where_one_exists():
    assert currencies_model.get_fx_ticker("EUR", "USD") == "EURUSD=X"
    assert currencies_model.get_fx_ticker("USD", "GBp") == "USDGBp=X"
    assert currencies_model.get_fx_ticker("USD", "ZAc") == "USDZAC"


def _change_of_reporting_currency():
    """A company reporting in GBP until 2021 and in USD from 2022, with USD prices."""
    periods = pd.PeriodIndex(["2020", "2021", "2022"], freq="Y")
    reported = pd.DataFrame([["GBP", "GBP", "USD"]], index=["SHEL"], columns=periods)
    days = pd.period_range("2019-01-01", "2022-12-31", freq="D")
    daily = pd.DataFrame(
        {"GBPUSD=X": np.linspace(1.2, 1.4, len(days)), "USDUSD=X": 1.0}, index=days
    )
    period_ends = pd.DataFrame(
        [[pd.Timestamp(f"{year}-12-31") for year in (2020, 2021, 2022)]],
        index=["SHEL"],
        columns=periods,
    )
    return periods, reported, daily, period_ends


def test_determine_currencies_keeps_the_pair_of_every_period(caplog):
    periods, reported, _, _ = _change_of_reporting_currency()

    pairs, currencies = currencies_model.determine_currencies(
        reported, pd.Series({"SHEL": "USD"})
    )

    assert pairs["SHEL"] == "USDUSD=X"
    assert pairs.attrs["pairs"].loc["SHEL"].tolist() == [
        "GBPUSD=X",
        "GBPUSD=X",
        "USDUSD=X",
    ]
    assert currencies == ["GBPUSD=X", "USDUSD=X"]
    # The input is left as it is.
    assert reported.loc["SHEL"].tolist() == ["GBP", "GBP", "USD"]
    assert "SHEL (GBP from 2020, USD from 2022)" in caplog.text
    assert currencies_model.get_period_currencies(pairs, "SHEL", periods).tolist() == [
        "GBPUSD=X",
        "GBPUSD=X",
        "USDUSD=X",
    ]


def test_statements_are_translated_from_the_currency_of_each_period():
    periods, reported, daily, period_ends = _change_of_reporting_currency()
    pairs, _ = currencies_model.determine_currencies(
        reported, pd.Series({"SHEL": "USD"})
    )

    closing = currencies_model.get_statement_exchange_rates(
        daily, period_ends, pairs, quarter=False, rate="closing"
    )

    # The GBP years take GBPUSD at their year end, the USD year a rate of one.
    assert closing["SHEL"].tolist() == pytest.approx(
        [
            daily.loc["2020-12-31", "GBPUSD=X"],
            daily.loc["2021-12-31", "GBPUSD=X"],
            1.0,
        ]
    )

    statement = pd.DataFrame(
        [[100.0, 120.0, 150.0]],
        index=pd.MultiIndex.from_tuples([("SHEL", "Total Assets")]),
        columns=periods,
    )
    translated = currencies_model.convert_currencies(statement, pairs, closing)

    assert translated.loc[("SHEL", "Total Assets")].tolist() == pytest.approx(
        [
            100.0 * daily.loc["2020-12-31", "GBPUSD=X"],
            120.0 * daily.loc["2021-12-31", "GBPUSD=X"],
            150.0,
        ]
    )

    # Rates per currency pair rather than per ticker work the same way.
    by_pair = pd.DataFrame(
        {"GBPUSD=X": closing["SHEL"], "USDUSD=X": 1.0}, index=periods
    )
    pd.testing.assert_frame_equal(
        currencies_model.convert_currencies(statement, pairs, by_pair), translated
    )


@pytest.mark.parametrize(
    ("symbol", "currency"),
    [
        ("BTCUSD", "USD"),
        ("BTC-USD", "USD"),
        ("ETHEUR", "EUR"),
        ("EURUSD=X", "USD"),
        ("AAPL", None),
        ("SMALL", None),
        ("ASML.AS", None),
        ("ETHBTC", None),
        ("BTCUSDT", None),
        # The provider's commodity symbols, in dollars or US cents, and the futures they
        # stand for.
        ("GCUSD", "USD"),
        ("ALIUSD", "USD"),
        ("CTUSX", "USX"),
        ("GC=F", "USD"),
        ("^STOXX50E", None),
    ],
)
def test_the_quote_currency_of_a_pair_is_read_from_its_symbol(symbol, currency):
    assert currencies_model.get_quote_currency(symbol) == currency


def test_a_half_year_is_averaged_over_its_six_months_next_to_a_quarterly_reporter():
    days = pd.date_range("2024-07-01", "2025-12-31")
    rates = pd.DataFrame({"USDGBP=X": 1.0}, index=days)
    rates.loc["2025-04-01":"2025-06-30", "USDGBP=X"] = 2.0
    quarters = pd.PeriodIndex(["2025Q1", "2025Q2", "2025Q3", "2025Q4"], freq="Q")
    ends = pd.DataFrame(
        [list(quarters.to_timestamp(how="end").normalize())],
        index=["RIO.L"],
        columns=quarters,
    )
    currencies = pd.Series({"RIO.L": "USDGBP=X"})
    # RIO.L reports half-years: the Q1 and Q3 columns are there for another ticker.
    reported = pd.DataFrame(
        [[False, True, False, True]], index=["RIO.L"], columns=quarters
    )

    average = currencies_model.get_statement_exchange_rates(
        rates, ends, currencies, quarter=True, rate="average", reported_periods=reported
    )
    opening = currencies_model.get_statement_exchange_rates(
        rates, ends, currencies, quarter=True, rate="opening", reported_periods=reported
    )
    alone = currencies_model.get_statement_exchange_rates(
        rates, ends[quarters[[1, 3]]], currencies, quarter=True, rate="average"
    )

    # The first half-year starts six months before its end, on 30 December 2024.
    january_to_june = rates.loc["2024-12-31":"2025-06-30", "USDGBP=X"].mean()
    assert average.loc[quarters[1], "RIO.L"] == pytest.approx(january_to_june)
    assert average.loc[quarters[3], "RIO.L"] == pytest.approx(1.0)
    assert opening.loc[quarters[3], "RIO.L"] == pytest.approx(2.0)
    # On its own, the first half-year also takes six months, not one quarter.
    assert alone.loc[quarters[1], "RIO.L"] == pytest.approx(january_to_june)
