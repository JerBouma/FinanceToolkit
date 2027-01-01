"""Tests of the price basis: market values at the traded close, consistent OHLC in the technicals,
no look-ahead in the option inputs and an expected market return in the CAPM."""

import numpy as np
import pandas as pd
import pytest


def test_market_cap_uses_the_traded_close(test_toolkit):
    market_cap = test_toolkit.ratios.get_market_cap(rounding=None)
    shares = test_toolkit._income_statement.loc[:, "Weighted Average Shares Diluted", :]
    close = test_toolkit.get_historical_data(period="yearly")["Close"]["AAPL"]
    year = pd.Period("2021", freq="Y")

    # 177.57 is Apple's close at the end of 2021; the dividend-adjusted price is lower.
    assert market_cap.loc["AAPL", year] == pytest.approx(
        close.loc[year] * shares.loc["AAPL", year], rel=1e-6
    )


def test_cost_of_equity_uses_a_market_risk_premium(test_toolkit):
    default = test_toolkit.models.get_weighted_average_cost_of_capital(rounding=None)
    given = test_toolkit.models.get_weighted_average_cost_of_capital(
        market_risk_premium=0.05, rounding=None
    )

    # The cost of equity no longer follows each year's benchmark return down (2022), and a
    # given premium replaces the benchmark's average one.
    assert (default.loc["AAPL"].loc["Cost of Equity"].dropna() > 0).all()
    assert (
        not given.loc["AAPL"]
        .loc["Cost of Equity"]
        .equals(default.loc["AAPL"].loc["Cost of Equity"])
    )


def test_bounded_indicators_stay_within_their_bounds(test_toolkit):
    williams = test_toolkit.technicals.get_williams_percent_r().dropna(how="all")
    stochastic = test_toolkit.technicals.get_stochastic_oscillator().dropna(how="all")

    assert williams.min().min() >= -100 - 1e-9 and williams.max().max() <= 1e-9
    assert stochastic.min().min() >= -1e-9 and stochastic.max().max() <= 100 + 1e-9


def test_option_volatility_only_uses_the_year_before(test_toolkit):
    options = test_toolkit.options
    returns = options._daily_historical["Return"]["AAPL"]
    date = returns.index[400]

    expected = returns.iloc[400 - 251 : 401].std() * np.sqrt(252)

    assert options._volatility.loc[date, "AAPL"] == pytest.approx(expected)
    # The dividend yield of a date is between zero and a plausible yield.
    dividend_yield = options._daily_dividend_yield.loc[date, "AAPL"]
    assert 0 <= dividend_yield < 0.05  # noqa: PLR2004
    assert isinstance(options._dividend_yield_on("AAPL", date), float)


def test_options_inputs_do_not_change_with_later_data(test_toolkit):
    options = test_toolkit.options
    date = options._daily_historical.index[300]
    truncated = options._daily_historical["Return"].loc[:date]

    assert options._volatility.loc[date, "MSFT"] == pytest.approx(
        truncated["MSFT"].iloc[-252:].std() * np.sqrt(252)
    )
    assert isinstance(pd.Period(date), pd.Period)


def test_fmp_adjusted_close_is_not_rounded_to_two_decimals():
    from financetoolkit import fmp_model

    days = pd.period_range("2026-11-05", periods=4, freq="D")
    close = pd.Series([1.1219, 1.1141, 1.1224, 1.1165], index=days)
    rounded = close.round(2)

    # A currency pair pays no dividends: the adjusted close is the close itself.
    assert fmp_model._unrounded_adjusted_close(close, rounded, None).equals(close)
    no_dividends = pd.Series(0.0, index=days)
    assert fmp_model._unrounded_adjusted_close(close, rounded, no_dividends).equals(
        close
    )

    # A dividend of 0.2775 on the third day: the closes before it are multiplied by
    # 1 - 0.2775 / 24.87, so the ex-dividend return is 22.18 / (24.87 - 0.2775) - 1.
    shares = pd.Series([24.47, 24.87, 22.18, 22.49], index=days)
    dividends = pd.Series([0.0, 0.0, 0.2775, 0.0], index=days)
    # FMP's adjusted close also holds a later dividend (1%) and is rounded to cents.
    fmp_adjusted = (
        fmp_model.helpers.dividend_adjusted_close(shares, dividends) * 0.99
    ).round(2)
    adjusted = fmp_model._unrounded_adjusted_close(shares, fmp_adjusted, dividends)
    assert adjusted.iloc[2] / adjusted.iloc[1] - 1 == pytest.approx(
        22.18 / (24.87 - 0.2775) - 1
    )
    assert adjusted.iloc[1] / adjusted.iloc[0] == pytest.approx(24.87 / 24.47)
    # The level is FMP's, unrounded.
    assert adjusted.iloc[2:].tolist() == pytest.approx(
        [22.18 * 0.99, 22.49 * 0.99], abs=0.005
    )


def test_fmp_adjusted_close_does_not_depend_on_the_end_date():
    from financetoolkit import fmp_model

    # A quarterly dividend of 0.5 over two years; FMP adjusts for every one of them up to
    # today and rounds to cents.
    days = pd.period_range("2015-01-01", periods=730, freq="D")
    close = pd.Series(40 * 1.0003 ** np.arange(730), index=days)
    dividends = pd.Series(
        [0.5 if day.day == 1 and day.month % 3 == 0 else 0.0 for day in days],
        index=days,
    )
    fmp_adjusted = fmp_model.helpers.dividend_adjusted_close(close, dividends).round(2)

    # The prices of a short and a long request reach a year past their end dates.
    short = fmp_model._unrounded_adjusted_close(
        close.iloc[:400], fmp_adjusted.iloc[:400], dividends.iloc[:400]
    )
    long = fmp_model._unrounded_adjusted_close(close, fmp_adjusted, dividends)

    assert short.iloc[0] == pytest.approx(long.iloc[0], rel=1e-5)
    assert short.iloc[0] == pytest.approx(fmp_adjusted.iloc[0], abs=0.005)
    # The returns are those of the close and the dividends in both.
    pd.testing.assert_series_equal(
        short.pct_change(), long.iloc[:400].pct_change(), rtol=1e-12
    )


def test_a_return_without_dividends_is_the_price_return(monkeypatch):
    from financetoolkit import Toolkit, toolkit_controller

    columns = []

    def historical_data(**kwargs):
        columns.append(kwargs["return_column"])
        return pd.DataFrame(), []

    monkeypatch.setattr(toolkit_controller, "_get_historical_data", historical_data)
    toolkit = Toolkit(
        ["KO"], api_key="FINANCIAL_MODELING_PREP_KEY", start_date="2025-01-01"
    )
    monkeypatch.setattr(toolkit, "get_treasury_data", lambda **kwargs: None)

    toolkit.get_historical_data(include_dividends=False)
    toolkit.get_historical_data(include_dividends=True, overwrite=True)

    # The adjusted close holds the dividends, so without them the Return is on the Close.
    assert columns == ["Close", "Adj Close"]


def test_equal_highs_stay_equal_after_the_adjustment():
    from financetoolkit.technicals.technicals_controller import Technicals

    # AT&T (T) with the adjusted close as Yahoo Finance returns it.
    prices = pd.DataFrame.from_dict(
        {
            "2024-05-31": [18.27, 17.47, 18.22, 16.19063377380371],
            "2024-06-03": [18.33, 17.96, 18.01, 16.004024505615234],
            "2024-06-04": [18.36, 17.9, 18.35, 16.306156158447266],
            "2024-06-05": [18.32, 18.16, 18.3, 16.261722564697266],
            "2024-06-06": [18.45, 18.22, 18.28, 16.24395179748535],
            "2024-06-07": [18.22, 17.97, 18.1, 16.083999633789062],
            "2024-06-10": [18.04, 17.75, 17.86, 15.870729446411133],
            "2024-06-11": [17.95, 17.73, 17.86, 15.870729446411133],
            "2024-06-12": [18.04, 17.57, 17.61, 15.648574829101562],
            "2024-06-13": [17.68, 17.42, 17.67, 15.701891899108887],
            "2024-06-14": [17.75, 17.49, 17.64, 15.6752347946167],
            "2024-06-17": [17.7, 17.49, 17.67, 15.701891899108887],
            "2024-06-18": [18.2, 17.86, 18.05, 16.039567947387695],
            "2024-06-20": [18.16, 17.9, 18.11, 16.092884063720703],
            "2024-06-21": [18.45, 18.07, 18.4, 16.350584030151367],
        },
        orient="index",
        columns=["High", "Low", "Close", "Adj Close"],
    )
    prices.index = pd.PeriodIndex(prices.index, freq="D")
    prices["Open"] = prices["Close"]
    prices["Volume"] = 1e6
    prices["Dividends"] = 0.0
    historical = pd.concat({"T": prices}, axis=1).swaplevel(axis=1)
    technicals = Technicals(["T"], {"daily": historical})

    # The high of 18.45 came on 6 June and again on the last day, and the latest one counts.
    # TA-Lib gives the same values.
    aroon = technicals.get_aroon_indicator().iloc[-1]
    assert aroon["Aroon Up"].item() == pytest.approx(100)
    assert aroon["Aroon Down"].item() == pytest.approx(64.2857)

    # The close takes the same factor, so a close at the high of its day stays at the high.
    prices.loc["2024-06-21", "Close"] = 18.45
    prices.loc["2024-06-21", "Adj Close"] = 18.45 * 0.8886191
    historical = pd.concat({"T": prices}, axis=1).swaplevel(axis=1)
    at_the_high = Technicals(["T"], {"daily": historical})._get_historical_data(
        "daily", "Adj Close"
    )
    assert at_the_high["Adj Close"]["T"].iloc[-1] == at_the_high["High"]["T"].iloc[-1]

    # A dividend still changes the factor from its ex-dividend date.
    prices.loc["2024-06-14":, "Adj Close"] *= 1.01
    prices.loc["2024-06-14", "Dividends"] = 0.18
    historical = pd.concat({"T": prices}, axis=1).swaplevel(axis=1)
    adjusted = Technicals(["T"], {"daily": historical})._get_historical_data(
        "daily", "Adj Close"
    )
    factor = adjusted["High"]["T"] / prices["High"]
    assert factor.iloc[-1] / factor.iloc[0] == pytest.approx(1.01, rel=1e-6)
