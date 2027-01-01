# ruff: noqa
"""Toolkit Controller Tests""" ""
import inspect
import logging

import numpy as np
import pandas as pd
import pytest

from financetoolkit.utilities import error_model
from financetoolkit import Toolkit, yfinance_model
from financetoolkit.utilities.error_model import InvalidArgumentError

balance_dataset = pd.read_pickle("tests/datasets/balance_dataset.pickle")
income_dataset = pd.read_pickle("tests/datasets/income_dataset.pickle")
cash_dataset = pd.read_pickle("tests/datasets/cash_dataset.pickle")
historical_dataset = pd.read_pickle("tests/datasets/historical_dataset.pickle")
risk_free_rate = pd.read_pickle("tests/datasets/risk_free_rate.pickle")
treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")


def test_toolkit_balance(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.get_balance_sheet_statement())
    recorder.capture(toolkit.get_balance_sheet_statement(growth=True))
    recorder.capture(toolkit.get_balance_sheet_statement(growth=True, lag=[1, 2, 3]))


def test_toolkit_income(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=income_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.get_income_statement())
    recorder.capture(toolkit.get_income_statement(growth=True))
    recorder.capture(toolkit.get_income_statement(growth=True, lag=[1, 2, 3]))


def test_toolkit_cash(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.get_cash_flow_statement())
    recorder.capture(toolkit.get_cash_flow_statement(growth=True))
    recorder.capture(toolkit.get_cash_flow_statement(growth=True, lag=[1, 2, 3]))


def test_toolkit_common_size_statements(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    recorder.capture(toolkit.get_balance_sheet_statement(common_size=True))
    recorder.capture(toolkit.get_income_statement(common_size=True))
    recorder.capture(toolkit.get_income_statement(common_size=True, trailing=2))
    recorder.capture(toolkit.get_cash_flow_statement(common_size=True))
    recorder.capture(toolkit.get_cash_flow_statement(common_size=True, trailing=2))


def test_toolkit_common_size_shares_are_lines_over_their_base():
    """Each line is divided by the revenue (income, cash flow) or total assets (balance sheet) of its ticker and period."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2017-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    income = toolkit.get_income_statement(rounding=12)
    trailing_income = toolkit.get_income_statement(trailing=2, rounding=12)
    balance = toolkit.get_balance_sheet_statement(rounding=12)
    cash = toolkit.get_cash_flow_statement(rounding=12)
    trailing_cash = toolkit.get_cash_flow_statement(trailing=2, rounding=12)

    for ticker in ["AAPL", "MSFT"]:
        revenue = income.loc[ticker].loc["Revenue"]
        trailing_revenue = trailing_income.loc[ticker].loc["Revenue"]

        shares = toolkit.get_income_statement(common_size=True, rounding=12).loc[ticker]
        assert shares.loc["Revenue"].eq(1).all()
        pd.testing.assert_series_equal(
            shares.loc["Cost of Goods Sold"],
            income.loc[ticker].loc["Cost of Goods Sold"] / revenue,
            check_names=False,
        )
        # Share counts and per-share figures are no amounts, so they are left out.
        assert not shares.index.isin(["EPS", "Weighted Average Shares"]).any()

        trailing_shares = toolkit.get_income_statement(
            common_size=True, trailing=2, rounding=12
        ).loc[ticker]
        pd.testing.assert_series_equal(
            trailing_shares.loc["Net Income"],
            trailing_income.loc[ticker].loc["Net Income"] / trailing_revenue,
            check_names=False,
        )

        shares = toolkit.get_balance_sheet_statement(common_size=True, rounding=12).loc[
            ticker
        ]
        assert shares.loc["Total Assets"].eq(1).all()
        pd.testing.assert_series_equal(
            shares.loc["Total Equity"],
            balance.loc[ticker].loc["Total Equity"]
            / balance.loc[ticker].loc["Total Assets"],
            check_names=False,
        )

        shares = toolkit.get_cash_flow_statement(common_size=True, rounding=12).loc[
            ticker
        ]
        pd.testing.assert_series_equal(
            shares.loc["Free Cash Flow"],
            cash.loc[ticker].loc["Free Cash Flow"] / revenue.reindex(cash.columns),
            check_names=False,
        )

        trailing_shares = toolkit.get_cash_flow_statement(
            common_size=True, trailing=2, rounding=12
        ).loc[ticker]
        pd.testing.assert_series_equal(
            trailing_shares.loc["Operating Cash Flow"],
            trailing_cash.loc[ticker].loc["Operating Cash Flow"]
            / trailing_revenue.reindex(cash.columns),
            check_names=False,
        )


def test_toolkit_common_size_without_a_base_is_nan():
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=income_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    income = toolkit._income_statement.copy()
    period = income.columns[-1]
    income.loc[("AAPL", "Revenue"), period] = 0
    toolkit._income_statement = income

    shares = toolkit.get_income_statement(common_size=True)

    assert shares.loc["AAPL"][period].isna().all()
    assert shares.loc["MSFT"][period].notna().any()


def test_toolkit_common_size_refuses_growth():
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    for method in (
        toolkit.get_balance_sheet_statement,
        toolkit.get_income_statement,
        toolkit.get_cash_flow_statement,
    ):
        with pytest.raises(InvalidArgumentError, match="transform='diff'"):
            method(common_size=True, growth=True)


def test_toolkit_historical(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.get_historical_data(period="yearly").round(0))


def test_toolkit_ratios(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        historical=historical_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.ratios.get_debt_to_assets_ratio())
    recorder.capture(toolkit.ratios.get_debt_to_assets_ratio(growth=True))
    recorder.capture(
        toolkit.ratios.get_debt_to_assets_ratio(growth=True, lag=[1, 2, 3])
    )


def test_toolkit_models(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.models.get_dupont_analysis())
    recorder.capture(toolkit.models.get_dupont_analysis(growth=True))
    recorder.capture(toolkit.models.get_dupont_analysis(growth=True, lag=[1, 2, 3]))


def test_toolkit_performance(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        historical=historical_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.performance.get_beta())
    recorder.capture(toolkit.performance.get_beta(growth=True))
    recorder.capture(toolkit.performance.get_beta(growth=True, lag=[1, 2, 3]))


def test_toolkit_risk(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        historical=historical_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.risk.get_conditional_value_at_risk())
    recorder.capture(
        toolkit.risk.get_conditional_value_at_risk(
            period="yearly", within_period=True, growth=True
        )
    )
    recorder.capture(
        toolkit.risk.get_conditional_value_at_risk(
            period="yearly", within_period=True, growth=True, lag=[1, 2, 3]
        )
    )


def test_toolkit_technicals(recorder):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        historical=historical_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    recorder.capture(toolkit.technicals.collect_all_indicators().round(0))
    recorder.capture(toolkit.technicals.collect_all_indicators(growth=True).round(0))
    recorder.capture(
        toolkit.technicals.collect_all_indicators(growth=True, lag=[1, 2, 3]).round(0)
    )


def test_toolkit_converts_each_period_once(monkeypatch):
    """Module access asks for every period, which is converted once per daily data."""
    from financetoolkit import toolkit_controller

    conversions = []
    convert = toolkit_controller._convert_daily_to_other_period

    def counted_convert(**kwargs):
        conversions.append(kwargs["period"])
        return convert(**kwargs)

    monkeypatch.setattr(
        toolkit_controller, "_convert_daily_to_other_period", counted_convert
    )

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    # The first request also converts the treasury data to the period.
    first = toolkit.get_historical_data(period="monthly")
    conversions_after_first = len(conversions)
    toolkit.get_historical_data(period="monthly")
    assert len(conversions) == conversions_after_first

    # The data is kept unrounded, so another rounding rounds the same conversion.
    rounded = toolkit.get_historical_data(period="monthly", rounding=0)
    assert len(conversions) == conversions_after_first
    assert not rounded.equals(first)


def test_toolkit_cash_flow_trailing_keeps_the_cash_balances():
    """A trailing window starts with the first period's cash and ends with the last's."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        cash=cash_dataset,
        convert_currency=False,
        start_date="2017-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    statement = toolkit.get_cash_flow_statement(rounding=None).loc["AAPL"]
    trailing = toolkit.get_cash_flow_statement(trailing=2, rounding=None).loc["AAPL"]

    periods = statement.columns
    for previous, current in zip(periods[:-1], periods[1:]):
        assert (
            trailing.loc["Cash End of Period", current]
            == statement.loc["Cash End of Period", current]
        )
        assert (
            trailing.loc["Cash Beginning of Period", current]
            == statement.loc["Cash Beginning of Period", previous]
        )
        assert trailing.loc["Net Change in Cash", current] == (
            statement.loc["Net Change in Cash", [previous, current]].sum()
        )

    assert pd.isna(trailing.loc["Cash End of Period", periods[0]])


def test_toolkit_income_trailing_does_not_sum_the_tax_rate():
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=income_dataset,
        convert_currency=False,
        start_date="2017-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    statement = toolkit.get_income_statement()

    # Yahoo Finance statements hold a Tax Rate for Calcs row, a ratio.
    income = toolkit._income_statement
    tax_rate = income.xs("Net Income", level=1, drop_level=False) * 0 + 0.21
    tax_rate.index = pd.MultiIndex.from_tuples(
        [(ticker, "Tax Rate for Calcs") for ticker, _ in tax_rate.index]
    )
    toolkit._income_statement = pd.concat([income, tax_rate])

    trailing = toolkit.get_income_statement(trailing=2).loc["AAPL"]

    assert trailing.loc["Tax Rate for Calcs"].dropna().eq(0.21).all()
    assert len(trailing.loc["Tax Rate for Calcs"].dropna()) > 0
    assert (
        trailing.loc["Weighted Average Shares"].iloc[-1]
        == statement.loc["AAPL"].loc["Weighted Average Shares"].iloc[-1]
    )
    assert trailing.loc["Revenue"].iloc[-1] == pytest.approx(
        statement.loc["AAPL"].loc["Revenue"].iloc[-2:].sum()
    )


def test_toolkit_period_risk_free_rate_is_the_average_daily_yield():
    """The yield of a period is the average of its daily yields, not its last one."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    treasury = toolkit.get_treasury_data(period="quarterly", rounding=None)
    daily_yield = treasury_data.xs("10 Year", level=1, axis=1)["Adj Close"]
    # Unrounded, as the modules calculate with it.
    expected = daily_yield.groupby(daily_yield.index.asfreq("Q")).mean()

    period_rate = toolkit._quarterly_risk_free_rate["Adj Close"]
    pd.testing.assert_series_equal(
        period_rate, expected.reindex(period_rate.index), check_names=False
    )
    # The treasury data itself keeps the closing yield of each period.
    last_yield = daily_yield.groupby(daily_yield.index.asfreq("Q")).last()
    pd.testing.assert_series_equal(
        treasury["Adj Close", "10 Year"],
        last_yield.reindex(treasury.index),
        check_names=False,
    )


def _fiscal_exchange_rate_toolkit():
    toolkit = Toolkit(
        tickers=["AAPL"],
        income=income_dataset.loc[["AAPL"]],
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    days = pd.period_range("2019-01-01", "2023-12-31", freq="D")
    rates = pd.Series(range(len(days)), index=days, dtype=float) / 1000 + 1
    toolkit._daily_exchange_rate_data = pd.DataFrame({("Adj Close", "EURUSD=X"): rates})
    toolkit._statement_currencies = pd.Series({"AAPL": "EURUSD=X"})
    # Apple's fiscal years end on the last Saturday of September.
    toolkit._statistics_statement = pd.DataFrame(
        [["2020-09-26", "2021-09-25", "2022-09-24", "2023-09-30"]],
        index=pd.MultiIndex.from_tuples([("AAPL", "Period End Date")]),
        columns=income_dataset.columns,
    )
    return toolkit, rates.set_axis(days.to_timestamp())


def test_toolkit_statement_exchange_rates_use_the_fiscal_period():
    toolkit, rates = _fiscal_exchange_rate_toolkit()
    statement = toolkit._income_statement

    closing = toolkit._get_statement_exchange_rates(statement, rate="closing")["AAPL"]
    average = toolkit._get_statement_exchange_rates(statement, rate="average")["AAPL"]
    opening = toolkit._get_statement_exchange_rates(statement, rate="opening")["AAPL"]

    # The closing rate is the rate on the fiscal year end, not on 31 December.
    assert closing[pd.Period("2021", "Y")] == pytest.approx(rates["2021-09-25"])
    # The average runs from the day after the previous fiscal year end to this one.
    assert average[pd.Period("2021", "Y")] == pytest.approx(
        rates["2020-09-27":"2021-09-25"].mean()
    )
    # The first period has no previous period, so its window is the year before its end.
    assert average[pd.Period("2020", "Y")] == pytest.approx(
        rates["2019-09-27":"2020-09-26"].mean()
    )
    assert opening[pd.Period("2022", "Y")] == pytest.approx(rates["2021-09-25"])


def test_toolkit_period_end_dates_fall_back_to_the_label():
    toolkit, _ = _fiscal_exchange_rate_toolkit()
    toolkit._statistics_statement = pd.DataFrame()
    toolkit._fiscal_year_adjustments = {
        "AAPL": [{"fiscal_year": 2023, "calendar_year": 2022}]
    }

    end_dates = toolkit._get_period_end_dates(toolkit._income_statement).loc["AAPL"]

    assert end_dates[pd.Period("2021", "Y")] == pd.Timestamp("2021-12-31")
    # A label moved back a year ends at the latest on 31 May of the next year.
    assert end_dates[pd.Period("2022", "Y")] == pd.Timestamp("2023-05-31")


def test_toolkit_statement_exchange_rates_are_not_rounded(monkeypatch):
    from financetoolkit import toolkit_controller

    captured = {}

    def fake_historical_data(**kwargs):
        captured["rounding"] = kwargs["rounding"]
        days = pd.period_range("2022-01-01", "2022-01-10", freq="D")
        frame = pd.DataFrame(
            {
                (column, "KRWUSD=X"): [0.000771234] * len(days)
                for column in ["Open", "High", "Low", "Close", "Adj Close"]
            },
            index=days,
        )
        return frame, []

    monkeypatch.setattr(
        toolkit_controller, "_get_historical_data", fake_historical_data
    )

    toolkit = Toolkit(
        tickers=["AAPL"],
        income=income_dataset.loc[["AAPL"]],
        convert_currency=False,
        start_date="2022-01-01",
        end_date="2022-01-10",
        sleep_timer=False,
    )
    toolkit._currencies = ["KRWUSD=X"]

    returned = toolkit.get_exchange_rates()

    # Fetched unrounded for the statement translation; only the returned rates are rounded.
    assert captured["rounding"] is None
    assert (
        toolkit._daily_exchange_rate_data[("Adj Close", "KRWUSD=X")].iloc[0]
        == 0.000771234
    )
    assert returned["Adj Close"].iloc[0] == 0.0008


def _counting_toolkit(test_toolkit):
    """
    A Toolkit without data whose retrieval methods record what they retrieve and take it
    from the test Toolkit, so a test can tell what a module loads.
    """
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="",
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    calls = []

    def statement_getter(name):
        def getter(*args, **kwargs):
            calls.append(name)
            setattr(toolkit, f"_{name}", getattr(test_toolkit, f"_{name}"))

        return getter

    for name in ("balance_sheet_statement", "income_statement", "cash_flow_statement"):
        setattr(toolkit, f"get_{name}", statement_getter(name))

    def get_historical_data(period="daily", **kwargs):
        calls.append(f"{period} prices")
        test_toolkit.get_historical_data(period=period)
        for attribute in (
            "_daily_historical_data",
            "_daily_risk_free_rate",
            f"_{period}_historical_data",
            f"_{period}_risk_free_rate",
        ):
            setattr(toolkit, attribute, getattr(test_toolkit, attribute))

    def get_intraday_data(*args, **kwargs):
        calls.append("intraday prices")

    def get_profile(*args, **kwargs):
        # The test Toolkit has no profiles; the models that read them leave them out.
        calls.append("profile")
        return pd.DataFrame()

    toolkit.get_historical_data = get_historical_data
    toolkit.get_intraday_data = get_intraday_data
    toolkit.get_profile = get_profile

    return toolkit, calls


def test_module_access_loads_nothing(test_toolkit):
    toolkit, calls = _counting_toolkit(test_toolkit)
    toolkit._intraday_period = "1hour"

    for module in (
        "ratios",
        "models",
        "options",
        "technicals",
        "performance",
        "risk",
        "econometrics",
    ):
        getattr(toolkit, module)

    assert calls == []


def test_ratio_loads_only_the_statement_it_uses(test_toolkit):
    toolkit, calls = _counting_toolkit(test_toolkit)

    gross_margin = toolkit.ratios.get_gross_margin()

    assert calls == ["income_statement"]
    pd.testing.assert_frame_equal(gross_margin, test_toolkit.ratios.get_gross_margin())


def test_valuation_ratio_loads_prices(test_toolkit):
    toolkit, calls = _counting_toolkit(test_toolkit)

    price_to_book = toolkit.ratios.get_price_to_book_ratio()

    assert "yearly prices" in calls
    assert "cash_flow_statement" not in calls
    pd.testing.assert_frame_equal(
        price_to_book, test_toolkit.ratios.get_price_to_book_ratio()
    )


def test_weekly_metric_loads_only_the_weekly_period(test_toolkit):
    toolkit, calls = _counting_toolkit(test_toolkit)
    toolkit._intraday_period = "1hour"

    performance = toolkit.performance
    within_weeks = performance.get_sharpe_ratio(period="weekly")
    rolling_weeks = performance.get_sharpe_ratio(period="weekly", rolling=4)

    # The daily prices are the base the weekly prices are converted from; no other period
    # and no intraday data is retrieved.
    assert set(calls) == {"weekly prices", "daily prices"}
    assert set(performance._historical_data) == {"weekly", "daily"}
    assert set(performance._within_historical_data) == {"weekly"}
    pd.testing.assert_frame_equal(
        within_weeks, test_toolkit.performance.get_sharpe_ratio(period="weekly")
    )
    pd.testing.assert_frame_equal(
        rolling_weeks,
        test_toolkit.performance.get_sharpe_ratio(period="weekly", rolling=4),
    )


def test_repeated_module_access_does_not_retrieve_again(test_toolkit):
    toolkit, calls = _counting_toolkit(test_toolkit)
    # The Models module requires an API key to retrieve statements.
    toolkit._api_key = "API_KEY"

    toolkit.ratios.get_gross_margin()
    toolkit.ratios.get_gross_margin()
    altman_z_score = toolkit.models.get_altman_z_score()

    # The Toolkit keeps the statements it retrieved, so only the first use retrieves one.
    assert calls.count("income_statement") == 1
    pd.testing.assert_frame_equal(
        altman_z_score, test_toolkit.models.get_altman_z_score()
    )


def test_collection_without_statements_fails_once():
    toolkit = Toolkit(
        tickers=["QQQ"],
        api_key="",
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    calls = []

    for name in ("balance_sheet_statement", "income_statement", "cash_flow_statement"):
        setattr(toolkit, f"get_{name}", lambda name=name: calls.append(name))

    assert toolkit.ratios.get_gross_margin().empty
    calls.clear()

    # The collection retrieves the statements once before its ratios rather than per ratio.
    assert toolkit.ratios.collect_profitability_ratios().empty
    assert sorted(calls) == [
        "balance_sheet_statement",
        "cash_flow_statement",
        "income_statement",
    ]


def _custom_toolkit(tickers=("AAPL", "MSFT"), **kwargs):
    kwargs.setdefault("start_date", "2019-12-31")
    kwargs.setdefault("end_date", "2023-01-01")
    toolkit = Toolkit(
        tickers=list(tickers),
        historical=kwargs.pop("historical", historical_dataset),
        balance=kwargs.pop("balance", balance_dataset),
        income=kwargs.pop("income", income_dataset),
        cash=kwargs.pop("cash", cash_dataset),
        convert_currency=False,
        sleep_timer=False,
        **kwargs,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data
    return toolkit


def test_supplied_statements_are_never_replaced_by_downloads(monkeypatch):
    toolkit = _custom_toolkit(start_date="2024-06-01", end_date="2025-01-01")

    def fail(*args, **kwargs):
        raise AssertionError("supplied statements must not be downloaded")

    monkeypatch.setattr(
        "financetoolkit.toolkit_controller.collect_financial_statements", fail
    )

    # The window holds none of the supplied periods, which leaves the statements empty.
    assert toolkit.get_balance_sheet_statement().empty
    assert toolkit.get_statistics_statement().empty
    assert toolkit.ratios.get_gross_margin().empty


def test_supplied_statements_keep_only_the_tickers():
    toolkit = _custom_toolkit(tickers=["AAPL"])

    assert toolkit.ratios.get_gross_margin().index.tolist() == ["AAPL"]
    assert _custom_toolkit(tickers=["TSLA"]).get_balance_sheet_statement().empty


def test_supplied_statements_labelled_as_text_are_cut_as_periods():
    income = income_dataset.copy()
    income.columns = income.columns.astype(str)
    toolkit = _custom_toolkit(income=income, start_date="2021-01-01")

    assert [str(period) for period in toolkit.get_income_statement().columns] == [
        "2021",
        "2022",
        "2023",
    ]


def test_supplied_statements_labelled_with_dates_keep_their_period_end():
    income = income_dataset.copy()
    income.columns = ["2020-09-26", "2021-09-25", "2022-09-24", "2023-09-30"]
    toolkit = _custom_toolkit(income=income, start_date="2019-01-01")

    # The fiscal year ending after the end date is left out, and each period keeps its end.
    assert [str(period) for period in toolkit.get_income_statement().columns] == [
        "2020",
        "2021",
        "2022",
    ]
    period_ends = toolkit._statistics_statement.xs("Period End Date", level=1)
    assert period_ends.loc["AAPL", pd.Period("2022", "Y")] == pd.Timestamp("2022-09-24")


def test_a_ticker_without_prices_leaves_the_others_their_ratios():
    historical = historical_dataset.drop(columns="MSFT", level=1)
    price_to_earnings = _custom_toolkit(
        historical=historical
    ).ratios.get_price_to_earnings_ratio()

    assert price_to_earnings.loc["AAPL"].notna().any()
    assert price_to_earnings.loc["MSFT"].isna().all()


def test_sleep_timer_does_not_decide_the_plan():
    toolkit = _custom_toolkit()

    # Without a key nothing paid is requested, whatever the sleep timer says.
    assert toolkit._fmp_plan == "Free"


def test_toolkit_dates_and_tickers_are_checked_after_their_defaults():
    toolkit = _custom_toolkit(start_date=None, end_date="2015-01-01")
    assert toolkit._start_date < toolkit._end_date

    with pytest.raises(ValueError):
        _custom_toolkit(start_date="2023-02-30")
    with pytest.raises(ValueError):
        _custom_toolkit(tickers=[])
    with pytest.raises(TypeError):
        _custom_toolkit(tickers=["AAPL", 1])

    toolkit = _custom_toolkit(tickers=[" aapl ", "SPY"], benchmark_ticker="spy")
    assert toolkit._tickers == ["AAPL"]
    assert toolkit._benchmark_ticker == "SPY"


# FinancialModelingPrep's statistics: AAPL filed with the SEC 40 days after each year (labelled
# 2020 to 2022), while for MSFT, as for a company that does not file with the SEC, the Filing
# Date is the period end, which is not a filing date.
POINT_IN_TIME_STATISTICS = pd.DataFrame(
    [
        ["2021-02-09", "2022-02-09", "2023-02-09"],
        ["2020-12-31", "2021-12-31", "2022-12-31"],
    ],
    index=pd.MultiIndex.from_tuples([("AAPL", "Filing Date"), ("MSFT", "Filing Date")]),
    columns=["2020", "2021", "2022"],
)

POINT_IN_TIME_STATEMENTS = {
    "balance": balance_dataset,
    "income": income_dataset,
    "cashflow": cash_dataset,
}

# Today's consensus as FinancialModelingPrep gives it, for fiscal years reported and to come.
ANALYST_ESTIMATES = pd.DataFrame(
    [
        [6.0, 6.5, 7.0, 7.5, 8.0],
        [6.6, 7.2, 7.7, 8.3, 8.8],
        [5.4, 5.9, 6.3, 6.8, 7.2],
        [30, 30, 30, 20, 10],
        [9.0, 10.0, 11.0, 12.0, 13.0],
        [9.9, 11.0, 12.1, 13.2, 14.3],
        [8.1, 9.0, 9.9, 10.8, 11.7],
        [30, 30, 30, 20, 10],
    ],
    index=pd.MultiIndex.from_product(
        [
            ["AAPL", "MSFT"],
            [
                "Estimated EPS Average",
                "Estimated EPS High",
                "Estimated EPS Low",
                "Number of Analysts EPS",
            ],
        ]
    ),
    columns=pd.PeriodIndex(["2022", "2023", "2024", "2025", "2026"], freq="Y"),
)


def _point_in_time_toolkit(monkeypatch, statistics, end_date, point_in_time=True):
    """A Toolkit retrieving the test statements, without 2023, with the given statistics."""
    from financetoolkit import toolkit_controller  # noqa: PLC0415

    monkeypatch.setattr(
        toolkit_controller,
        "collect_financial_statements",
        lambda tickers, statement, **kwargs: (  # noqa: ARG005
            POINT_IN_TIME_STATEMENTS[statement].loc[tickers, :"2022"],
            statistics,
            [],
            {},
        ),
    )
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="KEY",
        historical=historical_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date=end_date,
        sleep_timer=False,
        point_in_time=point_in_time,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    return toolkit


def _with_analyst_estimates(monkeypatch, toolkit):
    """Serves ANALYST_ESTIMATES to the Toolkit and to its Ratios and Models."""
    from financetoolkit.ratios import ratios_controller  # noqa: PLC0415

    monkeypatch.setattr(
        ratios_controller.ticker_model,
        "collect_per_ticker",
        lambda **kwargs: (ANALYST_ESTIMATES.copy(), []),  # noqa: ARG005
    )
    monkeypatch.setattr(
        toolkit,
        "_collect_per_ticker",
        lambda **kwargs: (ANALYST_ESTIMATES.copy(), []),  # noqa: ARG005
    )

    return toolkit


def test_point_in_time_leaves_out_tickers_without_filing_dates(
    monkeypatch, known_fmp_plan, caplog
):
    toolkit = _point_in_time_toolkit(
        monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30"
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        income = toolkit.get_income_statement()
        balance = toolkit.get_balance_sheet_statement()
        price_to_earnings = toolkit.ratios.get_price_to_earnings_ratio()

    # MSFT's filing dates are its period ends, so it is left out of the statements and of
    # everything calculated from them, and that is logged once.
    assert income.index.get_level_values(0).unique().tolist() == ["AAPL"]
    assert balance.index.get_level_values(0).unique().tolist() == ["AAPL"]
    assert price_to_earnings.index.tolist() == ["AAPL"]
    left_out = [
        record for record in caplog.records if "MSFT is left out" in record.message
    ]
    assert len(left_out) == 1

    # Prices do not come from the statements and keep every ticker.
    assert "MSFT" in toolkit.get_historical_data()["Close"].columns

    # Without point_in_time both tickers are there.
    regular = _point_in_time_toolkit(
        monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30", point_in_time=False
    )
    assert regular.get_income_statement().index.get_level_values(
        0
    ).unique().tolist() == [
        "AAPL",
        "MSFT",
    ]


def test_point_in_time_keeps_the_periods_with_filing_dates(monkeypatch, known_fmp_plan):
    # AAPL has a filing date for 2022 only, MSFT for every year.
    statistics = pd.DataFrame(
        [
            [None, None, "2023-02-02 18:30:00"],
            ["2021-01-20", "2022-01-20", "2023-01-20"],
        ],
        index=pd.MultiIndex.from_tuples(
            [("AAPL", "Accepted Date"), ("MSFT", "Filing Date")]
        ),
        columns=["2020", "2021", "2022"],
    )
    toolkit = _point_in_time_toolkit(monkeypatch, statistics, "2023-06-30")
    revenue = toolkit.get_income_statement().xs("Revenue", level=1)

    assert revenue.index.tolist() == ["AAPL", "MSFT"]
    assert revenue.loc["AAPL", ["2020", "2021"]].isna().all()
    assert (
        revenue.loc["AAPL", "2022"] == income_dataset.loc[("AAPL", "Revenue"), "2022"]
    )
    assert revenue.loc["MSFT"].notna().all()

    # An end date before AAPL's filing (accepted after the close, so public on 3 February)
    # leaves its 2022 out as well, while MSFT had filed it.
    before = _point_in_time_toolkit(monkeypatch, statistics, "2023-02-02")
    revenue = before.get_income_statement().xs("Revenue", level=1)
    assert revenue.loc["AAPL"].isna().all()
    assert revenue.loc["MSFT"].notna().all()


def test_point_in_time_revenue_segments_count_from_the_filing_of_their_statements(
    monkeypatch, known_fmp_plan
):
    # AAPL has a filing date for 2022 only, MSFT for every year.
    statistics = pd.DataFrame(
        [
            [None, None, "2023-02-02 18:30:00"],
            ["2021-01-20", "2022-01-20", "2023-01-20"],
        ],
        index=pd.MultiIndex.from_tuples(
            [("AAPL", "Accepted Date"), ("MSFT", "Filing Date")]
        ),
        columns=["2020", "2021", "2022"],
    )
    segments = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        index=pd.MultiIndex.from_tuples([("AAPL", "iPhone"), ("MSFT", "Windows")]),
        columns=pd.PeriodIndex(["2020", "2021", "2022"], freq="Y"),
    )

    for end_date, aapl in (
        ("2023-06-30", [np.nan, np.nan, 3.0]),
        ("2023-02-02", [np.nan, np.nan, np.nan]),
    ):
        toolkit = _point_in_time_toolkit(monkeypatch, statistics, end_date)
        toolkit._api_key = "KEY"
        monkeypatch.setattr(
            toolkit,
            "_collect_per_ticker",
            lambda **kwargs: (segments.copy(), []),  # noqa: ARG005
        )

        for breakdown in (
            toolkit.get_revenue_product_segmentation(),
            toolkit.get_revenue_geographic_segmentation(),
        ):
            # AAPL's 2022 was accepted after the close of 2 February 2023, so it is public
            # from the 3rd; MSFT had filed every year by then.
            assert breakdown.loc[("MSFT", "Windows")].tolist() == [4.0, 5.0, 6.0]
            np.testing.assert_array_equal(
                breakdown.loc[("AAPL", "iPhone")].to_numpy(), aapl
            )


def test_point_in_time_leaves_out_supplied_statements(caplog):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-06-30",
        sleep_timer=False,
        point_in_time=True,
    )

    # Supplied statements carry no filing dates, so no ticker is left.
    assert toolkit.get_income_statement().empty
    assert any("AAPL, MSFT are left out" in record.message for record in caplog.records)
    # The models say why they have nothing to calculate from.
    assert toolkit.models.get_altman_z_score().empty
    assert any("have no filing dates" in record.message for record in caplog.records)


def test_point_in_time_daily_ratios_apply_figures_from_the_filing_day(
    monkeypatch, known_fmp_plan
):
    daily = _point_in_time_toolkit(
        monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30"
    ).ratios.get_price_to_earnings_ratio(show_daily=True)["AAPL"]
    regular = _point_in_time_toolkit(
        monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30", point_in_time=False
    ).ratios.get_price_to_earnings_ratio(show_daily=True)["AAPL"]

    # AAPL's 2021 was filed on 9 February 2022 and is public from the 10th, so the days
    # before still use the figures of 2020; from then on they match the period ends.
    january = daily.loc["2022-01-03":"2022-02-09"]
    later = daily.loc["2022-02-10":]

    assert not january.empty and not later.empty
    assert not january.equals(regular.loc[january.index])
    pd.testing.assert_series_equal(later, regular.loc[later.index])


def test_point_in_time_analyst_estimates_are_empty_before_today(
    monkeypatch, known_fmp_plan, caplog
):
    toolkit = _with_analyst_estimates(
        monkeypatch,
        _point_in_time_toolkit(monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30"),
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert toolkit.get_analyst_estimates().empty
        assert toolkit.ratios.get_forward_price_earnings_ratio() is None
        assert toolkit.models.get_analyst_forecast_dispersion().empty

    reasons = [
        record
        for record in caplog.records
        if "only has today's estimates" in record.message
    ]
    assert len(reasons) == 1


def test_point_in_time_analyst_estimates_only_count_for_the_latest_period(
    monkeypatch, known_fmp_plan
):
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    toolkit = _with_analyst_estimates(
        monkeypatch,
        _point_in_time_toolkit(monkeypatch, POINT_IN_TIME_STATISTICS, today),
    )

    # AAPL's last filed year is 2022, so its estimates for 2022 (made today) are left out,
    # and MSFT has no filing dates at all.
    estimates = toolkit.get_analyst_estimates()
    assert estimates.index.get_level_values(0).unique().tolist() == ["AAPL"]
    assert [str(period) for period in estimates.columns] == [
        "2023",
        "2024",
        "2025",
        "2026",
    ]

    forward = toolkit.ratios.get_forward_price_earnings_ratio()
    assert [str(period) for period in forward.columns] == [
        "2023",
        "2024",
        "2025",
        "2026",
    ]

    dispersion = toolkit.models.get_analyst_forecast_dispersion()
    assert [str(period) for period in dispersion.columns] == [
        "2023",
        "2024",
        "2025",
        "2026",
    ]
    assert dispersion.loc["AAPL"].notna().all()

    # The implied cost of capital of a period takes the estimates of the year after it, so
    # only the last statement period has one; without point_in_time the earlier periods use
    # today's estimates as well.
    implied = toolkit.models.get_implied_cost_of_capital(method="gordon")
    assert implied.loc["AAPL", ["2020", "2021"]].isna().all()
    assert implied.loc["AAPL", "2022"] > 0

    regular = _with_analyst_estimates(
        monkeypatch,
        _point_in_time_toolkit(
            monkeypatch, POINT_IN_TIME_STATISTICS, today, point_in_time=False
        ),
    )
    assert (
        regular.models.get_implied_cost_of_capital(method="gordon").loc["AAPL", "2021"]
        > 0
    )


def test_statistics_come_from_the_balance_sheet_getter(monkeypatch, known_fmp_plan):
    toolkit = Toolkit(
        tickers=["AAPL"],
        api_key="KEY",
        start_date="2020-01-01",
        end_date="2022-06-30",
        sleep_timer=False,
        point_in_time=True,
    )
    calls = []
    monkeypatch.setattr(
        toolkit,
        "get_balance_sheet_statement",
        lambda **kwargs: calls.append(kwargs),
    )

    # Retrieving the statistics first goes through the getter that converts and filters the
    # balance sheet, so it cannot store an unfiltered balance sheet for later calls.
    toolkit.get_statistics_statement()

    assert calls == [{"enforce_source": None, "overwrite": False, "rounding": None}]


def test_quarterly_lookback_covers_a_trailing_year_and_its_growth():
    toolkit = Toolkit(
        tickers=["AAPL"],
        api_key="",
        start_date="2025-01-01",
        end_date="2026-01-01",
        quarterly=True,
        sleep_timer=False,
    )

    # A trailing twelve months for the first quarter needs the three quarters before it,
    # and its growth over a year the four before those, all ending before the start.
    lookback = pd.Timestamp(toolkit._lookback_start_date)
    assert lookback <= pd.Timestamp("2023-03-31")
    assert lookback > pd.Timestamp("2022-09-30")


def test_statistics_are_shown_from_the_start_date(monkeypatch, known_fmp_plan):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="KEY",
        start_date="2021-01-01",
        end_date="2022-12-31",
        sleep_timer=False,
    )
    periods = pd.period_range("2019", "2022", freq="Y")
    statistics = pd.DataFrame(
        "2020-12-31",
        index=pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Period End Date"]]),
        columns=periods,
    )

    def get_balance_sheet_statement(**kwargs):  # noqa: ARG001
        toolkit._statistics_statement = statistics
        toolkit._balance_sheet_statement = pd.DataFrame({"x": [1.0]})

    monkeypatch.setattr(
        toolkit, "get_balance_sheet_statement", get_balance_sheet_statement
    )

    # Retrieved from the lookback start, shown from the start date like the statements.
    result = toolkit.get_statistics_statement()

    assert [str(period) for period in result.columns] == ["2021", "2022"]


def test_compound_growth_of_a_statement_is_the_cagr_of_its_values(test_toolkit):
    statement = test_toolkit.get_income_statement(rounding=None)
    cagr = test_toolkit.get_income_statement(
        growth=True, lag=2, compound=True, rounding=None
    )

    revenue = statement.xs("Revenue", level=1)
    periods = revenue.columns
    expected = (revenue[periods[-1]] / revenue[periods[-3]]) ** (1 / 2) - 1

    pd.testing.assert_series_equal(
        cagr.xs("Revenue", level=1)[periods[-1]], expected, check_names=False, atol=1e-4
    )


def _lookback_toolkit(monkeypatch, start_date, requests=None):
    """
    A Toolkit whose price retrieval returns the test prices of the requested range, so a
    test can see which range the Technicals and daily ratios ask for.
    """
    from financetoolkit import toolkit_controller

    def fake_historical_data(**kwargs):
        if requests is not None:
            requests.append(kwargs["start"])
        tickers = kwargs["tickers"]
        frame = historical_dataset.loc[kwargs["start"] : kwargs["end"]].copy()
        frame = frame.rename(columns={"Benchmark": tickers[-1]}, level=1)
        return frame, []

    monkeypatch.setattr(
        toolkit_controller, "_get_historical_data", fake_historical_data
    )

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="",
        benchmark_ticker="SPY",
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date=start_date,
        end_date="2022-12-30",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    return toolkit


def test_technicals_use_prices_from_before_the_start_date(monkeypatch):
    requests = []
    # Both share the last fake retrieval, which records every requested start.
    late = _lookback_toolkit(monkeypatch, "2021-06-01")
    early = _lookback_toolkit(monkeypatch, "2021-01-04", requests)

    late_rsi = late.technicals.get_relative_strength_index()
    early_rsi = early.technicals.get_relative_strength_index()

    # The indicators are calculated from a year before the start date onwards.
    assert "2020-05-31" in requests
    assert str(late_rsi.index[0]) == "2021-06-01"
    assert late_rsi.iloc[0].notna().all()
    # So the RSI of a day no longer depends on the start date: without the earlier prices
    # the late start's RSI differs by several points two weeks in.
    pd.testing.assert_series_equal(
        late_rsi.loc["2021-06-15"], early_rsi.loc["2021-06-15"], atol=0.01
    )
    pd.testing.assert_series_equal(
        late.technicals.get_moving_average(window=200).loc["2021-06-15"],
        early.technicals.get_moving_average(window=200).loc["2021-06-15"],
    )

    # Running totals and the other modules still start at the start date.
    assert (late.technicals.get_on_balance_volume().iloc[0] == 0).all()
    assert str(late.get_historical_data().index[0]) == "2021-06-01"


def test_daily_ratios_use_periods_that_ended_before_the_start_date(monkeypatch):
    toolkit = _lookback_toolkit(monkeypatch, "2022-06-01")
    # Downloaded statements reach back before the start date (supplied ones are cut to it).
    toolkit._balance_sheet_statement = balance_dataset
    toolkit._income_statement = income_dataset
    toolkit._cash_flow_statement = cash_dataset

    price_to_earnings = toolkit.ratios.get_price_to_earnings_ratio(show_daily=True)

    # The days before the first period end in the window use the latest earlier period,
    # which ends on 31 December 2021 without fiscal period end dates.
    previous = pd.Period("2021", "Y")
    period_end = toolkit._get_period_end_dates(toolkit._income_statement)
    day = pd.Period("2022-06-01", "D")
    assert str(price_to_earnings.index[0]) == "2022-06-01"
    for ticker in ["AAPL", "MSFT"]:
        assert period_end.loc[ticker, previous] < pd.Timestamp("2022-06-01")
        eps = (
            income_dataset.loc[(ticker, "Net Income"), previous]
            / income_dataset.loc[(ticker, "Weighted Average Shares Diluted"), previous]
        )
        close = historical_dataset.loc[day, ("Close", ticker)]
        assert price_to_earnings.loc[day, ticker] == pytest.approx(
            close / eps, abs=1e-4
        )

    # The daily dividend yield has its full year of dividends on the start date.
    dividend_yield = toolkit.ratios.get_dividend_yield(show_daily=True)
    assert dividend_yield.loc["2022-06-01", ["AAPL", "MSFT"]].notna().all()


def test_supplied_historical_data_is_sorted_and_indexed_by_dates():
    reference = _custom_toolkit().performance.get_sharpe_ratio()

    shuffled = historical_dataset.sample(frac=1, random_state=0)
    timestamps = historical_dataset.copy()
    timestamps.index = timestamps.index.to_timestamp()
    strings = historical_dataset.copy()
    strings.index = strings.index.astype(str)

    for historical in (shuffled, timestamps, strings):
        toolkit = _custom_toolkit(historical=historical)
        assert isinstance(toolkit._daily_historical_data.index, pd.PeriodIndex)
        assert toolkit._daily_historical_data.index.is_monotonic_increasing
        pd.testing.assert_frame_equal(toolkit.performance.get_sharpe_ratio(), reference)

    # The caller's frame is left as it was.
    assert not shuffled.index.is_monotonic_increasing


def test_supplied_historical_data_counts_a_repeated_date_once(caplog):
    repeated = pd.concat([historical_dataset, historical_dataset.iloc[100:110]])

    toolkit = _custom_toolkit(historical=repeated)

    assert not toolkit._daily_historical_data.index.has_duplicates
    assert "more than once" in caplog.text
    pd.testing.assert_frame_equal(
        toolkit.performance.get_sharpe_ratio(),
        _custom_toolkit().performance.get_sharpe_ratio(),
    )


def test_supplied_historical_data_without_returns_gets_them_per_ticker():
    prices = historical_dataset.drop(columns=["Return", "Cumulative Return"], level=0)
    # MSFT starts later, so its returns start from its own first price.
    prices.loc[:"2020-06-30", (slice(None), "MSFT")] = float("nan")

    historical = _custom_toolkit(historical=prices)._daily_historical_data

    assert {"Return", "Cumulative Return"} <= set(historical.columns.unique(level=0))
    assert historical.columns.unique(level=1).tolist() == ["AAPL", "MSFT", "Benchmark"]
    expected = historical_dataset["Adj Close"]["AAPL"].pct_change()
    pd.testing.assert_series_equal(
        historical["Return"]["AAPL"].iloc[1:],
        expected.iloc[1:],
        check_names=False,
        check_index_type=False,
    )
    assert historical.loc[:"2020-06-30", ("Return", "MSFT")].isna().all()
    assert historical[("Return", "MSFT")].notna().sum() > 0


@pytest.mark.parametrize(
    "historical, message",
    [
        (historical_dataset.xs("AAPL", level=1, axis=1), "two column levels"),
        (historical_dataset.reset_index(drop=True), "needs dates as its index"),
        (
            historical_dataset.set_axis(
                ["not a date"] * len(historical_dataset), axis=0
            ),
            "could not be read as dates",
        ),
        (
            historical_dataset.drop(
                columns=["Adj Close", "Return", "Cumulative Return"], level=0
            ),
            "needs an Adj Close column",
        ),
    ],
)
def test_unusable_historical_data_is_refused(historical, message):
    with pytest.raises(ValueError, match=message):
        _custom_toolkit(historical=historical)


@pytest.mark.parametrize(
    "balance, message",
    [
        (balance_dataset.loc["AAPL"], "two index levels"),
        (
            pd.concat([balance_dataset, balance_dataset.iloc[:2]]),
            "line items more than once",
        ),
        (
            pd.concat([balance_dataset, balance_dataset.iloc[:, :1]], axis=1),
            "periods more than once",
        ),
        (balance_dataset.set_axis(["a", "b", "c", "d"], axis=1), "could not be read"),
    ],
)
def test_unusable_statements_are_refused(balance, message):
    with pytest.raises(ValueError, match=message):
        _custom_toolkit(balance=balance)


def test_rounding_applies_to_the_results_not_to_the_data():
    # The Toolkit's rounding used to be applied to the prices, returns and Treasury yields it
    # kept, so every calculation ran on rounded data: a downside beta, which selects the
    # periods the benchmark fell, changed with the rounding. Only the results are rounded.
    toolkits = {}
    for rounding in (1, None):
        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            historical=historical_dataset,
            start_date="2019-12-31",
            end_date="2023-01-01",
            sleep_timer=False,
            rounding=rounding,
        )
        toolkit._daily_risk_free_rate = risk_free_rate
        toolkit._daily_treasury_data = treasury_data
        toolkits[rounding] = toolkit

    pd.testing.assert_frame_equal(
        toolkits[1]._get_module_historical_data("weekly"),
        toolkits[None]._get_module_historical_data("weekly"),
    )
    pd.testing.assert_frame_equal(
        toolkits[1]._get_module_risk_free_rate("weekly"),
        toolkits[None]._get_module_risk_free_rate("weekly"),
    )

    weekly = toolkits[1].get_historical_data(period="weekly")["Return"]
    pd.testing.assert_frame_equal(weekly, weekly.round(1))

    pd.testing.assert_frame_equal(
        toolkits[1].performance.get_beta(method="downside", period="weekly"),
        toolkits[None]
        .performance.get_beta(method="downside", period="weekly")
        .round(1),
    )


def test_basket_adds_no_total_for_tickers_in_different_currencies(
    basket_toolkit, caplog
):
    statement = basket_toolkit._cash_flow_statement.drop(index="Total", level=0)
    statistics = pd.DataFrame(
        {"2022": ["USD", "EUR"]},
        index=pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Reported Currency"]]),
    )
    original = basket_toolkit._statistics_statement
    basket_toolkit._statistics_statement = statistics
    try:
        result = basket_toolkit._add_basket_total(statement)
    finally:
        basket_toolkit._statistics_statement = original

    # Figures in different currencies cannot be summed.
    assert "Total" not in result.index.get_level_values(0)
    assert "different currencies: AAPL (USD), MSFT (EUR)" in caplog.text


def test_basket_statements_hold_the_sum_of_the_tickers(test_toolkit, basket_toolkit):
    statement = test_toolkit.get_income_statement(rounding=None)
    basket = basket_toolkit.get_income_statement(rounding=None)

    pd.testing.assert_frame_equal(basket.drop(index="Total", level=0), statement)
    pd.testing.assert_series_equal(
        basket.loc[("Total", "Revenue")],
        statement.loc[("AAPL", "Revenue")] + statement.loc[("MSFT", "Revenue")],
        check_names=False,
    )
    # Per-share figures and share counts do not add up across companies.
    assert basket.loc[("Total", "EPS")].isna().all()
    assert basket.loc[("Total", "Weighted Average Shares Diluted")].isna().all()


def test_yahoo_share_counts_are_neither_translated_nor_summed(
    monkeypatch, known_fmp_plan, caplog
):
    from financetoolkit import toolkit_controller

    periods = pd.PeriodIndex(["2021", "2022"], freq="Y")
    items = [
        "Total Assets",
        "Share Issued",
        "Ordinary Shares Number",
        "Treasury Shares Number",
    ]
    balance = pd.DataFrame(
        [[1000.0, 1100.0], [55.0, 55.0], [50.0, 50.0], [5.0, 5.0]] * 2,
        index=pd.MultiIndex.from_product([["A", "B"], items]),
        columns=periods,
    )
    statistics = pd.DataFrame(
        [["EUR", "EUR"], ["2021-12-31", "2022-12-31"]] * 2,
        index=pd.MultiIndex.from_product(
            [["A", "B"], ["Reported Currency", "Period End Date"]]
        ),
        columns=periods,
    )
    monkeypatch.setattr(
        toolkit_controller,
        "collect_financial_statements",
        lambda *args, **kwargs: (balance.copy(), statistics, [], {}),
    )

    toolkit = Toolkit(
        tickers=["A", "B"],
        api_key="KEY",
        start_date="2021-01-01",
        end_date="2022-12-31",
        convert_currency=True,
        sleep_timer=False,
        basket=True,
    )
    days = pd.period_range("2020-01-01", "2022-12-31", freq="D")

    def exchange_rates(*args, **kwargs):
        toolkit._statement_currencies = pd.Series({"A": "EURUSD=X", "B": "EURUSD=X"})
        toolkit._daily_exchange_rate_data = pd.DataFrame(
            {("Adj Close", "EURUSD=X"): pd.Series(1.1, index=days)}
        )

    monkeypatch.setattr(toolkit, "get_exchange_rates", exchange_rates)
    monkeypatch.setattr(
        toolkit,
        "_get_listing_currencies",
        lambda: pd.Series({"A": "USD", "B": "USD"}),
    )

    statement = toolkit.get_balance_sheet_statement(rounding=None)

    # The amounts are translated at the closing rate, the numbers of shares are not.
    assert statement.loc[("A", "Total Assets")].tolist() == pytest.approx(
        [1100.0, 1210.0]
    )
    assert statement.loc[("A", "Share Issued")].tolist() == [55.0, 55.0]
    assert statement.loc[("Total", "Total Assets")].tolist() == pytest.approx(
        [2200.0, 2420.0]
    )
    # Share counts of different companies do not add up to a share count of the basket.
    for item in items[1:]:
        assert statement.loc[("Total", item)].isna().all()

    # Without an exchange rate B stays in EUR, so it cannot be added to the USD of A.
    def missing_rate(*args, **kwargs):
        toolkit._statement_currencies = pd.Series({"A": "USDUSD=X", "B": "EURUSD=X"})
        toolkit._daily_exchange_rate_data = pd.DataFrame(
            {("Adj Close", "EURUSD=X"): pd.Series(float("nan"), index=days)}
        )

    monkeypatch.setattr(toolkit, "get_exchange_rates", missing_rate)
    statement = toolkit.get_balance_sheet_statement(overwrite=True, rounding=None)
    assert statement.loc[("B", "Total Assets")].tolist() == [1000.0, 1100.0]
    assert "Total" not in statement.index.get_level_values(0)
    assert "financial statements of B (EUR to USD), so they stay" in caplog.text
    assert "A (USD), B (EUR). No Total is added" in caplog.text

    monkeypatch.setattr(toolkit, "get_exchange_rates", exchange_rates)
    statement = toolkit.get_balance_sheet_statement(overwrite=True, rounding=None)
    assert "Total" in statement.index.get_level_values(0)


def test_supplied_historical_data_is_cut_to_the_dates_for_the_modules():
    # Supplied data over 2020-2022 with a Toolkit on the second half of 2020: the whole-sample
    # measures equal those of the same data supplied for that half year only.
    def toolkit_on(historical):
        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            historical=historical,
            start_date="2020-07-01",
            end_date="2020-12-31",
            sleep_timer=False,
        )
        toolkit._daily_risk_free_rate = risk_free_rate
        toolkit._daily_treasury_data = treasury_data
        return toolkit

    full = toolkit_on(historical_dataset)
    half_year = toolkit_on(historical_dataset.loc["2020-07-01":"2020-12-31"])

    daily = full._get_module_historical_data("daily")
    assert str(daily.index[0]) == "2020-07-01"
    assert str(daily.index[-1]) == "2020-12-31"

    for method in ("get_maximum_drawdown", "get_value_at_risk"):
        pd.testing.assert_series_equal(
            getattr(full.risk, method)(period="daily", within_period=False),
            getattr(half_year.risk, method)(period="daily", within_period=False),
        )

    # The technical indicators and daily ratios keep the supplied rows before the start date
    # as their warm-up, but no rows after the end date.
    lookback = full._get_lookback_historical_data("daily")
    assert lookback.index[0] == historical_dataset.index[0]
    assert str(lookback.index[-1]) == "2020-12-31"


def test_data_within_the_dates_is_handed_to_the_modules_as_it_is():
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data

    assert (
        toolkit._get_module_historical_data("daily") is toolkit._daily_historical_data
    )


def test_toolkit_trailing_statements_count_calendar_periods():
    """A year that is not reported leaves the windows that hold it empty."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        cash=cash_dataset.drop(columns=pd.Period("2021", freq="Y")),
        convert_currency=False,
        start_date="2017-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    statement = toolkit.get_cash_flow_statement(rounding=None).loc["AAPL"]
    trailing = toolkit.get_cash_flow_statement(trailing=2, rounding=None).loc["AAPL"]

    assert pd.Period("2021", freq="Y") not in statement.columns

    # 2022 would otherwise be summed with 2020, two years earlier.
    for item in ("Net Change in Cash", "Cash Beginning of Period"):
        assert pd.isna(trailing.loc[item, pd.Period("2022", freq="Y")])

    assert trailing.loc["Net Change in Cash", pd.Period("2023", freq="Y")] == (
        statement.loc[
            "Net Change in Cash", pd.period_range("2022", "2023", freq="Y")
        ].sum()
    )
    assert (
        trailing.loc["Cash Beginning of Period", pd.Period("2023", freq="Y")]
        == statement.loc["Cash Beginning of Period", pd.Period("2022", freq="Y")]
    )


class PeerToolkitBuilt(Exception):
    """Stops the peer comparison once its Toolkit of peers is built."""


@pytest.mark.parametrize("quarterly", [False, True])
def test_peer_comparison_uses_the_settings_of_the_toolkit(
    monkeypatch, known_fmp_plan, quarterly
):
    from financetoolkit import toolkit_controller

    # Point in time takes the filing dates of FinancialModelingPrep.
    monkeypatch.setattr(
        toolkit_controller,
        "collect_financial_statements",
        lambda tickers, statement, **kwargs: (  # noqa: ARG005
            POINT_IN_TIME_STATEMENTS[statement].loc[tickers],
            pd.concat(
                {
                    ticker: POINT_IN_TIME_STATISTICS.loc[["AAPL"]].droplevel(0)
                    for ticker in tickers
                }
            ),
            [],
            {},
        ),
    )
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="KEY",
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2021-12-31",
        quarterly=quarterly,
        point_in_time=True,
        sleep_timer=False,
    )
    settings = {}

    def peer_toolkit(**kwargs):
        settings.update(kwargs)
        raise PeerToolkitBuilt

    monkeypatch.setattr(toolkit_controller, "Toolkit", peer_toolkit)

    with pytest.raises(PeerToolkitBuilt):
        toolkit.models.get_peer_comparison(
            peers={"AAPL": ["MSFT", "GOOGL"], "MSFT": ["AAPL"]}
        )

    # The peers are compared on the latest period up to the Toolkit's end date, not today,
    # with the settings that change the figures, so the Company column equals the Toolkit's own ratios.
    assert settings["tickers"] == ["AAPL", "GOOGL", "MSFT"]
    assert settings["start_date"] == "2018-12-31"
    assert settings["end_date"] == "2021-12-31"
    assert settings["quarterly"] is quarterly
    assert settings["point_in_time"] is True
    assert settings["convert_currency"] is False


def test_intraday_data_follows_the_return_column_and_rounding(monkeypatch):
    from financetoolkit import toolkit_controller

    toolkit = Toolkit(
        tickers=["AAPL"],
        start_date="2026-11-16",
        end_date="2026-11-20",
        benchmark_ticker=None,
        sleep_timer=False,
    )
    toolkit._api_key = "K"
    requested = []

    def fake_historical_data(tickers, interval, return_column, **kwargs):
        requested.append((interval, return_column))
        index = pd.period_range("2026-11-16 09:00", periods=4, freq="h")
        prices = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 103.0, 102.0],
                "Close": [101.0, 102.123456, 101.0, 104.0],
            },
            index=index,
        )
        prices["Return"] = prices[return_column].pct_change()
        return pd.concat({"AAPL": prices}, axis=1).swaplevel(axis=1), []

    monkeypatch.setattr(
        toolkit_controller, "_get_historical_data", fake_historical_data
    )

    on_close = toolkit.get_intraday_data(period="1hour", return_column="Close")
    on_open = toolkit.get_intraday_data(period="1hour", return_column="Open")
    on_open_again = toolkit.get_intraday_data(
        period="1hour", return_column="Open", rounding=1
    )

    # Another return column retrieves the data again; the same one with another rounding
    # rounds the data already retrieved.
    assert requested == [("1hour", "Close"), ("1hour", "Open")]
    assert on_close["Return"].iloc[1] == pytest.approx(0.0112, abs=1e-4)
    assert on_open["Return"].iloc[1] == pytest.approx(0.01)
    assert on_open["Close"].iloc[1] == pytest.approx(102.1235)
    assert on_open_again["Close"].iloc[1] == pytest.approx(102.1)
    # The data the modules calculate on is unrounded.
    assert toolkit._intraday_historical_data[("Close", "AAPL")].iloc[1] == 102.123456


def test_looking_at_the_intraday_data_keeps_the_interval_of_the_toolkit(monkeypatch):
    from financetoolkit import toolkit_controller

    def fake_historical_data(tickers, interval, **kwargs):
        minutes = {"5min": 5, "1hour": 60}[interval]
        index = pd.period_range("2026-11-16 14:30", periods=300 // minutes, freq="min")
        index = index[0] + minutes * np.arange(len(index))
        prices = pd.DataFrame(
            {"Close": 100 + np.sin(np.arange(len(index)))},
            index=pd.PeriodIndex(index, freq="min"),
        )
        prices["Return"] = prices["Close"].pct_change()
        return pd.concat({"AAPL": prices}, axis=1).swaplevel(axis=1), []

    monkeypatch.setattr(
        toolkit_controller, "_get_historical_data", fake_historical_data
    )
    toolkit = Toolkit(
        ["AAPL"],
        start_date="2026-11-16",
        end_date="2026-11-20",
        benchmark_ticker=None,
        intraday_period="5min",
    )

    # The realized variance and the other intraday measures are calculated on these bars.
    assert len(toolkit.get_intraday_data()) == 60
    assert len(toolkit._intraday_historical_data) == 60
    # An interval that is asked for is still used, and so is one hour without a setting.
    assert len(toolkit.get_intraday_data(period="1hour")) == 5
    # Only by that call: the next one has the interval of the Toolkit again.
    assert len(toolkit.get_intraday_data()) == 60

    toolkit = Toolkit(
        ["AAPL"],
        start_date="2026-11-16",
        end_date="2026-11-20",
        benchmark_ticker=None,
    )
    assert len(toolkit.get_intraday_data()) == 5
    assert len(toolkit.get_intraday_data(period="5min")) == 60
    assert len(toolkit.get_intraday_data()) == 5


def test_a_history_of_two_days_names_its_observations(caplog):
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    historical = historical.drop(columns=["Return", "Cumulative Return"], level=0)
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical.loc[historical.index >= pd.Period("2022-12-29", "D")],
        convert_currency=False,
        start_date="2022-12-28",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )

    for call in (
        toolkit.risk.get_value_at_risk,
        toolkit.risk.get_value_at_risk,
        lambda: toolkit.performance.get_sharpe_ratio(period="daily", rolling=2),
    ):
        caplog.clear()
        with caplog.at_level("WARNING", logger="financetoolkit"):
            call()

        # Every call reports it once, also a repeated one: the MCP server keeps a Toolkit
        # for many requests, each of which needs the reason for its NaN values.
        assert caplog.text.count("There are only 2 daily observations") == 1


@pytest.mark.parametrize(
    "statement", ["get_income_statement", "get_cash_flow_statement"]
)
@pytest.mark.parametrize("trailing", [0, -1, 2.5, True])
def test_a_statement_rejects_a_trailing_window_that_is_no_count(statement, trailing):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=pd.read_pickle("tests/datasets/income_dataset.pickle"),
        cash=pd.read_pickle("tests/datasets/cash_dataset.pickle"),
        convert_currency=False,
        sleep_timer=False,
    )

    with pytest.raises(InvalidArgumentError, match="trailing"):
        getattr(toolkit, statement)(trailing=trailing)


@pytest.mark.parametrize(
    "statement", ["get_income_statement", "get_cash_flow_statement"]
)
def test_a_trailing_window_longer_than_the_statements_is_reported(statement, caplog):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=pd.read_pickle("tests/datasets/income_dataset.pickle"),
        cash=pd.read_pickle("tests/datasets/cash_dataset.pickle"),
        convert_currency=False,
        sleep_timer=False,
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        getattr(toolkit, statement)(trailing=2)
    assert "trailing window" not in caplog.text

    with caplog.at_level("WARNING", logger="financetoolkit"):
        getattr(toolkit, statement)(trailing=100)
    assert caplog.text.count("The trailing window of 100 periods is longer than") == 1


CURRENCY_DAYS = pd.period_range("2022-01-03", "2022-01-07", freq="D")
# The dollar falls a fifth against the euro over the week; the pound stays at 0.8 euros.
CURRENCY_RATES = {
    "EURUSD=X": [1.0, 1.0625, 1.125, 1.1875, 1.25],
    "EURGBP=X": [1.25] * 5,
}


def _currency_frame(prices, days=CURRENCY_DAYS):
    """Daily historical data with a constant price per ticker (or a list per day)."""
    data = {
        (column, ticker): pd.Series(price, index=days, dtype=float)
        for column in ["Open", "High", "Low", "Close", "Adj Close"]
        for ticker, price in prices.items()
    }
    for ticker in prices:
        data[("Volume", ticker)] = pd.Series(10.0, index=days)
        data[("Dividends", ticker)] = pd.Series(0.0, index=days)
        data[("Return", ticker)] = data[("Adj Close", ticker)].pct_change()
        data[("Cumulative Return", ticker)] = (
            data[("Adj Close", ticker)] / data[("Adj Close", ticker)].iloc[0]
        )
    return pd.DataFrame(data)


class _Rates:
    """The Toolkit of the exchange rates (and of the Benchmark's listing currency)."""

    requested: list = []
    rates: dict = CURRENCY_RATES
    benchmark_currency = "USD"

    def __init__(self, tickers, start, end, currency=None):
        self.tickers = tickers
        _Rates.requested.append((tickers, start, end, currency))

    def _get_listing_currencies(self):
        return pd.Series(dict.fromkeys(self.tickers, _Rates.benchmark_currency))

    def get_historical_data(self, period):
        frame = _currency_frame(
            {ticker: _Rates.rates[ticker] for ticker in self.tickers}
        )
        # One ticker comes back without the ticker level.
        return (
            frame.xs(self.tickers[0], level=1, axis=1)
            if len(self.tickers) == 1
            else frame
        )


def _currency_toolkit(
    monkeypatch, currency, listed, prices=None, benchmark=None, edit=None
):
    """A Toolkit of a fund at 100 dollars and one at 50 euros while the dollar falls a fifth."""
    from financetoolkit import toolkit_controller

    data = _currency_frame(prices or {"US": 100.0, "EU": 50.0})
    if edit is not None:
        data = edit(data)
    monkeypatch.setattr(
        toolkit_controller, "_get_historical_data", lambda **kwargs: (data.copy(), [])
    )
    monkeypatch.setattr(_Rates, "requested", [])
    monkeypatch.setattr(_Rates, "rates", dict(CURRENCY_RATES))

    toolkit = Toolkit(
        tickers=[ticker for ticker in data["Close"].columns if ticker != benchmark],
        start_date="2022-01-03",
        end_date="2022-01-07",
        benchmark_ticker=benchmark,
        currency=currency,
        sleep_timer=False,
        rounding=None,
    )
    toolkit._daily_risk_free_rate = risk_free_rate
    toolkit._daily_treasury_data = treasury_data
    toolkit._historical_statistics = pd.DataFrame({"Currency": listed}).T

    monkeypatch.setattr(toolkit, "_other_toolkit", _Rates)

    return toolkit, _Rates


def test_toolkit_currency_converts_the_historical_data_where_it_is_retrieved(
    monkeypatch,
):
    weights = {"US": 0.5, "EU": 0.5}
    listed, _ = _currency_toolkit(monkeypatch, None, {"US": "USD", "EU": "EUR"})
    listed_allocation_error = pytest.raises(
        InvalidArgumentError, match="different currencies"
    )
    with listed_allocation_error:
        listed.portfolio.get_discrete_allocation(weights=weights, portfolio_value=1000)
    toolkit, rates = _currency_toolkit(monkeypatch, "eur", {"US": "USD", "EU": "EUR"})

    converted = toolkit.get_historical_data(rounding=None)

    # 100 dollars are 100 euros at a rate of 1 and 80 euros at 1.25; the euro fund stays.
    assert converted[("Close", "US")].tolist() == pytest.approx(
        [100.0, 100 / 1.0625, 100 / 1.125, 100 / 1.1875, 80.0]
    )
    assert converted[("Close", "EU")].eq(50.0).all()
    assert converted[("Return", "US")].iloc[-1] == pytest.approx(1.1875 / 1.25 - 1)
    assert converted[("Cumulative Return", "US")].iloc[-1] == pytest.approx(0.8)
    # The rates are retrieved once, from ten days before the prices the indicators look back on.
    toolkit.get_historical_data(period="weekly")
    toolkit._get_lookback_historical_data("daily")
    # Up to the end date, and the last month up to today apart, so a quote takes the latest
    # rate while a request from long ago stays within FinancialModelingPrep's row cap.
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    month_ago = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    assert rates.requested == [
        (["EURUSD=X"], "2020-12-23", "2022-01-07", None),
        (["EURUSD=X"], month_ago, today, None),
    ]

    # Every period, the modules and the prices the indicators look back on are in euros.
    weekly = toolkit.get_historical_data(period="weekly", rounding=None)
    assert weekly[("Open", "US")].iloc[0] == pytest.approx(100.0)
    assert weekly[("Low", "US")].iloc[0] == pytest.approx(80.0)
    for module in (toolkit.risk, toolkit.performance, toolkit.portfolio):
        pd.testing.assert_frame_equal(module._historical_data["daily"], converted)
    assert toolkit._get_lookback_historical_data("daily")[("Close", "US")].iloc[
        -1
    ] == pytest.approx(80.0)
    assert toolkit.risk.get_maximum_drawdown(period="daily", within_period=False)[
        "US"
    ] == pytest.approx(-0.2)
    assert listed.risk.get_maximum_drawdown(period="daily", within_period=False)[
        "US"
    ] == pytest.approx(0.0)

    # The prices are all in euros, so their amounts add up.
    assert toolkit._get_listing_currencies().to_dict() == {"US": "EUR", "EU": "EUR"}
    assert toolkit._get_listing_currencies(as_listed=True).to_dict() == {
        "US": "USD",
        "EU": "EUR",
    }
    allocation = toolkit.portfolio.get_discrete_allocation(
        weights=weights, portfolio_value=1000
    )
    assert allocation.loc[["US", "EU"], "Price"].tolist() == pytest.approx([80.0, 50.0])


def test_toolkit_currency_names_a_ticker_without_a_currency(monkeypatch, caplog):
    toolkit, rates = _currency_toolkit(monkeypatch, "EUR", {"US": "USD"})

    converted = toolkit.get_historical_data(rounding=None)

    assert converted[("Close", "US")].iloc[-1] == pytest.approx(80.0)
    assert converted[("Close", "EU")].eq(50.0).all()
    assert (
        "No currency found for EU: the currency of their prices is unknown, so they are "
        "not converted to EUR." in caplog.text
    )

    # Every request says so, as the MCP server keeps a Toolkit, without a new retrieval.
    caplog.clear()
    toolkit.get_historical_data()
    assert "No currency found for EU" in caplog.text
    assert len(rates.requested) == 2  # noqa: PLR2004


def test_statements_are_converted_unless_it_is_switched_off():
    # Without a key as well: a price in dollars over earnings in yen is no ratio.
    assert Toolkit("TM")._convert_currency is True
    assert Toolkit("TM", convert_currency=False)._convert_currency is False


def test_toolkit_currency_is_checked():
    assert Toolkit("AAPL", currency="GBp")._currency == "GBP"
    assert Toolkit("AAPL")._currency is None
    # A currency converts the financial statements, whatever convert_currency says.
    assert Toolkit("AAPL", currency="EUR", convert_currency=False)._convert_currency

    with pytest.raises(ValueError, match="valid currency code"):
        Toolkit("AAPL", currency="EURO")
    # Prices passed to the Toolkit come without the currency they are listed in.
    with pytest.raises(ValueError, match="no currency to convert from"):
        Toolkit(["AAPL", "MSFT"], historical=historical_dataset, currency="EUR")


def test_toolkit_currency_converts_the_benchmark_and_leaves_a_yield(monkeypatch):
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"EU": "EUR", "^IRX": "USD"},
        prices={"EU": 50.0, "^IRX": 4.0, "SPY": 400.0},
        benchmark="SPY",
    )
    monkeypatch.setitem(_Rates.rates, "EURUSD=X", [1.25] * 5)

    converted = toolkit.get_historical_data(rounding=None)

    # The benchmark is listed in dollars, although the Toolkit names it "Benchmark".
    assert converted[("Close", "Benchmark")].eq(320.0).all()
    # A Treasury yield is a rate in percent, not an amount of dollars.
    assert converted[("Close", "^IRX")].eq(4.0).all()
    assert toolkit._currency_warnings == []


def test_toolkit_currency_names_prices_from_before_the_exchange_rate(
    monkeypatch, caplog
):
    toolkit, rates = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    # The rate starts on the third day: the two days before it have no price in euros.
    monkeypatch.setitem(
        rates.rates, "EURUSD=X", [float("nan"), float("nan"), 1.125, 1.1875, 1.25]
    )

    converted = toolkit.get_historical_data(rounding=None)

    assert converted[("Close", "US")].isna().tolist() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert converted[("Return", "US")].notna().tolist() == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert (
        "No exchange rate to EUR is available up to 2022-01-04 for US, so their prices up to "
        "that date are left out" in caplog.text
    )


def test_the_currency_contribution_splits_a_return_in_the_currency(monkeypatch):
    listing = {"US": "USD", "EU": "EUR"}
    prices = {"US": [100.0, 102.0, 105.0, 107.0, 110.0], "EU": 50.0}
    listed, _ = _currency_toolkit(monkeypatch, None, listing, prices=prices)
    local_returns = listed.performance.get_returns(period="weekly", rounding=None)
    with pytest.raises(
        InvalidArgumentError, match="it needs a Toolkit with a currency"
    ):
        listed.performance.get_currency_contribution()

    # A fund gains 10% in dollars while the dollar loses 5% against the euro.
    toolkit, rates = _currency_toolkit(monkeypatch, "EUR", listing, prices=prices)
    monkeypatch.setitem(rates.rates, "EURUSD=X", [1.0, 1.01, 1.02, 1.04, 1 / 0.95])

    weekly = toolkit.performance.get_currency_contribution(
        period="weekly", rounding=None
    )
    yearly = toolkit.performance.get_currency_contribution(rounding=None)
    daily = toolkit.performance.get_currency_contribution(
        period="daily", rounding=None
    )["US"]

    assert weekly.columns.tolist() == [
        (ticker, measure)
        for ticker in ("US", "EU")
        for measure in (
            "Local Return",
            "Currency Return",
            "Return",
            "Currency Contribution",
        )
    ]
    # 110 dollars at 0.95 euros against 100 dollars at 1 euro: 4.5%, of which the dollar
    # took 5.5 percentage points.
    assert weekly["US"].iloc[0].to_dict() == pytest.approx(
        {
            "Local Return": 0.10,
            "Currency Return": -0.05,
            "Return": 0.045,
            "Currency Contribution": -0.055,
        }
    )
    assert yearly["US"].iloc[0].to_dict() == pytest.approx(
        weekly["US"].iloc[0].to_dict()
    )
    # The fund listed in euros has its local return and nothing from the currency.
    assert weekly["EU"].iloc[0].tolist() == pytest.approx([0, 0, 0, 0])
    # The returns are those of get_returns with and without the currency, and every day
    # reconciles.
    assert weekly[("US", "Local Return")].tolist() == pytest.approx(
        local_returns["US"].tolist()
    )
    assert weekly[("US", "Return")].tolist() == pytest.approx(
        toolkit.performance.get_returns(period="weekly", rounding=None)["US"].tolist()
    )
    assert (
        (1 + daily["Local Return"]) * (1 + daily["Currency Return"]) - 1
    ).tolist() == pytest.approx(daily["Return"].tolist())
    assert daily["Currency Return"].tolist() == pytest.approx(
        [1 / 1.01 - 1, 1.01 / 1.02 - 1, 1.02 / 1.04 - 1, 1.04 * 0.95 - 1]
    )


def test_the_currency_contribution_covers_the_same_dates_for_each_return(monkeypatch):
    toolkit, rates = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "EU": "EUR"},
        prices={"US": [80.0, 150.0, 100.0, 105.0, 110.0], "EU": 50.0},
    )
    # The rate starts on the third day, so the first return in euros is that of the fourth.
    monkeypatch.setitem(
        rates.rates, "EURUSD=X", [float("nan"), float("nan"), 1.0, 1.0, 1 / 0.95]
    )

    table = toolkit.performance.get_currency_contribution(
        period="weekly", rounding=None
    )["US"].iloc[0]

    # From the 100 dollars of the third day to 110, not the 37.5% from the first day.
    assert table.to_dict() == pytest.approx(
        {
            "Local Return": 0.10,
            "Currency Return": -0.05,
            "Return": 0.045,
            "Currency Contribution": -0.055,
        }
    )


def test_the_currency_contribution_reads_both_returns_from_the_same_prices(
    monkeypatch,
):
    from financetoolkit import toolkit_controller

    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "EU": "EUR"},
        prices={"US": 100.0, "EU": [50.0, 51.0, 52.0, 54.0, 55.0]},
    )
    performance = toolkit.performance
    assert performance.get_returns(period="weekly", rounding=None)["EU"].iloc[
        0
    ] == pytest.approx(0.10)

    # The provider corrects the last price, and a module that was kept from before the
    # prices were retrieved again splits the corrected return: 20% in euros, all local.
    corrected = _currency_frame({"US": 100.0, "EU": [50.0, 51.0, 52.0, 54.0, 60.0]})
    monkeypatch.setattr(
        toolkit_controller,
        "_get_historical_data",
        lambda **kwargs: (corrected.copy(), []),
    )
    toolkit.get_historical_data(overwrite=True)

    for module in (performance, toolkit.performance):
        table = module.get_currency_contribution(period="weekly", rounding=None)
        assert table["EU"].iloc[0].to_dict() == pytest.approx(
            {
                "Local Return": 0.20,
                "Currency Return": 0.0,
                "Return": 0.20,
                "Currency Contribution": 0.0,
            }
        )


def test_the_currency_contribution_has_the_tickers_and_periods_of_the_returns(
    monkeypatch,
):
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "EU": "EUR"},
        prices={"US": [100.0, 102.0, 105.0, 107.0, 110.0], "EU": 50.0, "SPY": 400.0},
        benchmark="SPY",
    )
    monkeypatch.setitem(_Rates.rates, "EURUSD=X", [1.0, 1.01, 1.02, 1.04, 1 / 0.95])

    weekly = toolkit.performance.get_currency_contribution(
        period="weekly", rounding=None
    )
    whole = toolkit.performance.get_currency_contribution(period="all", rounding=None)
    returns = toolkit.performance.get_returns(period="weekly", rounding=None)

    # The Benchmark is a column of the returns, so it is split as well: flat in dollars,
    # it lost the 5% the dollar lost.
    assert weekly.columns.get_level_values(0).unique().tolist() == list(returns.columns)
    assert weekly["Benchmark"].iloc[0].to_dict() == pytest.approx(
        {
            "Local Return": 0.0,
            "Currency Return": -0.05,
            "Return": -0.05,
            "Currency Contribution": -0.05,
        }
    )
    # The whole date range as one period, as get_returns has it.
    assert len(whole) == 1
    assert whole["US"].iloc[0].to_dict() == pytest.approx(
        weekly["US"].iloc[0].to_dict()
    )


def test_the_currency_contribution_says_what_it_cannot_split(monkeypatch, caplog):
    from financetoolkit.mcp_server.registry import diagnostics_model

    # A ticker without a known currency is not converted, so its return is not one in
    # euros: it is left out and named, where a 5% gain would read as one without currency.
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "EU": "EUR"},
        prices={
            "US": 100.0,
            "EU": [11.0, 11.0, 11.0, 11.0, 0.0],
            "INDEX.L": [100.0, 101.0, 102.0, 104.0, 105.0],
            "EURUSD=X": [1.0, 1.0625, 1.125, 1.1875, 1.25],
        },
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        table = toolkit.performance.get_currency_contribution(
            period="weekly", rounding=None
        )

    assert table.columns.get_level_values(0).unique().tolist() == ["US", "EU"]
    messages = [
        record.getMessage()
        for record in caplog.records
        if "currency contribution" in record.getMessage()
    ]
    # A currency pair is left as it is quoted on purpose, which is no missing currency.
    assert messages == [
        "EURUSD=X is a rate rather than a price in a currency, so its returns are not "
        "converted to EUR and it has no currency contribution.",
        "INDEX.L has no known currency, so its returns are not converted to EUR and it "
        "has no currency contribution.",
    ]
    assert diagnostics_model.missing_data_notes(messages) == messages
    # A ticker listed in euros has no currency return, also when it loses everything, where
    # the two returns alone do not show one.
    assert table["EU"].iloc[0].to_dict() == pytest.approx(
        {
            "Local Return": -1.0,
            "Currency Return": 0.0,
            "Return": -1.0,
            "Currency Contribution": 0.0,
        }
    )


@pytest.mark.parametrize(
    "currency, unit", [("GBP", "GBp"), ("ZAR", "ZAc"), ("ILS", "ILA")]
)
def test_a_unit_of_the_currency_has_no_currency_return(monkeypatch, currency, unit):
    # Pence in pounds, cents in rand and agorot in shekels are a fixed number to one, so
    # the currency return is zero, also after a total loss, where the returns do not show it.
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        currency,
        {"UNIT": unit, "WHOLE": currency},
        prices={"UNIT": [1100.0, 1100.0, 1100.0, 1100.0, 0.0], "WHOLE": 11.0},
    )

    table = toolkit.performance.get_currency_contribution(
        period="weekly", rounding=None
    )

    assert table["UNIT"].iloc[0].to_dict() == pytest.approx(
        {
            "Local Return": -1.0,
            "Currency Return": 0.0,
            "Return": -1.0,
            "Currency Contribution": 0.0,
        }
    )


def test_toolkit_currency_names_the_date_of_each_ticker_without_an_exchange_rate(
    monkeypatch, caplog
):
    def did_not_trade(data):
        # EU did not trade on the day the rate starts, so its first price in euros is a day later.
        data.loc["2022-01-05", ("Return", "EU")] = float("nan")
        return data

    toolkit, rates = _currency_toolkit(
        monkeypatch, "EUR", {"US": "USD", "EU": "USD"}, edit=did_not_trade
    )
    monkeypatch.setitem(
        rates.rates, "EURUSD=X", [float("nan"), float("nan"), 1.125, 1.1875, 1.25]
    )

    converted = toolkit.get_historical_data(rounding=None)

    assert converted["Close"].notna().idxmax().astype(str).to_dict() == {
        "US": "2022-01-05",
        "EU": "2022-01-06",
    }
    assert "up to 2022-01-04 for US, so" in caplog.text
    assert "up to 2022-01-05 for EU, so" in caplog.text


def test_toolkit_currency_names_a_ticker_without_any_exchange_rate(monkeypatch, caplog):
    toolkit, rates = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    monkeypatch.setitem(rates.rates, "EURUSD=X", [float("nan")] * 5)

    converted = toolkit.get_historical_data(rounding=None)

    # The fund in euros keeps its prices, so a stress test still covers that part.
    assert converted[("Close", "US")].isna().all()
    assert converted[("Close", "EU")].eq(50.0).all()
    assert toolkit._get_currency_prices()["US"].isna().all()
    assert (
        "No exchange rate to EUR is available for US (USD), so they have no prices in EUR."
        in caplog.text
    )


def test_toolkit_currency_without_any_exchange_rate_names_it(monkeypatch):
    toolkit, rates = _currency_toolkit(
        monkeypatch, "EUR", {"US": "USD"}, prices={"US": 100.0}
    )
    monkeypatch.setitem(rates.rates, "EURUSD=X", [float("nan")] * 5)

    # A valuation without a price in euros for any ticker says which rate is missing.
    with pytest.raises(
        ValueError,
        match=r"No exchange rate to EUR is available between 2022-01-03 and 2022-01-07 "
        r"for US \(EURUSD=X\)",
    ):
        toolkit._get_currency_prices()

    # A rate that was not found is retrieved again when it is needed again.
    monkeypatch.setitem(rates.rates, "EURUSD=X", CURRENCY_RATES["EURUSD=X"])
    assert toolkit._get_exchange_rates({"US": "USD"})["EURUSD=X"].iloc[
        -1
    ] == pytest.approx(1.25)


@pytest.mark.parametrize(
    "rate",
    [
        [1.0, 1.0625, 1.125, 1.1875, 1.25],
        # At one on every trading day the daily data needs no converting.
        [1.0, 1.0, 1.25, 1.0, 1.0],
    ],
)
def test_toolkit_currency_values_a_date_at_the_exchange_rate_of_that_date(
    monkeypatch, rate
):
    # Neither fund traded on the third day, while the rate went on.
    toolkit, rates = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "EU": "EUR"},
        edit=lambda data: data.drop(index=pd.Period("2022-01-05", freq="D")),
    )
    monkeypatch.setitem(rates.rates, "EURUSD=X", rate)

    traded = toolkit.get_historical_data(rounding=None)
    valued = toolkit._get_currency_prices()

    # The daily data has the trading days, the valuation also the day between them: 100
    # dollars at the rate of each date.
    assert len(traded) == len(valued) - 1
    assert valued["US"].tolist() == pytest.approx([100 / value for value in rate])
    # A fund in euros (or a yield, which is averaged) is not carried to a date it has none.
    assert valued["EU"].isna().tolist() == [False, False, True, False, False]
    assert valued["EU"].dropna().eq(50.0).all()


def test_toolkit_currency_values_the_assets_of_an_attribution_as_their_sector_funds(
    monkeypatch,
):
    rate = pd.Series(CURRENCY_RATES["EURUSD=X"])

    def follow_the_dollar(data):
        # The fund in euros follows the one in dollars, whose exchange is closed on Thursday
        # while the range goes on: a flat bar without a return.
        for column in ["Open", "High", "Low", "Close", "Adj Close"]:
            data[(column, "EU")] = (100 / rate).to_numpy()
        data[("Return", "EU")] = data[("Adj Close", "EU")].pct_change()
        data.loc["2022-01-06", ("Return", "US")] = float("nan")
        return data

    toolkit, _ = _currency_toolkit(
        monkeypatch, "EUR", {"US": "USD", "EU": "EUR"}, edit=follow_the_dollar
    )

    portfolio = toolkit.portfolio
    portfolio._benchmark_name = "SPY"
    portfolio._profile_function = lambda: pd.DataFrame(
        {"US": {"Sector": "Technology"}, "EU": {"Sector": "Technology"}}
    )
    portfolio._fund_function = lambda kind, tickers: pd.DataFrame(
        {ticker: {"Technology": 1.0} for ticker in tickers if ticker == "SPY"}
    )
    # The sector fund is the fund in dollars, valued at the exchange rate of each date.
    portfolio._price_function = lambda tickers, start, end: (
        toolkit._get_currency_prices()[["US"]].set_axis(tickers, axis=1)
    )
    toolkit._end_date = portfolio._end_date = "2022-01-06"

    attribution = portfolio.get_brinson_attribution(rounding=10)

    # Both went from 100 to 100 / 1.1875 euros, so nothing is left for the selection.
    technology = attribution.loc["Technology"]
    assert technology["Portfolio Return"] == pytest.approx(1 / 1.1875 - 1)
    assert technology["Benchmark Return"] == pytest.approx(1 / 1.1875 - 1)
    assert technology["Selection Effect"] == pytest.approx(0.0)


def test_other_prices_and_returns_are_in_the_currency_of_the_toolkit(
    monkeypatch, caplog
):
    from financetoolkit.portfolio.sources import funds_model

    toolkit, _ = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    asked = []

    converted = toolkit.get_historical_data(rounding=None)
    valued = toolkit._get_currency_prices()

    class Other:
        def __init__(self, tickers, start, end, currency=None):
            self.tickers = tickers
            asked.append((tickers, start, end, currency))

        def get_historical_data(self, period):
            return converted

        def _get_currency_prices(self):
            if self.tickers == ["OLD"]:
                raise ValueError("No exchange rate to EUR is available for OLD.")
            return valued

    monkeypatch.setattr(toolkit, "_other_toolkit", Other)

    prices = funds_model.get_prices(
        ["US"], "2021-01-01", "2021-06-30", toolkit._other_toolkit, toolkit._currency
    )
    returns = toolkit._other_returns(["US"], "daily")

    assert asked[0] == (["US"], "2021-01-01", "2021-06-30", "EUR")
    assert asked[1] == (["US"], "2022-01-03", "2022-01-07", "EUR")
    # The prices of a stress scenario are valued at each date, the returns are between
    # trading days.
    pd.testing.assert_frame_equal(prices, valued)
    pd.testing.assert_frame_equal(returns, converted["Return"])

    # A crisis from before the exchange rate starts is left out, with the reason.
    empty = funds_model.get_prices(
        ["OLD"], "2000-03-24", "2002-10-09", toolkit._other_toolkit, toolkit._currency
    )
    assert empty.empty and list(empty.columns) == ["OLD"]
    assert "The prices between 2000-03-24 and 2002-10-09 are left out." in caplog.text


def test_toolkit_currency_converts_the_statements_to_it(monkeypatch):
    from financetoolkit import toolkit_controller

    toolkit, _ = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    toolkit._statistics_statement = pd.DataFrame(
        {"2021": ["USD", "GBP"]},
        index=pd.MultiIndex.from_tuples(
            [("US", "Reported Currency"), ("EU", "Reported Currency")]
        ),
    )
    monkeypatch.setattr(
        toolkit_controller,
        "_get_historical_data",
        lambda **kwargs: (_currency_frame({"USDEUR=X": 0.8, "GBPEUR=X": 1.2}), []),
    )

    toolkit.get_exchange_rates()

    # From the currency each company reports in to the euro, not to the listing currency.
    assert toolkit._statement_currencies.to_dict() == {
        "US": "USDEUR=X",
        "EU": "GBPEUR=X",
    }
    statement = pd.DataFrame(
        {"2021": [10.0, 10.0]},
        index=pd.MultiIndex.from_tuples([("US", "Revenue"), ("EU", "Revenue")]),
    )
    converted = toolkit_controller.currencies_model.convert_currencies(
        statement,
        toolkit._statement_currencies,
        pd.DataFrame({"USDEUR=X": [0.8], "GBPEUR=X": [1.2]}, index=["2021"]),
    )
    assert converted["2021"].tolist() == pytest.approx([8.0, 12.0])


def test_toolkit_currency_leaves_a_currency_pair_as_it_is_quoted(monkeypatch, caplog):
    # A currency pair has no profile, so its currency would be read from the symbol (USD).
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD"},
        prices={"US": 100.0, "EURUSD": 1.25},
    )

    assert toolkit._get_price_currencies(["US", "EURUSD"]) == {"US": "USD"}

    with caplog.at_level("WARNING", logger="financetoolkit"):
        converted = toolkit.get_historical_data(rounding=None)

    # The pair keeps its rate in dollars instead of 1.0 euro on every day.
    assert converted[("Close", "EURUSD")].eq(1.25).all()
    assert converted[("Close", "US")].iloc[-1] == pytest.approx(80.0)
    assert "EURUSD" not in caplog.text

    quote = pd.DataFrame(
        {
            "US": {"Price": 100.0, "Currency": "USD"},
            "EURUSD": {"Price": 1.25, "Currency": "USD"},
        }
    )
    converted_quote = toolkit._convert_at_latest_rate(quote, ["Price"])

    assert converted_quote.loc["Price"].tolist() == pytest.approx([80.0, 1.25])
    assert converted_quote.loc["Currency"].tolist() == ["EUR", "USD"]


def test_toolkit_currency_converts_quotes_and_estimates_at_the_rate_of_the_end_date(
    monkeypatch,
):
    toolkit, _ = _currency_toolkit(
        monkeypatch,
        "EUR",
        {"US": "USD", "UK": "GBp"},
        prices={"US": 100.0, "UK": 1000.0},
    )
    profile = pd.DataFrame(
        {
            "US": {
                "Price": 100.0,
                "Market Capitalization": 1e9,
                "Range": "90-110",
                "Currency": "USD",
                "Beta": 1.1,
            },
            "UK": {
                "Price": 1000.0,
                "Market Capitalization": 1e9,
                "Range": "900-1100",
                "Currency": "GBp",
                "Beta": 0.9,
            },
        }
    )

    converted = toolkit._convert_at_latest_rate(
        profile, ["Price"], major_rows=("Market Capitalization",)
    )

    # At 1.25 dollars to the euro; a London price is in pence and its market cap in pounds.
    assert converted.loc["Price"].tolist() == pytest.approx([80.0, 1000 / 100 / 1.25])
    assert converted.loc["Market Capitalization"].tolist() == pytest.approx(
        [8e8, 1e9 / 1.25]
    )
    assert converted.loc["Range"].tolist() == ["72.0-88.0", "7.2-8.8"]
    assert converted.loc["Currency"].tolist() == ["EUR", "EUR"]
    assert converted.loc["Beta"].tolist() == [1.1, 0.9]

    # The estimates from the currency each company reports in, without the analyst counts.
    monkeypatch.setattr(toolkit, "get_exchange_rates", lambda: None)
    toolkit._statement_currencies = pd.Series({"US": "USDEUR=X", "UK": "EUREUR=X"})
    toolkit._daily_exchange_rate_data = pd.DataFrame(
        {("Adj Close", "USDEUR=X"): [0.9, 0.8, float("nan")]},
        index=pd.period_range("2022-01-05", periods=3, freq="D"),
    )
    estimates = pd.DataFrame(
        {"2023": [10.0, 5.0, 4.0, 3.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("US", "Estimated EPS Average"),
                ("US", "Number of Analysts EPS"),
                ("UK", "Estimated EPS Average"),
                ("UK", "Number of Analysts EPS"),
            ]
        ),
    )

    assert toolkit._convert_analyst_estimates(estimates)[
        "2023"
    ].tolist() == pytest.approx([8.0, 5.0, 4.0, 3.0])

    # Without a currency, the estimates follow the statements to the currency of the prices,
    # so a forward P/E divides a price by earnings in the same currency.
    toolkit._currency = None
    toolkit._convert_currency = True
    assert toolkit._convert_analyst_estimates(estimates)[
        "2023"
    ].tolist() == pytest.approx([8.0, 5.0, 4.0, 3.0])

    toolkit._convert_currency = False
    assert toolkit._convert_analyst_estimates(estimates).equals(estimates)


def test_point_in_time_basket_total_is_public_once_every_ticker_filed(
    monkeypatch, known_fmp_plan
):
    statistics = pd.DataFrame(
        [
            ["2021-02-09", "2022-02-09", "2023-02-09"],
            ["2021-03-01", "2022-01-20", None],
            ["USD", "USD", "USD"],
            ["USD", "USD", "USD"],
        ],
        index=pd.MultiIndex.from_tuples(
            [
                ("AAPL", "Filing Date"),
                ("MSFT", "Filing Date"),
                ("AAPL", "Reported Currency"),
                ("MSFT", "Reported Currency"),
            ]
        ),
        columns=["2020", "2021", "2022"],
    )
    toolkit = _point_in_time_toolkit(monkeypatch, statistics, "2023-06-30")
    toolkit._basket = True
    statement = toolkit.get_income_statement()

    availability = toolkit._get_availability_dates(statement)

    # The latest filing of the two, and none where one of them has no filing date.
    assert availability.loc["Total"].tolist()[:2] == list(
        pd.to_datetime(["2021-03-02", "2022-02-10"])
    )
    assert pd.isna(availability.loc["Total"].iloc[2])


def test_factor_backtests_apply_the_figures_from_the_filing_day(
    monkeypatch, known_fmp_plan
):
    from financetoolkit.models import models_controller  # noqa: PLC0415

    toolkit = _point_in_time_toolkit(
        monkeypatch, POINT_IN_TIME_STATISTICS, "2023-06-30", point_in_time=False
    )
    ratios = toolkit.ratios

    # Without point_in_time the daily ratios apply AAPL's 2020 figures from the period end, the
    # factor backtests only from the day after the filing; MSFT's filing dates are its period
    # ends, so its figures count from four months after them, the deadline for a fiscal year.
    filed = ratios._as_filed()
    assert filed._period_end_dates.loc["AAPL"].tolist() == list(
        pd.to_datetime(["2021-02-10", "2022-02-10", "2023-02-10"])
    )
    assert filed._period_end_dates.loc["MSFT"].tolist() == list(
        pd.to_datetime(["2021-04-30", "2022-04-30", "2023-04-30"])
    )
    assert ratios.get_price_to_earnings_ratio(show_daily=True).loc[
        "2020-12-31", "AAPL"
    ] == pytest.approx(40.5117)
    as_filed = filed.get_price_to_earnings_ratio(show_daily=True)
    assert as_filed.loc[:"2021-02-09", "AAPL"].isna().all()
    assert as_filed.loc["2021-02-10", "AAPL"] == pytest.approx(41.3361)
    assert as_filed.loc[:"2021-04-29", "MSFT"].isna().all()
    # The module itself keeps its period end dates.
    assert ratios._period_end_dates.loc["AAPL", "2020"] == pd.Timestamp("2020-12-31")

    class Called(Exception):
        pass

    def capture(*arguments):
        raise Called(arguments[6])

    monkeypatch.setattr(models_controller.factor_model, "get_daily_factors", capture)
    with pytest.raises(Called) as called:
        toolkit.models.get_factor_analysis("get_altman_z_score")
    assert called.value.args[0].equals(filed._period_end_dates)


def test_a_ticker_without_statements_returns_empty_statements(monkeypatch):
    """A ticker no source has statements for gives empty statements, while the currency
    conversion would otherwise ask for the statistics, and so the balance sheet, again.
    """
    from financetoolkit import toolkit_controller

    calls = {"count": 0}

    def no_statements(**kwargs):  # noqa: ARG001
        calls["count"] += 1
        return pd.DataFrame(), pd.DataFrame(), ["XXQQZ1"], {}

    monkeypatch.setattr(
        toolkit_controller, "collect_financial_statements", no_statements
    )

    toolkit = Toolkit(
        ["XXQQZ1"],
        api_key="",
        start_date="2023-01-01",
        end_date="2024-12-31",
        convert_currency=True,
        benchmark_ticker=None,
    )

    assert toolkit.get_cash_flow_statement().empty
    assert toolkit.get_income_statement().empty
    assert toolkit.get_balance_sheet_statement().empty
    assert calls["count"] < 20  # noqa: PLR2004


def test_toolkit_currency_gives_the_options_the_prices_as_listed(monkeypatch):
    toolkit, _ = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})

    # The strikes of the option chains are in the listing currency, so are the prices
    # the Options module calculates on.
    assert toolkit.get_historical_data(rounding=None)[("Close", "US")].iloc[
        -1
    ] == pytest.approx(80.0)
    assert toolkit._get_listed_historical_data("daily")[("Close", "US")].eq(100.0).all()
    assert toolkit._get_listed_historical_data("yearly")[("Close", "US")].iloc[
        -1
    ] == pytest.approx(100.0)
    assert toolkit.options._daily_historical[("Close", "US")].eq(100.0).all()


def test_toolkit_currency_retrieves_the_rates_from_the_earliest_fiscal_period(
    monkeypatch,
):
    toolkit, _ = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    statement = pd.DataFrame(
        [[1.0, 2.0]],
        index=pd.MultiIndex.from_tuples([("US", "Revenue")]),
        columns=pd.PeriodIndex(["2021", "2022"], freq="Y"),
    )
    monkeypatch.setattr(
        toolkit,
        "_get_period_end_dates",
        lambda statement=None: pd.DataFrame(
            {
                "2021": [pd.Timestamp("2021-09-25")],
                "2022": [pd.Timestamp("2022-09-24")],
            },
            index=["US"],
        ),
    )

    # A fiscal year that ends before the lookback start date (2021-01-02) has its average
    # rate from its start, a year before its end.
    assert toolkit._lookback_start_date == "2021-01-02"
    assert toolkit._get_exchange_rate_start_date(statement) == "2020-09-10"


def test_toolkit_statement_average_rate_takes_the_pair_its_own_rates_only():
    toolkit, rates = _fiscal_exchange_rate_toolkit()
    statement = toolkit._income_statement
    alone = toolkit._get_statement_exchange_rates(statement, rate="average")["AAPL"]
    # Next to another pair, the dates EURUSD has no rate of its own (every Sunday here) are
    # filled with its last rate and no return, as fill_non_trading_days does.
    days = rates.index.to_period("D")
    sundays = days.dayofweek == 6  # noqa: PLR2004
    own = pd.Series(rates.to_numpy(), index=days).where(~sundays)
    toolkit._daily_exchange_rate_data = pd.DataFrame(
        {
            ("Adj Close", "EURUSD=X"): own.ffill(),
            ("Adj Close", "CHFUSD=X"): 1.1,
            ("Return", "EURUSD=X"): own.dropna().pct_change().reindex(days),
            ("Return", "CHFUSD=X"): 0.0,
        }
    )
    toolkit._statement_currencies = pd.Series({"AAPL": "EURUSD=X"})

    mixed = toolkit._get_statement_exchange_rates(statement, rate="average")["AAPL"]

    assert mixed[pd.Period("2021", "Y")] == pytest.approx(
        own["2020-09-27":"2021-09-25"].mean()
    )
    assert mixed[pd.Period("2021", "Y")] != pytest.approx(alone[pd.Period("2021", "Y")])


def test_other_toolkits_keep_the_currencies_found_before(monkeypatch):
    lookups = []

    def listing_currencies(self, as_listed=False):  # noqa: ARG001
        lookups.append(list(self._tickers))
        # Only the first lookup answers; a later one fails, as under a rate limit.
        if len(lookups) > 1:
            return pd.Series(dtype=object)
        return pd.Series({"SPY": "USD", "ASML.AS": "EUR"})

    monkeypatch.setattr(Toolkit, "_get_listing_currencies", listing_currencies)
    toolkit = Toolkit(
        tickers=["SPY", "ASML.AS"],
        currency="EUR",
        benchmark_ticker=None,
        start_date="2022-01-03",
        end_date="2022-01-07",
        sleep_timer=False,
    )

    assert toolkit._get_price_currencies(["SPY", "ASML.AS"]) == {
        "SPY": "USD",
        "ASML.AS": "EUR",
    }
    # A scenario of a stress test has a Toolkit of its own, which keeps them.
    scenario = toolkit._other_toolkit(
        ["SPY", "ASML.AS"], "2020-02-19", "2020-03-23", "EUR"
    )

    assert scenario._get_price_currencies(["SPY", "ASML.AS"]) == {
        "SPY": "USD",
        "ASML.AS": "EUR",
    }
    assert len(lookups) == 1


def test_market_caps_in_several_currencies_are_converted_to_one(monkeypatch):
    profile = pd.DataFrame(
        {
            "US": {"Market Capitalization": 100.0, "Currency": "USD"},
            "EU": {"Market Capitalization": 100.0, "Currency": "EUR"},
        }
    )
    listed, rates = _currency_toolkit(monkeypatch, None, {"US": "USD", "EU": "EUR"})
    monkeypatch.setattr(listed, "get_profile", lambda: profile)
    rates.rates["USDEUR=X"] = [0.8] * 5

    market_caps, currency = listed._get_market_caps()

    # Without a currency of its own the Toolkit adds them up in dollars, at the latest rate.
    assert currency == "USD"
    assert market_caps.to_dict() == pytest.approx({"US": 100.0, "EU": 125.0})
    # With one, the profile already is in it.
    converted, _ = _currency_toolkit(monkeypatch, "EUR", {"US": "USD", "EU": "EUR"})
    monkeypatch.setattr(
        converted, "get_profile", lambda: profile.assign(US=[80.0, "EUR"])
    )
    market_caps, currency = converted._get_market_caps()
    assert currency == "EUR"
    assert market_caps.to_dict() == pytest.approx({"US": 80.0, "EU": 100.0})


def test_a_euro_risk_free_rate_is_the_semi_annual_aaa_spot_rate_on_the_trading_days(
    monkeypatch, caplog
):
    """
    A euro rate comes from the ECB's AAA curve, converted from continuous to semi-annual
    compounding and carried over the trading days the curve has no quote, with a warning that
    counts the trading days before the curve starts.
    """
    from financetoolkit.economics.sources import ecb_model  # noqa: PLC0415

    trading_days = historical_dataset.index
    quoted_days = trading_days[10:][::2]
    continuous_rate = pd.Series(0.03, index=quoted_days)
    requests = []

    def aaa_curve(start_date, end_date, aaa_only=False):
        requests.append(aaa_only)
        return pd.DataFrame({"10Y": continuous_rate, "2Y": continuous_rate / 2})

    monkeypatch.setattr(ecb_model, "get_yield_curve", aaa_curve)

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date=str(trading_days[0]),
        end_date=str(trading_days[-1]),
        risk_free_rate="eur_10y",
        sleep_timer=False,
    )
    with caplog.at_level("WARNING"):
        toolkit.get_historical_data()
    daily_rate = toolkit._daily_risk_free_rate

    assert requests == [True]
    semi_annual = 2 * (np.exp(0.03 / 2) - 1)
    assert daily_rate.columns.tolist() == ["Open", "High", "Low", "Close", "Adj Close"]
    on_trading_days = daily_rate.reindex(trading_days)["Adj Close"]
    # The days before the first quote are left empty, as for the Treasury yields; the
    # calculations give them the first quote.
    assert on_trading_days.iloc[:10].isna().all()
    assert np.allclose(on_trading_days.iloc[10:], semi_annual)
    assert "the 10 trading days before it" in caplog.text

    monthly_rate = toolkit._get_module_risk_free_rate("monthly")["Adj Close"]
    assert monthly_rate.notna().all()
    assert monthly_rate.iloc[-1] == pytest.approx(semi_annual)


def test_the_first_days_of_a_range_take_the_last_quote_before_it(monkeypatch, caplog):
    """
    A range that starts on a day without a quote (a weekend, a holiday of the bond market)
    takes the last quote before it, so the rate of a day does not depend on where the range
    starts, and there is no warning: the rate does not start later.
    """
    from financetoolkit.economics.sources import ecb_model  # noqa: PLC0415

    trading_days = historical_dataset.index
    # A quote before the range, none on its first three days, then 0.02 from the fourth.
    before = trading_days[0] - 3
    continuous_rate = pd.concat(
        [
            pd.Series(0.04, index=pd.PeriodIndex([before], freq="D")),
            pd.Series(0.02, index=trading_days[3:]),
        ]
    )
    requests = []

    def aaa_curve(start_date, end_date, aaa_only=False):
        requests.append(start_date)
        return pd.DataFrame({"10Y": continuous_rate})

    monkeypatch.setattr(ecb_model, "get_yield_curve", aaa_curve)

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical_dataset,
        start_date=str(trading_days[0]),
        end_date=str(trading_days[-1]),
        risk_free_rate="eur_10y",
        sleep_timer=False,
    )
    with caplog.at_level("WARNING"):
        toolkit.get_historical_data()
    daily_rate = toolkit._daily_risk_free_rate["Adj Close"]

    # Looked up from two weeks before the range, and returned from its start on.
    assert requests == [
        str(trading_days[0].to_timestamp().date() - pd.Timedelta(days=14))
    ]
    assert daily_rate.index[0] == trading_days[0]
    on_trading_days = daily_rate.reindex(trading_days)
    assert np.allclose(on_trading_days.iloc[:3], 2 * np.expm1(0.04 / 2))
    assert np.allclose(on_trading_days.iloc[3:], 2 * np.expm1(0.02 / 2))
    assert "starts on" not in caplog.text


@pytest.mark.parametrize(
    "method",
    [
        Toolkit.get_balance_sheet_statement,
        Toolkit.get_income_statement,
        Toolkit.get_cash_flow_statement,
    ],
)
def test_the_newest_statement_parameters_are_last_so_positional_calls_keep_working(
    method,
):
    assert list(inspect.signature(method).parameters)[-3:] == [
        "common_size",
        "ttm",
        "calendar_years",
    ]


@pytest.mark.parametrize(
    "method",
    ["get_balance_sheet_statement", "get_income_statement", "get_cash_flow_statement"],
)
def test_common_size_of_a_statement_that_is_not_available_is_empty(method):
    toolkit = Toolkit(
        tickers=["AAPL"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        sleep_timer=False,
    )
    # Supplied statements are never downloaded again, so these stay empty.
    toolkit._balance_sheet_statement = pd.DataFrame()
    toolkit._income_statement = pd.DataFrame()
    toolkit._cash_flow_statement = pd.DataFrame()

    assert getattr(toolkit, method)(common_size=True).empty


def test_the_models_class_collects_the_statements_without_an_api_key(monkeypatch):
    """Without a key the statements come from Yahoo Finance for the models as they do for the ratios."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="",
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
        use_cached_data=False,
    )

    def collect(self, *args, **kwargs):
        self._income_statement = income_dataset

    monkeypatch.setattr(Toolkit, "get_income_statement", collect)

    statement = toolkit._get_module_statement("income_statement", "Models")

    assert statement.equals(income_dataset)


def quarterly_dataset(dataset):
    """The four yearly periods of a statement dataset, labelled as four consecutive quarters."""
    quarters = dataset.copy()
    quarters.columns = pd.period_range("2022Q1", periods=4, freq="Q")
    return quarters


def test_toolkit_ttm_is_the_last_four_quarters_summed():
    """The TTM sums the flows of the latest four quarters and takes the latest balance sheet."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=quarterly_dataset(balance_dataset),
        income=quarterly_dataset(income_dataset),
        cash=quarterly_dataset(cash_dataset),
        quarterly=True,
        convert_currency=False,
        start_date="2022-01-01",
        end_date="2022-12-31",
        sleep_timer=False,
    )

    income = toolkit.get_income_statement(rounding=12)
    with_ttm = toolkit.get_income_statement(ttm=True, rounding=12)

    assert list(with_ttm.columns) == ["TTM"]
    assert with_ttm.loc[("AAPL", "Revenue"), "TTM"] == pytest.approx(
        income.loc[("AAPL", "Revenue")].sum()
    )

    balance = toolkit.get_balance_sheet_statement(rounding=12)
    balance_ttm = toolkit.get_balance_sheet_statement(ttm=True, rounding=12)

    assert balance_ttm.loc[("AAPL", "Total Assets"), "TTM"] == pytest.approx(
        balance.loc[("AAPL", "Total Assets")].iloc[-1]
    )

    cash = toolkit.get_cash_flow_statement(ttm=True, rounding=12)

    assert list(cash.columns) == ["TTM"]


def test_toolkit_ttm_refuses_growth_and_transform():
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )

    for method in (
        toolkit.get_balance_sheet_statement,
        toolkit.get_income_statement,
        toolkit.get_cash_flow_statement,
    ):
        with pytest.raises(InvalidArgumentError):
            method(ttm=True, growth=True)

        with pytest.raises(InvalidArgumentError):
            method(ttm=True, transform="diff")


def test_toolkit_ttm_without_any_quarterly_figure_is_empty():
    """Quarterly statements without a single figure give an empty TTM, never the annual periods."""
    empty_balance = quarterly_dataset(balance_dataset) * np.nan
    empty_income = quarterly_dataset(income_dataset) * np.nan
    empty_cash = quarterly_dataset(cash_dataset) * np.nan

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=empty_balance,
        income=empty_income,
        cash=empty_cash,
        quarterly=True,
        convert_currency=False,
        start_date="2022-01-01",
        end_date="2022-12-31",
        sleep_timer=False,
    )

    for method in (
        toolkit.get_balance_sheet_statement,
        toolkit.get_income_statement,
        toolkit.get_cash_flow_statement,
    ):
        statement = method(ttm=True)

        assert statement.empty


def shifted_quarters(dataset, first_quarter):
    """The four periods of a statement dataset as four consecutive quarters from the given one."""
    quarters = dataset.copy()
    quarters.columns = pd.period_range(first_quarter, periods=4, freq="Q")
    return quarters


def test_toolkit_calendar_years_sum_the_four_calendar_quarters():
    """Flows are summed, share counts averaged and the balance sheet is that of the fourth quarter."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=quarterly_dataset(balance_dataset),
        income=quarterly_dataset(income_dataset),
        cash=quarterly_dataset(cash_dataset),
        quarterly=True,
        convert_currency=False,
        start_date="2022-01-01",
        end_date="2022-12-31",
        sleep_timer=False,
    )

    quarters = toolkit.get_income_statement(rounding=12)
    income = toolkit.get_income_statement(calendar_years=True, rounding=12)

    assert list(income.columns) == [pd.Period("2022", freq="Y")]
    assert income.loc[("AAPL", "Revenue")].iloc[0] == pytest.approx(
        quarters.loc[("AAPL", "Revenue")].sum()
    )
    assert income.loc[("AAPL", "Weighted Average Shares")].iloc[0] == pytest.approx(
        quarters.loc[("AAPL", "Weighted Average Shares")].mean()
    )

    balance = toolkit.get_balance_sheet_statement(calendar_years=True, rounding=12)

    assert balance.loc[("AAPL", "Total Assets")].iloc[0] == pytest.approx(
        balance_dataset.loc[("AAPL", "Total Assets")].iloc[-1]
    )

    cash = toolkit.get_cash_flow_statement(calendar_years=True, rounding=12)
    cash_quarters = quarterly_dataset(cash_dataset).loc["AAPL"]

    assert cash.loc[("AAPL", "Cash Beginning of Period")].iloc[0] == pytest.approx(
        cash_quarters.loc["Cash Beginning of Period"].iloc[0]
    )
    assert cash.loc[("AAPL", "Cash End of Period")].iloc[0] == pytest.approx(
        cash_quarters.loc["Cash End of Period"].iloc[-1]
    )


def test_toolkit_calendar_years_without_four_quarters_are_empty():
    """Quarters that span two calendar years complete neither of them."""
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=shifted_quarters(balance_dataset, "2022Q3"),
        income=shifted_quarters(income_dataset, "2022Q3"),
        cash=shifted_quarters(cash_dataset, "2022Q3"),
        quarterly=True,
        convert_currency=False,
        start_date="2022-01-01",
        end_date="2023-12-31",
        sleep_timer=False,
    )

    assert toolkit.get_income_statement(calendar_years=True).empty
    assert toolkit.get_cash_flow_statement(calendar_years=True).empty


@pytest.mark.parametrize(
    "method",
    ["get_income_statement", "get_cash_flow_statement"],
)
@pytest.mark.parametrize(
    "arguments",
    [
        {"ttm": True, "calendar_years": True},
        {"ttm": True, "trailing": 4},
        {"calendar_years": True, "trailing": 4},
    ],
)
def test_toolkit_statement_views_are_not_combined(method, arguments):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        balance=balance_dataset,
        income=income_dataset,
        cash=cash_dataset,
        convert_currency=False,
        sleep_timer=False,
    )

    with pytest.raises(InvalidArgumentError):
        getattr(toolkit, method)(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [{"api_key": ""}, {"api_key": "", "enforce_source": "YahooFinance"}],
)
def test_toolkit_calendar_years_need_a_paid_plan(arguments):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
        **arguments,
    )

    for method in (
        toolkit.get_balance_sheet_statement,
        toolkit.get_income_statement,
        toolkit.get_cash_flow_statement,
    ):
        with pytest.raises(InvalidArgumentError, match="calendar_years"):
            method(calendar_years=True)


def test_toolkit_calendar_years_follow_the_source_of_the_call(monkeypatch):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        api_key="",
        enforce_source="YahooFinance",
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
    )
    # A paid key, without probing for its plan.
    toolkit._api_key, toolkit._fmp_plan = "paid", "Premium"
    asked = {}

    def collect(*args, only_source=None, **kwargs):
        asked["only_source"] = only_source
        return pd.DataFrame(), None

    monkeypatch.setattr(toolkit, "_get_quarterly_statement", collect)

    toolkit.get_income_statement(
        calendar_years=True, enforce_source="FinancialModelingPrep"
    )

    assert asked["only_source"] == "FinancialModelingPrep"


@pytest.mark.parametrize(
    ("end_dates", "warned"),
    [(["2025-09-27", "2025-06-30"], True), (["2025-12-31", "2026-01-03"], False)],
)
def test_toolkit_says_when_fiscal_years_end_in_different_months(
    end_dates, warned, caplog
):
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        income=income_dataset,
        convert_currency=False,
        sleep_timer=False,
    )
    toolkit._statistics_statement = pd.DataFrame(
        {pd.Period("2025", freq="Y"): end_dates},
        index=pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Period End Date"]]),
    )

    toolkit.get_income_statement()

    assert ("end in different months" in caplog.text) is warned


def test_a_metric_reports_the_same_message_once(caplog):
    logger = logging.getLogger("financetoolkit")

    @error_model.handle_errors
    def metric():
        logger.warning("Said by every statement.")
        logger.warning("Said by every statement.")

    metric()

    assert caplog.text.count("Said by every statement.") == 1


def test_a_missing_treasury_yield_is_said(monkeypatch, caplog):
    from financetoolkit import toolkit_controller

    monkeypatch.setattr(
        toolkit_controller,
        "_get_historical_data",
        lambda *args, **kwargs: (pd.DataFrame(), []),
    )
    toolkit = Toolkit(["AAPL"], start_date="2024-01-02", end_date="2024-03-28")

    with caplog.at_level("WARNING"):
        toolkit.get_treasury_data()

    record = next(
        record
        for record in caplog.records
        if "No Treasury yield could be retrieved" in record.getMessage()
    )
    assert "risk free rate (10y) is missing" in record.getMessage()
    assert getattr(record, "qualifies_answer", False)


def test_a_quote_and_a_profile_without_an_api_key_come_from_yahoo_finance(monkeypatch):
    """Without a key Yahoo Finance answers, and a ticker it does not know is reported as without data."""
    columns = {"AAPL": pd.Series({"Price": 340.5, "Currency": "USD"}, dtype=object)}

    def company_rows(tickers, fields):
        found = [ticker for ticker in tickers if ticker in columns]
        frame = pd.DataFrame({ticker: columns[ticker] for ticker in found})
        return frame, [ticker for ticker in tickers if ticker not in columns]

    monkeypatch.setattr(yfinance_model, "get_company_rows", company_rows)
    toolkit = Toolkit(
        tickers=["AAPL", "NOPE"],
        api_key="",
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
        use_cached_data=False,
    )

    quote = toolkit.get_quote()

    assert list(quote.columns) == ["AAPL"]
    assert quote.loc["Price", "AAPL"] == 340.5
    assert toolkit._invalid_tickers == ["NOPE"]
    assert toolkit.get_profile().loc["Currency", "AAPL"] == "USD"


def test_a_toolkit_set_to_financial_modeling_prep_is_not_switched_to_yahoo_finance_for_a_quote(
    monkeypatch,
):
    def company_rows(tickers, fields):
        raise AssertionError("Yahoo Finance must not be asked")

    monkeypatch.setattr(yfinance_model, "get_company_rows", company_rows)
    toolkit = Toolkit(
        tickers=["AAPL"],
        api_key="",
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
        use_cached_data=False,
    )
    toolkit._enforce_source = "FinancialModelingPrep"

    frame, invalid = toolkit._complete_with_yahoo_finance(
        "quote", pd.DataFrame(), [], yfinance_model.QUOTE_FIELDS, []
    )

    assert frame.empty
    assert invalid == []


def test_a_ticker_yahoo_finance_could_not_be_reached_for_is_not_reported_as_invalid(
    monkeypatch,
):
    def company_rows(tickers, fields):
        return pd.DataFrame({"AAPL": pd.Series({"Price": 1.0}, dtype=object)}), [
            "UNKNOWN"
        ]

    monkeypatch.setattr(yfinance_model, "get_company_rows", company_rows)
    toolkit = Toolkit(
        tickers=["AAPL", "UNKNOWN", "FAILED"],
        api_key="",
        convert_currency=False,
        sleep_timer=False,
        progress_bar=False,
        use_cached_data=False,
    )

    toolkit.get_quote()

    assert toolkit._invalid_tickers == ["UNKNOWN"]


def test_the_country_of_a_profile_from_yahoo_finance_is_the_code_the_premiums_are_looked_up_by():
    profile = pd.DataFrame(
        {
            "AAPL": pd.Series({"Country": "United States"}, dtype=object),
            "ZZZ": pd.Series({"Country": "Atlantis"}, dtype=object),
        }
    )

    converted = Toolkit._country_names_to_codes(profile)

    assert converted.loc["Country"].tolist() == ["US", "Atlantis"]


@pytest.mark.parametrize("api_key", ["", "KEY"])
def test_historical_data_is_never_refused_for_the_plan(monkeypatch, caplog, api_key):
    """Intraday prices, dividends and splits come from Yahoo Finance where the plan has none."""
    from financetoolkit import fmp_model, toolkit_controller  # noqa: PLC0415

    requested = []

    def refuse(url, **_):
        requested.append(url)
        return pd.DataFrame(columns=["EXCLUSIVE ENDPOINT"])

    bars = pd.DataFrame(
        {
            column: [1.0, 1.1]
            for column in ("Open", "High", "Low", "Close", "Volume", "Return")
        }
        | {"Cumulative Return": [1.0, 1.1]},
        index=pd.PeriodIndex(["2024-01-02 14:30", "2024-01-02 15:30"], freq="min"),
    )
    day = pd.PeriodIndex(["2024-01-02"], freq="D", name="date")
    monkeypatch.setattr(fmp_model, "get_financial_data", refuse)
    monkeypatch.setattr(fmp_model, "is_free_plan_key", lambda _: True)
    (
        monkeypatch.setattr(
            toolkit_controller,
            "_determine_subscription_plan",
            lambda api_key: ("Free", False),
        )
        if hasattr(toolkit_controller, "_determine_subscription_plan")
        else None
    )
    monkeypatch.setattr(yfinance_model, "get_intraday_data", lambda **_: bars.copy())
    monkeypatch.setattr(
        yfinance_model,
        "get_dividend_calendar",
        lambda _: pd.DataFrame({"Adj Dividend": [0.5]}, index=day),
    )
    monkeypatch.setattr(
        yfinance_model,
        "get_stock_splits",
        lambda _: pd.DataFrame({"Numerator": [4], "Denominator": [1]}, index=day),
    )
    toolkit = Toolkit(
        ["IBM", "ORCL"],
        api_key=api_key,
        start_date="2024-01-01",
        end_date="2024-01-05",
        benchmark_ticker=None,
        use_cached_data=False,
    )
    requested.clear()

    assert toolkit.get_intraday_data()["Close"].notna().all().all()
    assert not any("historical-chart" in url or "quote" in url for url in requested)
    for events in (toolkit.get_dividend_calendar(), toolkit.get_stock_splits()):
        assert events.index.get_level_values(0).tolist() == ["IBM", "ORCL"]
    assert "current plan" not in caplog.text
    assert "paid plan" not in caplog.text


def _events(dates, column="Adj Dividend"):
    return pd.DataFrame(
        {column: [1.0] * len(dates)}, index=pd.PeriodIndex(dates, freq="D", name="date")
    )


def _free_toolkit(monkeypatch, tickers, **settings):
    from financetoolkit import toolkit_controller  # noqa: PLC0415

    monkeypatch.setattr(
        toolkit_controller,
        "_determine_subscription_plan",
        lambda api_key: ("Free", False),
    )
    return Toolkit(
        tickers,
        api_key="KEY",
        start_date="2020-01-01",
        end_date="2024-12-31",
        benchmark_ticker=None,
        use_cached_data=False,
        remove_invalid_tickers=True,
        **settings,
    )


def test_dividends_of_a_free_plan_are_completed_and_failures_are_named(
    monkeypatch, caplog
):
    from financetoolkit import toolkit_controller  # noqa: PLC0415

    requests = []
    monkeypatch.setattr(
        toolkit_controller,
        "_get_dividend_calendar",
        lambda **_: requests.append(1)
        or (pd.concat({"AAPL": _events(["2024-05-10"])}), ["DIS", "KO"]),
    )
    history = {
        "AAPL": _events(["2015-02-05", "2021-02-05", "2024-05-10"]),
        # Paid nothing in the dates of the Toolkit, which makes it no invalid ticker.
        "DIS": _events(["2019-12-13"]),
        "KO": None,
    }
    monkeypatch.setattr(yfinance_model, "get_dividend_calendar", history.get)

    toolkit = _free_toolkit(monkeypatch, ["AAPL", "DIS", "KO"])
    dividends = toolkit.get_dividend_calendar()

    assert [str(date) for _, date in dividends.index] == ["2021-02-05", "2024-05-10"]
    assert toolkit._tickers == ["AAPL", "DIS", "KO"]
    assert "No dividend calendar data is available for DIS." in caplog.text
    assert "gave no answer for the dividend calendar of KO" in caplog.text

    # Only the ticker without an answer is asked for again on the next call.
    history.update(AAPL=None, KO=_events(["2022-06-14"]))
    assert len(toolkit.get_dividend_calendar()) == 3
    history["KO"] = None
    assert len(toolkit.get_dividend_calendar()) == 3
    assert len(requests) == 1


@pytest.mark.parametrize("source", ["YahooFinance", "FinancialModelingPrep"])
def test_dividends_follow_the_enforced_source(monkeypatch, source):
    from financetoolkit import toolkit_controller  # noqa: PLC0415

    asked = []
    monkeypatch.setattr(
        toolkit_controller,
        "_get_dividend_calendar",
        lambda **_: asked.append("FinancialModelingPrep")
        or (pd.concat({"AAPL": _events(["2024-05-10"])}), []),
    )
    monkeypatch.setattr(
        yfinance_model,
        "get_dividend_calendar",
        lambda _: asked.append("YahooFinance") or _events(["2024-05-10"]),
    )

    _free_toolkit(monkeypatch, ["AAPL"], enforce_source=source).get_dividend_calendar()

    assert asked == [source]


def test_the_reason_without_data_is_said_when_no_source_has_it(monkeypatch, caplog):
    from financetoolkit import fmp_model  # noqa: PLC0415

    toolkit = _free_toolkit(monkeypatch, ["AAPL", "XYZ"])
    monkeypatch.setattr(
        fmp_model,
        "get_financial_data",
        lambda url, **_: pd.DataFrame(columns=["LIMIT REACH"]),
    )
    monkeypatch.setattr(
        yfinance_model,
        "get_company_rows",
        lambda tickers, fields: (
            pd.DataFrame({"AAPL": {"Symbol": "AAPL", "Price": 1.0}}),
            ["XYZ"],
        ),
    )

    toolkit.get_quote()

    assert "limit from Financial Modeling Prep has been reached" in caplog.text
    assert "following tickers: XYZ." in caplog.text


def test_the_modules_use_the_profiles_without_a_key(monkeypatch):
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    profile = pd.DataFrame(
        {
            "AAPL": [3e12, "USD", "Technology", "Consumer Electronics"],
            "MSFT": [1e12, "USD", "Technology", "Software - Infrastructure"],
        },
        index=["Market Capitalization", "Currency", "Sector", "Industry"],
    )
    monkeypatch.setattr(
        yfinance_model, "get_company_rows", lambda tickers, _: (profile[tickers], [])
    )

    construction = toolkit.portfolio
    assert construction._get_classification(["AAPL"], "Sector").tolist() == [
        "Technology"
    ]
    market_caps, currency = construction._market_cap_function()
    assert market_caps.tolist() == [3e12, 1e12]
    assert currency == "USD"
    assert toolkit._get_statement_profile().loc["Industry", "MSFT"] == (
        "Software - Infrastructure"
    )


def test_profiles_and_quotes_keep_to_an_enforced_yahoo_finance(
    monkeypatch, known_fmp_plan
):
    toolkit = Toolkit(
        tickers=["AAPL"],
        api_key="KEY",
        enforce_source="YahooFinance",
        start_date="2022-01-01",
        sleep_timer=False,
    )
    monkeypatch.setattr(
        toolkit,
        "_collect_per_ticker",
        lambda **_: pytest.fail("FinancialModelingPrep is asked"),
    )
    monkeypatch.setattr(
        yfinance_model,
        "get_company_rows",
        lambda tickers, _: (
            pd.DataFrame({t: [1.0] for t in tickers}, index=["Beta"]),
            [],
        ),
    )

    assert toolkit.get_profile().loc["Beta", "AAPL"] == 1.0
    assert toolkit.get_quote().loc["Beta", "AAPL"] == 1.0


def _yahoo_finance_fund(ticker):
    if ticker == "AAPL":
        return pd.Series(dtype=float), pd.DataFrame()
    return (
        pd.Series({"Technology": 0.6, "Energy": 0.4}, name="Sector"),
        pd.DataFrame(
            {"Name": ["Apple Inc"], "Weight": [0.08]},
            index=pd.Index(["AAPL"], name="Asset"),
        ),
    )


def test_fund_data_without_a_key_comes_from_yahoo_finance(monkeypatch, caplog):
    asked = []
    monkeypatch.setattr(
        yfinance_model,
        "get_fund_portfolio",
        lambda ticker: asked.append(ticker) or _yahoo_finance_fund(ticker),
    )
    toolkit = Toolkit(["SPY", "AAPL"], api_key="", benchmark_ticker=None)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        sectors = toolkit.etf.get_sector_weightings()
        holdings = toolkit.etf.get_holdings()

    assert sectors.to_dict() == {"SPY": {"Technology": 0.6, "Energy": 0.4}}
    assert holdings.loc[("SPY", "AAPL"), "Weight"] == pytest.approx(0.08)
    assert "Only the ten largest holdings of SPY" in caplog.text
    assert "There are no sector weightings for AAPL" in caplog.text
    assert "No fund holdings data is available for AAPL" in caplog.text

    # Kept, so neither is asked for again, and still said to be the largest only.
    asked.clear()
    caplog.clear()
    toolkit.etf.get_sector_weightings()
    toolkit.etf.get_holdings()
    assert not asked
    assert "Only the ten largest holdings of SPY" in caplog.text

    # All holdings and the countries need a key.
    assert toolkit._collect_fund_data("holdings") is None
    assert toolkit._collect_fund_data("country_weightings") is None


def test_fund_data_a_plan_leaves_out_is_completed(monkeypatch, known_fmp_plan, caplog):
    # The plan has VOO only, so SPY comes from Yahoo Finance and why the plan has no
    # data for it is not said.
    def refuse(name):
        def collect(tickers, **_):
            error_model.check_for_error_messages(
                {"SPY": pd.DataFrame(columns=["LIMIT REACH"])}, "Premium"
            )
            return name, []

        return collect

    monkeypatch.setattr(
        "financetoolkit.toolkit_controller._get_etf_sector_weightings",
        refuse(pd.DataFrame({"VOO": {"Technology": 0.3, "Utilities": 0.7}})),
    )
    monkeypatch.setattr(
        "financetoolkit.toolkit_controller._get_etf_holdings", refuse(pd.DataFrame())
    )
    monkeypatch.setattr(yfinance_model, "get_fund_portfolio", _yahoo_finance_fund)
    toolkit = Toolkit(["VOO", "SPY"], api_key="KEY", benchmark_ticker=None)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        sectors = toolkit._collect_fund_data("sector_weightings")
        assert not caplog.text
        toolkit._collect_fund_data("largest_holdings")

    assert sectors["VOO"].dropna().to_dict() == {"Technology": 0.3, "Utilities": 0.7}
    assert sectors["SPY"].dropna().to_dict() == {"Technology": 0.6, "Energy": 0.4}
    # Ten holdings are fewer than there are, so the limit that is the cause is said.
    assert "limit" in caplog.text.lower()


def test_a_ticker_yahoo_finance_did_not_answer_for_is_asked_again(monkeypatch, caplog):
    answers = {"SPY": _yahoo_finance_fund("SPY"), "VOO": None}
    monkeypatch.setattr(yfinance_model, "get_fund_portfolio", answers.get)
    toolkit = Toolkit(["SPY", "VOO"], api_key="", benchmark_ticker=None)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        first = toolkit._collect_fund_data("sector_weightings")
    assert "could not be reached for the fund sector weightings of VOO" in caplog.text
    assert list(first.columns) == ["SPY"]

    answers["VOO"] = _yahoo_finance_fund("VOO")
    second = toolkit._collect_fund_data("sector_weightings")
    assert list(second.columns) == ["SPY", "VOO"]


def test_analyst_views_outside_the_dates_keep_the_ticker(monkeypatch, caplog):
    monkeypatch.setattr(
        yfinance_model,
        "get_analyst_recommendations",
        lambda *_: pd.DataFrame(columns=["Buy"]),
    )
    toolkit = Toolkit(
        ["NVDA"],
        api_key="",
        benchmark_ticker=None,
        end_date="2025-12-31",
        remove_invalid_tickers=True,
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert toolkit.get_analyst_recommendations().empty

    assert toolkit._tickers == ["NVDA"]
    assert "the latest four months only" in caplog.text


def test_analyst_views_without_a_key_come_from_yahoo_finance(monkeypatch, caplog):
    consensus = pd.Series({"Buy": 3.0, "Consensus": "Buy"}, dtype=object)
    views = {"AAPL": consensus, "SPY": pd.Series(dtype=object), "DOWN": None}
    monkeypatch.setattr(yfinance_model, "get_analyst_consensus", views.get)
    toolkit = Toolkit(list(views), api_key="", benchmark_ticker=None)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = toolkit.get_analyst_consensus()

    assert list(result.columns) == ["AAPL"]
    assert "No analyst consensus data is available for SPY" in caplog.text
    assert "could not be reached for the analyst consensus of DOWN" in caplog.text


def test_analyst_views_a_plan_leaves_out_are_completed(
    monkeypatch, known_fmp_plan, caplog
):
    grades = pd.DataFrame(
        {"New Grade": ["Buy"]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2026-01-05"), "Baird")], names=["Date", "Grading Company"]
        ),
    )
    monkeypatch.setattr(
        "financetoolkit.toolkit_controller._get_stock_grades",
        lambda tickers, **_: (pd.concat({"MSFT": grades}), ["AAPL"]),
    )
    monkeypatch.setattr(
        yfinance_model, "get_stock_grades", lambda ticker, start, end: grades
    )
    toolkit = Toolkit(["AAPL", "MSFT"], api_key="KEY", benchmark_ticker=None)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = toolkit.get_stock_grades()

    assert result.index.get_level_values(0).tolist() == ["AAPL", "MSFT"]
    assert not caplog.text
