"""Fundamentals Model Tests"""

# ruff: noqa

import pandas as pd
import pytest

from financetoolkit import fundamentals_model


def test_collect_financial_statements_invalid_ticker_type():
    with pytest.raises(ValueError, match="tickers must be a str or a list of str"):
        fundamentals_model.collect_financial_statements(
            tickers=123, statement="income", api_key="test_key"  # Invalid type
        )


def test_collect_financial_statements_missing_api_key():
    with pytest.raises(ValueError, match="Please enter an API key"):
        fundamentals_model.collect_financial_statements(
            tickers="AAPL",
            statement="income",
            api_key="",
            enforce_source="FinancialModelingPrep",
        )


def test_a_period_ending_after_the_end_date_leaves_the_statistics_too(monkeypatch):
    import pandas as pd

    from financetoolkit import fmp_model

    def fake_statement(ticker, **kwargs):
        return pd.DataFrame(
            {
                "2021": ["2021-12-31", "USD", 1.0],
                "2022": ["2022-12-31", "USD", 2.0],
                "2023": ["2023-12-31", "USD", 3.0],
            },
            index=["periodEndDate", "reportedCurrency", "totalAssets"],
        )

    monkeypatch.setattr(fmp_model, "get_financial_statement", fake_statement)

    def normalization(name):
        return pd.read_csv(
            f"financetoolkit/normalization/{name}.csv", index_col=0
        ).iloc[:, 0]

    total, statistics, *_ = fundamentals_model.collect_financial_statements(
        tickers=["AAA", "BBB"],
        statement="balance",
        api_key="KEY",
        start_date="2021-01-01",
        end_date="2023-06-30",
        fmp_statement_format=normalization("balance"),
        fmp_statistics_format=normalization("statistics"),
        sleep_timer=False,
        enforce_source="FinancialModelingPrep",
    )

    # Fiscal 2023 ends on 31 December, after the end date, so neither holds it.
    assert [str(period) for period in total.columns] == ["2021", "2022"]
    assert [str(period) for period in statistics.columns] == ["2021", "2022"]


def test_a_line_item_reported_as_0_in_one_period_is_left_out(monkeypatch, caplog):
    import numpy as np
    import pandas as pd

    from financetoolkit import fmp_model
    from financetoolkit.mcp_server.registry import diagnostics_model

    # A partly read latest quarter: the revenue is filled, the net income 0.
    def fake_statement(ticker, **kwargs):
        periods = ["2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
        return pd.DataFrame(
            [
                ["2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"],
                ["USD"] * 5,
                [60.0, 62.0, 63.0, 64.0, 75.0],
                [1.8, 1.9, 2.0, 2.1, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            index=[
                "periodEndDate",
                "reportedCurrency",
                "revenue",
                "bottomLineNetIncome",
                "researchAndDevelopmentExpenses",
            ],
            columns=periods,
        )

    monkeypatch.setattr(fmp_model, "get_financial_statement", fake_statement)

    def normalization(name):
        return pd.read_csv(
            f"financetoolkit/normalization/{name}.csv", index_col=0
        ).iloc[:, 0]

    total, *_ = fundamentals_model.collect_financial_statements(
        tickers=["COST"],
        statement="income",
        api_key="KEY",
        quarter=True,
        fmp_statement_format=normalization("income"),
        fmp_statistics_format=normalization("statistics"),
        sleep_timer=False,
        enforce_source="FinancialModelingPrep",
    )

    net_income = total.loc[("COST", "Net Income")]
    assert np.isnan(net_income[pd.Period("2026Q3", freq="Q")])
    assert net_income[pd.Period("2026Q2", freq="Q")] == 2.1
    # An item the company never reports keeps its zeros.
    assert (total.loc[("COST", "Research and Development Expenses")] == 0).all()

    note = next(
        record.getMessage()
        for record in caplog.records
        if "income statement" in record.getMessage()
    )
    assert note.startswith(
        "No income statement data is available for COST in 2026Q3 (Net Income)"
    )
    assert diagnostics_model.MISSING_DATA_PATTERN.search(note)


def test_yahoo_finance_says_when_its_few_periods_start_later_than_the_start_date(
    monkeypatch, caplog
):
    from financetoolkit import fmp_model, fundamentals_model, yfinance_model

    columns = pd.PeriodIndex(["2025Q4", "2026Q1", "2026Q2", "2026Q3"], freq="Q")
    statement = pd.DataFrame({column: [1.0] for column in columns}, index=["Revenue"])
    monkeypatch.setattr(
        yfinance_model, "get_financial_statement", lambda **_: statement.copy()
    )
    monkeypatch.setattr(
        yfinance_model, "get_statistics_statement", lambda *_, **__: pd.DataFrame()
    )

    with caplog.at_level("WARNING"), fmp_model.log_server_errors_once():
        for start_date in ("2000-01-01", "2025-01-01"):
            fundamentals_model.collect_financial_statements(
                tickers=["XYZ"],
                statement="income",
                api_key="",
                start_date=start_date,
                quarter=True,
            )

    warned = [
        record.getMessage()
        for record in caplog.records
        if "returns only the latest" in record.getMessage()
    ]

    assert len(warned) == 1
    assert "4 quarterly periods" in warned[0]
    assert "starts in 2025Q4" in warned[0]
    assert "not on the same basis" in warned[0]
