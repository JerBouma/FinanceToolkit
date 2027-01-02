"""Models Controller Tests""" ""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.distress import credit_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# The GNP implicit price deflator of the U.S. Bureau of Economic Analysis (NIPA table 1.7.9,
# 2017 = 100) for the years the offline datasets cover, which the Ohlson O-Score deflates the
# total assets with.
GNP_DEFLATOR = pd.DataFrame(
    {
        "United States": [
            18.246,
            97.339,
            98.262,
            100.0,
            102.225,
            103.909,
            105.306,
            110.081,
            117.942,
            122.361,
            125.496,
            128.801,
        ]
    },
    index=pd.PeriodIndex(
        ["1968"] + [str(year) for year in range(2015, 2026)], freq="Y", name="Date"
    ),
)


@pytest.fixture(autouse=True)
def offline_gnp_deflator(monkeypatch):
    """Serves the GNP deflator of the Ohlson O-Score without a download."""
    from financetoolkit.economics.sources import bea_model  # noqa: PLC0415

    monkeypatch.setattr(
        bea_model, "get_gross_national_product_deflator", lambda: GNP_DEFLATOR
    )


def test_get_dupont_analysis(recorder, models_module):
    recorder.capture(models_module.get_dupont_analysis())
    recorder.capture(models_module.get_dupont_analysis(growth=True))
    recorder.capture(models_module.get_dupont_analysis(growth=True, lag=[1, 2, 3]))
    recorder.capture(models_module.get_dupont_analysis(method="extended"))
    recorder.capture(models_module.get_dupont_analysis(method="extended", growth=True))
    recorder.capture(
        models_module.get_dupont_analysis(method="extended", growth=True, lag=[1, 2, 3])
    )
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_dupont_analysis(method="nissim_penman")


def test_get_enterprise_value_breakdown(recorder, models_module):
    recorder.capture(models_module.get_enterprise_value_breakdown())
    recorder.capture(models_module.get_enterprise_value_breakdown(growth=True))
    recorder.capture(
        models_module.get_enterprise_value_breakdown(growth=True, lag=[1, 2, 3])
    )


def test_get_weighted_average_cost_of_capital(recorder, models_module):
    recorder.capture(models_module.get_weighted_average_cost_of_capital().round(1))
    recorder.capture(
        models_module.get_weighted_average_cost_of_capital(growth=True).round(1)
    )
    recorder.capture(
        models_module.get_weighted_average_cost_of_capital(growth=True, lag=[1, 2, 3])
    )


def test_get_intrinsic_valuation(recorder, models_module):
    recorder.capture(
        models_module.get_intrinsic_valuation(
            growth_rate=0.05,
            perpetual_growth_rate=0.02,
            weighted_average_cost_of_capital=0.10,
        )
    )
    recorder.capture(
        models_module.get_intrinsic_valuation(
            growth_rate=[0.05, 0.08],
            perpetual_growth_rate=0.02,
            weighted_average_cost_of_capital=0.10,
        )
    )


def test_get_gordon_growth_model(recorder, models_module):
    recorder.capture(
        models_module.get_gordon_growth_model(rate_of_return=0.1, growth_rate=0.09)
    )
    recorder.capture(
        models_module.get_gordon_growth_model(
            rate_of_return=0.2, growth_rate=0.1, project_periods=10
        )
    )


def test_get_altman_z_score(recorder, models_module):
    recorder.capture(models_module.get_altman_z_score())
    recorder.capture(models_module.get_altman_z_score(growth=True))
    recorder.capture(models_module.get_altman_z_score(growth=True, lag=[1, 2, 3]))


def test_get_piotroski_score(recorder, models_module):
    recorder.capture(models_module.get_piotroski_score())


def test_get_present_value_of_growth_opportunities(recorder, models_module):
    recorder.capture(models_module.get_present_value_of_growth_opportunities())
    recorder.capture(
        models_module.get_present_value_of_growth_opportunities(calculate_daily=True)
    )


def test_get_economic_value_added(recorder, models_module):
    recorder.capture(models_module.get_economic_value_added())
    recorder.capture(models_module.get_economic_value_added(growth=True))


def test_get_beneish_m_score(recorder, models_module):
    recorder.capture(models_module.get_beneish_m_score())
    recorder.capture(models_module.get_beneish_m_score(growth=True))


def test_get_ohlson_o_score(recorder, models_module):
    recorder.capture(models_module.get_ohlson_o_score())
    recorder.capture(models_module.get_ohlson_o_score(growth=True))
    recorder.capture(models_module.get_ohlson_o_score(growth=True, lag=[1, 2, 3]))


def test_get_zmijewski_score(recorder, models_module):
    recorder.capture(models_module.get_zmijewski_score())
    recorder.capture(models_module.get_zmijewski_score(growth=True))
    recorder.capture(models_module.get_zmijewski_score(growth=True, lag=[1, 2, 3]))


def test_get_sustainable_growth_rate(recorder, models_module):
    recorder.capture(models_module.get_sustainable_growth_rate())
    recorder.capture(models_module.get_sustainable_growth_rate(growth=True))


def test_get_internal_growth_rate(recorder, models_module):
    recorder.capture(models_module.get_internal_growth_rate())
    recorder.capture(models_module.get_internal_growth_rate(growth=True))


def test_get_market_value_added(recorder, models_module):
    recorder.capture(models_module.get_market_value_added())
    recorder.capture(models_module.get_market_value_added(growth=True))


def test_get_tobins_q_ratio(recorder, models_module):
    recorder.capture(models_module.get_tobins_q_ratio())
    recorder.capture(models_module.get_tobins_q_ratio(growth=True))


def test_get_free_cash_flow_to_firm(recorder, models_module):
    recorder.capture(models_module.get_free_cash_flow_to_firm())
    recorder.capture(models_module.get_free_cash_flow_to_firm(growth=True))


def test_get_free_cash_flow_to_equity(recorder, models_module):
    recorder.capture(models_module.get_free_cash_flow_to_equity())
    recorder.capture(models_module.get_free_cash_flow_to_equity(growth=True))


def test_get_two_stage_dividend_discount_model(recorder, models_module):
    recorder.capture(
        models_module.get_two_stage_dividend_discount_model(
            rate_of_return=0.10, high_growth_rate=0.12, stable_growth_rate=0.03
        )
    )
    recorder.capture(
        models_module.get_two_stage_dividend_discount_model(
            rate_of_return=[0.10, 0.09],
            high_growth_rate=0.12,
            stable_growth_rate=0.03,
            high_growth_periods=3,
        )
    )


def test_get_residual_income(recorder, models_module):
    recorder.capture(models_module.get_residual_income())
    recorder.capture(models_module.get_residual_income(growth=True))


def test_get_springate_score(recorder, models_module):
    recorder.capture(models_module.get_springate_score())
    recorder.capture(models_module.get_springate_score(growth=True))


def test_get_grover_score(recorder, models_module):
    recorder.capture(models_module.get_grover_score())
    recorder.capture(models_module.get_grover_score(growth=True))


def test_get_fulmer_h_score(recorder, models_module):
    recorder.capture(models_module.get_fulmer_h_score())
    recorder.capture(models_module.get_fulmer_h_score(growth=True))


def test_get_altman_z_score_models(recorder, models_module):
    for model in ("private", "non-manufacturing", "emerging"):
        recorder.capture(models_module.get_altman_z_score(method=model))

    # The four-variable models leave out sales, and the emerging market score is the
    # non-manufacturing score plus 3.25.
    non_manufacturing = models_module.get_altman_z_score(
        method="non-manufacturing", rounding=10
    )
    emerging = models_module.get_altman_z_score(method="emerging", rounding=10)
    assert "Sales to Total Assets" not in non_manufacturing.index.get_level_values(1)
    difference = (
        emerging.xs("Altman Z-Score", level=1)
        - non_manufacturing.xs("Altman Z-Score", level=1)
    ).stack()
    assert ((difference - 3.25).abs() < 1e-8).all()

    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_altman_z_score(method="zeta")


def test_get_taffler_z_score(recorder, models_module):
    recorder.capture(models_module.get_taffler_z_score())
    recorder.capture(models_module.get_taffler_z_score(growth=True))


def test_capital_asset_pricing_inputs_cover_the_trailing_span():
    from types import SimpleNamespace

    import pandas as pd
    import pytest

    from financetoolkit.models.models_controller import Models
    from financetoolkit.models.valuation import intrinsic_model, wacc_model

    quarters = pd.period_range("2023Q1", "2024Q4", freq="Q")
    risk_free_rate = pd.Series(0.04, index=quarters)
    benchmark_returns = pd.Series(0.0225, index=quarters)

    # Quarterly data with a trailing 4 quarters: the flows are trailing twelve months, so
    # the rates are annual (4% and 4% + 5%), not the quarterly 1% and 2.25%.
    risk_free, market_return = Models._capital_asset_pricing_inputs(
        SimpleNamespace(_quarterly=True), risk_free_rate, benchmark_returns, 0.05, 4
    )
    assert risk_free.iloc[-1] == pytest.approx(0.04)
    assert market_return.iloc[-1] == pytest.approx(0.09)

    # Net Income of 100 over the year on a Book Value of 1000, with a Beta of 1.2, earns
    # exactly the annual Cost of Equity of 4% + 1.2 * 5% = 10%.
    beta = pd.DataFrame({"AAPL": 1.2}, index=quarters)
    cost_of_equity = wacc_model.get_cost_of_equity(risk_free, beta, market_return)
    assert cost_of_equity["AAPL"].iloc[-1] == pytest.approx(0.10)
    residual_income = intrinsic_model.get_residual_income(
        net_income=100,
        cost_of_equity=cost_of_equity["AAPL"].iloc[-1],
        book_value_of_equity=1000,
    )
    assert residual_income == pytest.approx(0)

    # Without trailing the rates stay per quarter, and the default premium (the average
    # benchmark return above the per-quarter rate, 1.25%, when no country premium is
    # known) scales the same way.
    no_country = SimpleNamespace(
        _quarterly=True,
        _country_risk_premiums=pd.Series({"AAPL": float("nan")}),
        _tickers=["AAPL"],
        _cash_flow_statement=pd.DataFrame(
            1.0,
            index=pd.MultiIndex.from_tuples([("AAPL", "Net Income")]),
            columns=quarters,
        ),
    )
    risk_free, market_return = Models._capital_asset_pricing_inputs(
        no_country, risk_free_rate, benchmark_returns, None
    )
    assert risk_free.iloc[-1] == pytest.approx(0.01)
    assert market_return.iloc[-1] == pytest.approx(0.0225)
    risk_free, market_return = Models._capital_asset_pricing_inputs(
        no_country, risk_free_rate, benchmark_returns, None, 4
    )
    assert market_return.iloc[-1] == pytest.approx(0.09)


def _historical_premium_of_costamare(tickers):
    """
    The premium of CMRE, without a country premium, next to the given tickers: CMRE reports
    2022 to 2025, AAPL (with a country premium) up to its fiscal 2026 already.
    """
    from types import SimpleNamespace  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models.models_controller import Models  # noqa: PLC0415

    years = pd.period_range("2022", "2026", freq="Y")
    statement = pd.DataFrame(
        [[1.0, 1.0, 1.0, 1.0, float("nan")], [1.0] * 5],
        index=pd.MultiIndex.from_tuples(
            [("CMRE", "Net Income"), ("AAPL", "Net Income")]
        ),
        columns=years,
    )
    models = SimpleNamespace(
        _quarterly=False,
        _tickers=tickers,
        _country_risk_premiums=pd.Series({"CMRE": float("nan"), "AAPL": 0.045}).reindex(
            tickers
        ),
        _cash_flow_statement=statement.loc[tickers],
    )
    risk_free, market_return = Models._capital_asset_pricing_inputs(
        models,
        pd.Series(0.04, index=years),
        pd.Series([0.10, 0.12, 0.08, 0.14, 0.30], index=years),
        None,
    )
    if isinstance(market_return, pd.DataFrame):
        market_return = market_return["CMRE"]
    return (market_return - risk_free).iloc[0]


def test_the_historical_premium_covers_the_periods_of_each_company():
    import pytest  # noqa: PLC0415

    # The average excess return of 2022-2025 alone, and next to a ticker that has reported
    # 2026, rather than the 0.1080 of 2022-2026.
    assert _historical_premium_of_costamare(["CMRE"]) == pytest.approx(0.07)
    assert _historical_premium_of_costamare(["CMRE", "AAPL"]) == pytest.approx(0.07)


def test_cost_of_equity_follows_trailing(models_module):
    import pandas as pd

    # A trailing sum of two years of Net Income or Interest Expense is charged the Cost of
    # Equity of two years, in residual income and in the WACC (and so EVA and PVGO). Without
    # a premium the Cost of Equity is the risk-free rate, which doubles.
    single = models_module.get_residual_income(rounding=10, market_risk_premium=0).xs(
        "Cost of Equity", level=1
    )
    double = models_module.get_residual_income(
        rounding=10, trailing=2, market_risk_premium=0
    ).xs("Cost of Equity", level=1)
    pd.testing.assert_frame_equal(double, 2 * single, rtol=1e-6)

    wacc_single = models_module.get_weighted_average_cost_of_capital(
        rounding=10, market_risk_premium=0
    ).xs("Cost of Equity", level=1)
    wacc_double = models_module.get_weighted_average_cost_of_capital(
        rounding=10, trailing=2, market_risk_premium=0
    ).xs("Cost of Equity", level=1)
    pd.testing.assert_frame_equal(wacc_double, 2 * wacc_single, rtol=1e-6)

    # With a premium, both use the same Beta of the two years of daily returns.
    pd.testing.assert_frame_equal(
        models_module.get_residual_income(rounding=10, trailing=2).xs(
            "Cost of Equity", level=1
        ),
        models_module.get_weighted_average_cost_of_capital(rounding=10, trailing=2).xs(
            "Cost of Equity", level=1
        ),
        rtol=1e-6,
    )


def test_intrinsic_valuation_discounts_the_free_cash_flow_to_firm(models_module):
    import pandas as pd

    from financetoolkit.models.valuation import intrinsic_model

    valuation = models_module.get_intrinsic_valuation(
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        weighted_average_cost_of_capital=0.10,
        rounding=10,
    )
    fcff = models_module.get_free_cash_flow_to_firm(rounding=15).xs(
        "Free Cash Flow to Firm", level=1
    )

    for ticker in models_module._tickers:
        expected = intrinsic_model.get_intrinsic_value(
            cash_flow=fcff.loc[ticker].dropna().iloc[-1],
            growth_rate=0.05,
            perpetual_growth_rate=0.02,
            weighted_average_cost_of_capital=0.10,
            cash_and_cash_equivalents=models_module._balance_sheet_statement.loc[
                ticker, "Cash and Cash Equivalents"
            ]
            .dropna()
            .iloc[-1],
            total_debt=models_module._balance_sheet_statement.loc[ticker, "Total Debt"]
            .dropna()
            .iloc[-1],
            shares_outstanding=models_module._income_statement.loc[
                ticker, "Weighted Average Shares Diluted"
            ]
            .dropna()
            .iloc[-1],
            # The marketable securities are added back with the cash, as the EV breakdown deducts both.
            short_term_investments=models_module._balance_sheet_statement.loc[
                ticker, "Short Term Investments"
            ]
            .dropna()
            .iloc[-1],
        ).round(10)
        pd.testing.assert_frame_equal(valuation.loc[ticker], expected)

    # The capital expenditure and working capital are not cash flows to value a company on.
    with pytest.raises(InvalidArgumentError, match="cash_flow_type must be one of"):
        models_module.get_intrinsic_valuation(
            0.05, 0.02, 0.10, cash_flow_type="Capital Expenditure"
        )
    # Without a discount rate above the perpetual growth rate there is no valuation.
    assert models_module.get_intrinsic_valuation(0.05, 0.10, 0.10).empty


def test_quarterly_valuations_use_the_trailing_twelve_months(
    models_module, monkeypatch
):
    import pandas as pd

    monkeypatch.setattr(models_module, "_quarterly", True)

    pd.testing.assert_frame_equal(
        models_module.get_intrinsic_valuation(0.05, 0.02, 0.10),
        models_module.get_intrinsic_valuation(0.05, 0.02, 0.10, trailing=4),
    )
    pd.testing.assert_frame_equal(
        models_module.get_graham_number(),
        models_module.get_graham_number(trailing=4),
    )


def test_present_value_of_growth_opportunities_uses_the_cost_of_equity(models_module):
    import pandas as pd

    pvgo = models_module.get_present_value_of_growth_opportunities(rounding=10)
    cost_of_equity = models_module.get_weighted_average_cost_of_capital(rounding=15).xs(
        "Cost of Equity", level=1
    )
    income = models_module._income_statement
    earnings_per_share = (
        income.loc[:, "Net Income", :]
        / income.loc[:, "Weighted Average Shares Diluted", :]
    )
    close = models_module._historical_data["yearly"]["Close"]

    expected = close[models_module._tickers] - (earnings_per_share / cost_of_equity).T
    expected = expected.loc[pvgo.index].round(10)
    pd.testing.assert_frame_equal(pvgo, expected, check_names=False, rtol=1e-8)


def test_residual_income_charges_the_beginning_book_value(models_module):
    import pandas as pd

    residual_income = models_module.get_residual_income(rounding=10)
    balance = models_module._balance_sheet_statement
    beginning_book_value = (
        balance.loc[:, "Total Shareholder Equity", :]
        - balance.loc[:, "Preferred Stock", :]
    ).shift(1, axis=1)

    book_value = residual_income.xs("Book Value of Equity", level=1)
    pd.testing.assert_frame_equal(
        book_value,
        beginning_book_value.loc[book_value.index, book_value.columns],
        check_names=False,
    )
    expected = (
        residual_income.xs("Net Income", level=1)
        - residual_income.xs("Cost of Equity", level=1) * book_value
    )
    pd.testing.assert_frame_equal(
        residual_income.xs("Residual Income", level=1), expected, rtol=1e-6
    )


def test_economic_value_added_uses_the_unrounded_wacc(models_module):
    import pandas as pd

    eva = models_module.get_economic_value_added(rounding=15)
    wacc = models_module.get_weighted_average_cost_of_capital(
        show_full_results=False, rounding=15
    )

    eva_wacc = eva.xs("Weighted Average Cost of Capital", level=1).dropna(
        axis=1, how="all"
    )
    pd.testing.assert_frame_equal(
        eva_wacc, wacc.loc[eva_wacc.index, eva_wacc.columns], check_names=False
    )


def test_models_take_operating_income_as_ebit(models_module):
    import pandas as pd

    altman = models_module.get_altman_z_score(rounding=10)
    income = models_module._income_statement
    balance = models_module._balance_sheet_statement
    expected = (
        income.loc[:, "Operating Income", :] / balance.loc[:, "Total Assets", :]
    ).round(10)

    ebit_to_assets = altman.xs("EBIT to Total Assets", level=1)
    pd.testing.assert_frame_equal(
        ebit_to_assets,
        expected.loc[ebit_to_assets.index, ebit_to_assets.columns],
        check_names=False,
    )


def test_growth_rates_use_beginning_equity_and_ending_assets(models_module):
    import pandas as pd

    income = models_module._income_statement
    balance = models_module._balance_sheet_statement
    cash = models_module._cash_flow_statement
    net_income = income.loc[:, "Net Income", :]
    retention = 1 - cash.loc[:, "Dividends Paid", :].abs() / net_income

    sustainable = models_module.get_sustainable_growth_rate(rounding=10)
    expected = (
        net_income / balance.loc[:, "Total Equity", :].shift(1, axis=1) * retention
    ).round(10)
    pd.testing.assert_frame_equal(
        sustainable,
        expected.loc[sustainable.index, sustainable.columns],
        check_names=False,
    )

    internal = models_module.get_internal_growth_rate(rounding=10)
    retained_return = net_income / balance.loc[:, "Total Assets", :] * retention
    expected = (retained_return / (1 - retained_return)).round(10)
    pd.testing.assert_frame_equal(
        internal, expected.loc[internal.index, internal.columns], check_names=False
    )


def test_dividend_discount_models_drop_an_unfinished_period():
    from types import SimpleNamespace

    import pandas as pd

    from financetoolkit.models.models_controller import Models

    years = pd.period_range("2022", "2024", freq="Y")
    dividends = pd.DataFrame({"AAPL": [0.9, 0.95, 0.5]}, index=years)

    def complete(last_day: str) -> pd.DataFrame:
        days = pd.period_range("2022-01-03", last_day, freq="D")
        historical = {
            "yearly": pd.concat({"Dividends": dividends}, axis=1),
            "daily": pd.DataFrame(index=days),
        }
        return Models._complete_period_dividends(
            SimpleNamespace(_quarterly=False, _historical_data=historical)
        )

    # Data up to the last trading day of the year covers the whole year.
    assert complete("2024-12-31").index[-1] == years[-1]
    # Data ending in June leaves 2024 unfinished, so 2023 is the last complete year.
    assert complete("2024-06-28").index[-1] == years[-2]


def test_operating_profit_after_taxes_uses_the_wacc_tax_rate(models_module):
    import pandas as pd

    from financetoolkit.models.valuation import wacc_model

    income = models_module._income_statement
    tax_rate = wacc_model.get_corporate_tax_rate(
        income.loc[:, "Income Tax Expense", :], income.loc[:, "Income Before Tax", :]
    )
    expected = (income.loc[:, "Operating Income", :] * (1 - tax_rate)).round(6)

    for result in (
        models_module.get_economic_value_added(rounding=6),
        models_module.get_free_cash_flow_to_firm(rounding=6),
    ):
        nopat = result.xs("Net Operating Profit After Taxes", level=1)
        pd.testing.assert_frame_equal(
            nopat,
            expected.loc[nopat.index, nopat.columns],
            check_names=False,
            check_freq=False,
        )


def test_quarterly_dividend_discount_models_use_an_annual_dividend(
    models_module, monkeypatch
):
    import pandas as pd
    import pytest

    from financetoolkit.models.valuation import intrinsic_model

    monkeypatch.setattr(models_module, "_quarterly", True)

    quarterly_dividends = models_module._complete_period_dividends()
    annual_dividend = quarterly_dividends.rolling(4).sum().iloc[-1]
    last_quarter = quarterly_dividends.index[-1]

    gordon = models_module.get_gordon_growth_model(
        rate_of_return=0.08, growth_rate=0.03, project_periods=2, rounding=10
    )
    # The last complete quarter is valued off the trailing four quarters of dividends.
    assert gordon.loc[last_quarter, "AAPL"] == pytest.approx(
        annual_dividend["AAPL"] * 1.03 / 0.05
    )
    # The projection steps are years, four quarters apart.
    assert list(gordon.index[-2:]) == [last_quarter + 4, last_quarter + 8]
    assert gordon.loc[last_quarter + 8, "AAPL"] == pytest.approx(
        annual_dividend["AAPL"] * 1.03**2 * 1.03 / 0.05
    )

    two_stage = models_module.get_two_stage_dividend_discount_model(
        0.08, 0.1, 0.03, rounding=10
    )
    expected = intrinsic_model.get_two_stage_dividend_discount_model(
        dividends_per_share=annual_dividend["MSFT"],
        rate_of_return=0.08,
        high_growth_rate=0.1,
        stable_growth_rate=0.03,
    ).round(10)
    pd.testing.assert_frame_equal(two_stage.loc["MSFT"], expected)


def test_graham_number_trails_only_the_earnings(models_module):
    import numpy as np
    import pandas as pd

    income = models_module._income_statement
    balance = models_module._balance_sheet_statement
    shares = income.loc[:, "Weighted Average Shares Diluted", :]

    earnings_per_share = (
        income.loc[:, "Net Income", :].T.rolling(2).sum() / shares.T.rolling(2).mean()
    ).T
    # Book value is point in time: the closing equity over the shares of that period.
    book_value_per_share = (
        balance.loc[:, "Total Shareholder Equity", :]
        - balance.loc[:, "Preferred Stock", :]
    ) / shares
    expected = np.sqrt(22.5 * earnings_per_share * book_value_per_share).round(6)

    graham = models_module.get_graham_number(trailing=2, rounding=6)
    pd.testing.assert_frame_equal(
        graham,
        expected.loc[graham.index, graham.columns],
        check_names=False,
        check_freq=False,
    )


def test_wacc_with_a_period_missing_from_the_balance_sheet():
    """A year the balance sheet lacks leaves the WACC of that year missing, not an error."""
    import pandas as pd  # noqa: PLC0415

    from financetoolkit import Toolkit  # noqa: PLC0415

    balance = pd.read_pickle("tests/datasets/balance_dataset.pickle")
    balance = balance.drop(columns=[c for c in balance.columns if str(c) == "2022"])
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=pd.read_pickle("tests/datasets/historical_dataset.pickle"),
        balance=balance,
        income=pd.read_pickle("tests/datasets/income_dataset.pickle"),
        cash=pd.read_pickle("tests/datasets/cash_dataset.pickle"),
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
        use_cached_data=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")

    wacc = toolkit.models.get_weighted_average_cost_of_capital()

    assert not wacc.empty
    assert wacc.loc[("AAPL", "Weighted Average Cost of Capital"), "2020"] > 0


def _use_quarterly_statements(models_module, monkeypatch, quarters=10):
    """Swap in ten quarters of statements built from the yearly ones, with a different
    scale per quarter so consecutive quarters and quarters a year apart differ."""
    import numpy as np
    import pandas as pd

    columns = pd.period_range("2020Q1", periods=quarters, freq="Q")
    factors = 1 + 0.1 * np.sin(np.arange(quarters) * 1.3) + 0.02 * np.arange(quarters)

    def to_quarterly(statement):
        values = np.column_stack(
            [
                statement.iloc[:, quarter % statement.shape[1]].to_numpy(dtype=float)
                * factor
                for quarter, factor in enumerate(factors)
            ]
        )
        # Scale the rows differently as well, so ratios of two items change over time.
        row_scale = 1 + 0.03 * np.cos(
            np.outer(np.arange(len(statement)), np.arange(quarters))
        )
        return pd.DataFrame(values * row_scale, index=statement.index, columns=columns)

    for name in [
        "_balance_sheet_statement",
        "_income_statement",
        "_cash_flow_statement",
    ]:
        monkeypatch.setattr(
            models_module, name, to_quarterly(getattr(models_module, name))
        )
    monkeypatch.setattr(models_module, "_quarterly", True)


def test_piotroski_score_compares_quarters_year_over_year(models_module, monkeypatch):
    yearly = models_module.get_piotroski_score()
    # On yearly data the change-based criteria compare with the previous column.
    balance = models_module._balance_sheet_statement
    current_ratio = (
        balance.loc[:, "Total Current Assets", :]
        / balance.loc[:, "Total Current Liabilities", :]
    )
    for ticker in models_module._tickers:
        for period in yearly.columns:
            assert yearly.loc[
                (ticker, "Change in Current Ratio Criteria"), period
            ] == int(
                current_ratio.loc[ticker, period]
                > current_ratio.loc[ticker, period - 1]
            )

    _use_quarterly_statements(models_module, monkeypatch)
    # trailing=1 scores single quarters (the default sums four), so the criteria can be
    # recomputed from the quarterly statements as they are.
    quarterly = models_module.get_piotroski_score(trailing=1)
    balance = models_module._balance_sheet_statement
    income = models_module._income_statement
    current_ratio = (
        balance.loc[:, "Total Current Assets", :]
        / balance.loc[:, "Total Current Liabilities", :]
    )
    gross_margin = (
        income.loc[:, "Revenue", :] - income.loc[:, "Cost of Goods Sold", :]
    ) / income.loc[:, "Revenue", :]

    # One quarter for the beginning total assets plus four for the year-over-year comparison.
    assert list(quarterly.columns) == list(balance.columns[5:])
    for ticker in models_module._tickers:
        for period in quarterly.columns:
            scores = quarterly.loc[ticker, period]
            assert scores["Change in Current Ratio Criteria"] == int(
                current_ratio.loc[ticker, period]
                > current_ratio.loc[ticker, period - 4]
            )
            assert scores["Gross Margin Criteria"] == int(
                gross_margin.loc[ticker, period] > gross_margin.loc[ticker, period - 4]
            )


def test_piotroski_score_trailing_uses_the_balances_a_year_apart(
    models_module, monkeypatch
):
    _use_quarterly_statements(models_module, monkeypatch)
    piotroski = models_module.get_piotroski_score(trailing=4)
    balance = models_module._balance_sheet_statement
    income = models_module._income_statement

    total_assets = balance.loc[:, "Total Assets", :]
    beginning_assets = total_assets.shift(4, axis=1)
    leverage = balance.loc[:, "Long Term Debt", :] / (
        (beginning_assets + total_assets) / 2
    )
    return_on_assets = (
        income.loc[:, "Net Income", :].T.rolling(4).sum().T / beginning_assets
    )

    assert not piotroski.empty
    for ticker in models_module._tickers:
        for period in piotroski.columns:
            scores = piotroski.loc[ticker, period]
            assert scores["Return on Assets Criteria"] == int(
                return_on_assets.loc[ticker, period] > 0
            )
            assert scores["Change in Leverage Criteria"] == int(
                leverage.loc[ticker, period] < leverage.loc[ticker, period - 4]
            )


def test_beneish_m_score_compares_quarters_year_over_year(models_module, monkeypatch):
    import pandas as pd

    yearly = models_module.get_beneish_m_score(rounding=10)
    revenue = models_module._income_statement.loc[:, "Revenue", :]
    pd.testing.assert_frame_equal(
        yearly.xs("Sales Growth Index", level=1).dropna(axis=1, how="all"),
        (revenue / revenue.shift(1, axis=1)).round(10).dropna(axis=1, how="all"),
        check_names=False,
    )

    _use_quarterly_statements(models_module, monkeypatch)
    quarterly = models_module.get_beneish_m_score(rounding=10, trailing=1)
    revenue = models_module._income_statement.loc[:, "Revenue", :]
    expected = (revenue / revenue.shift(4, axis=1)).round(10)

    pd.testing.assert_frame_equal(
        quarterly.xs("Sales Growth Index", level=1),
        expected.loc[:, quarterly.columns],
        check_names=False,
    )
    # The first year has nothing to compare with.
    m_score = quarterly.xs("Beneish M-Score", level=1)
    assert m_score.loc[:, : revenue.columns[3]].isna().all().all()
    assert m_score.loc[:, revenue.columns[4] :].notna().all().all()


def test_ohlson_o_score_compares_quarters_year_over_year(models_module, monkeypatch):
    import pandas as pd

    _use_quarterly_statements(models_module, monkeypatch)
    quarterly = models_module.get_ohlson_o_score(rounding=10, trailing=1)
    net_income = models_module._income_statement.loc[:, "Net Income", :]
    prior = net_income.shift(4, axis=1)
    expected = ((net_income - prior) / (net_income.abs() + prior.abs())).round(10)

    pd.testing.assert_frame_equal(
        quarterly.xs("Change in Net Income", level=1),
        expected.loc[:, quarterly.columns],
        check_names=False,
    )
    # Without a prior year the loss indicator is unknown, not 0.
    indicator = quarterly.xs("Negative Income Indicator", level=1)
    assert indicator.loc[:, : net_income.columns[3]].isna().all().all()


def test_get_reverse_discounted_cash_flow(recorder, models_module):
    recorder.capture(
        models_module.get_reverse_discounted_cash_flow(
            weighted_average_cost_of_capital=0.09
        )
    )
    recorder.capture(
        models_module.get_reverse_discounted_cash_flow(
            perpetual_growth_rate={"AAPL": 0.02, "MSFT": 0.03},
            weighted_average_cost_of_capital=0.1,
            cash_flow_type="Operating Cash Flow",
        )
    )


def test_get_earnings_power_value(recorder, models_module):
    recorder.capture(
        models_module.get_earnings_power_value(weighted_average_cost_of_capital=0.08)
    )
    recorder.capture(
        models_module.get_earnings_power_value(
            weighted_average_cost_of_capital=0.08, periods=2
        )
    )


def test_get_monte_carlo_intrinsic_valuation(recorder, models_module):
    recorder.capture(
        models_module.get_monte_carlo_intrinsic_valuation(
            growth_rate=0.08, weighted_average_cost_of_capital=0.09, simulations=2000
        )
    )


def test_get_merton_distance_to_default(recorder, models_module):
    recorder.capture(models_module.get_merton_distance_to_default())
    recorder.capture(models_module.get_merton_distance_to_default(time_horizon=2))


def synthetic_rating_table(small_scale=1.5):
    """A rating table in Damodaran's layout, the small and financial ranges scaled from the large."""
    import pandas as pd  # noqa: PLC0415

    bounds = [
        -100000,
        0.2,
        0.65,
        0.8,
        1.25,
        1.5,
        1.75,
        2,
        2.25,
        2.5,
        3,
        4.25,
        5.5,
        6.5,
        8.5,
    ]
    ratings = [
        "D",
        "C",
        "CC",
        "CCC",
        "B-",
        "B",
        "B+",
        "BB",
        "BB+",
        "BBB",
        "A-",
        "A",
        "A+",
        "AA",
        "AAA",
    ]
    spreads = [
        0.19,
        0.16,
        0.13,
        0.09,
        0.05,
        0.03,
        0.028,
        0.018,
        0.014,
        0.011,
        0.009,
        0.008,
        0.007,
        0.0055,
        0.004,
    ]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "Firm Type": firm_type,
                    "Lower": [bound * scale for bound in bounds],
                    "Upper": [bound * scale for bound in bounds[1:]] + [100000],
                    "Rating": ratings,
                    "Default Spread": spreads,
                }
            )
            for firm_type, scale in (
                ("Large", 1),
                ("Small", small_scale),
                ("Financial", 0.3),
            )
        ]
    )


def test_get_synthetic_credit_rating(recorder, models_module, monkeypatch):
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    table = synthetic_rating_table()
    monkeypatch.setattr(damodaran_model, "get_synthetic_rating_table", lambda: table)

    recorder.capture(models_module.get_synthetic_credit_rating())
    recorder.capture(models_module.get_synthetic_credit_rating(firm_type="small"))
    with pytest.raises(InvalidArgumentError, match="firm_type must be one of"):
        models_module.get_synthetic_credit_rating(firm_type="tiny")


def test_synthetic_credit_rating_names_tickers_in_another_currency(
    models_module, monkeypatch, caplog
):
    import copy  # noqa: PLC0415

    from financetoolkit.mcp_server.registry.diagnostics_model import (  # noqa: PLC0415
        MISSING_DATA_PATTERN,
    )
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    monkeypatch.setattr(
        damodaran_model, "get_synthetic_rating_table", synthetic_rating_table
    )
    caplog.set_level("WARNING", logger="financetoolkit")
    models = copy.copy(models_module)
    models._statement_currencies = pd.Series({"AAPL": "USD", "MSFT": "EUR"})
    models._risk_free_rate_currency = "USD"

    # The cost of debt of a company reporting in euros is not built on a dollar rate unsaid.
    models.get_synthetic_credit_rating()
    assert "while MSFT (EUR) report in another currency" in caplog.text
    # Words the MCP server passes on as a note beside the answer.
    assert MISSING_DATA_PATTERN.search(caplog.messages[-1])

    caplog.clear()
    models._risk_free_rate_currency = "EUR"
    models.get_synthetic_credit_rating()
    assert "while AAPL (USD) report in another currency" in caplog.text


def test_synthetic_credit_rating_of_a_basket_total_uses_its_summed_market_cap(
    basket_toolkit, monkeypatch
):
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    # A small table that needs a far higher coverage, so that the table read shows in the rating.
    monkeypatch.setattr(
        damodaran_model,
        "get_synthetic_rating_table",
        lambda: synthetic_rating_table(small_scale=5),
    )

    automatic = basket_toolkit.models.get_synthetic_credit_rating()
    large = basket_toolkit.models.get_synthetic_credit_rating(firm_type="large")
    small = basket_toolkit.models.get_synthetic_credit_rating(firm_type="small")

    # AAPL and MSFT are large in 2020-2022, so is their Total: it reads the large table as they do.
    periods = ["2020", "2021", "2022"]
    assert (
        automatic.loc[("Total", "Rating"), periods].tolist()
        == large.loc[("Total", "Rating"), periods].tolist()
    )
    assert (
        automatic.loc[("Total", "Rating"), periods].tolist()
        != small.loc[("Total", "Rating"), periods].tolist()
    )


def test_get_peer_comparison_without_peer_data(models_module):
    assert models_module.get_peer_comparison().empty


def test_get_magic_formula(recorder, models_module):
    recorder.capture(models_module.get_magic_formula())


def test_get_mohanram_g_score(recorder, models_module):
    recorder.capture(models_module.get_mohanram_g_score(variance_periods=2))


def test_get_dechow_f_score(recorder, models_module):
    recorder.capture(models_module.get_dechow_f_score())


def test_get_montier_c_score(recorder, models_module):
    recorder.capture(models_module.get_montier_c_score())


def test_get_accruals_ratio(recorder, models_module):
    recorder.capture(models_module.get_accruals_ratio())


GROWTH = 1.03
QUARTERS = 20


def synthetic_models(items, quarterly=True):
    """
    A Models instance on synthetic statements, without the Toolkit around it. Items map a
    statement row to its values per ticker; the same frame serves as every statement.
    """
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models.models_controller import Models  # noqa: PLC0415

    tickers = sorted({ticker for values in items.values() for ticker in values})
    length = len(next(iter(next(iter(items.values())).values())))
    columns = pd.period_range(
        "2019Q1" if quarterly else "2010",
        periods=length,
        freq="Q" if quarterly else "Y",
    )
    statement = (
        pd.DataFrame(
            {
                (ticker, row): values[ticker]
                for row, values in items.items()
                for ticker in values
            },
            index=columns,
            dtype=float,
        )
        .T.sort_index()
        .rename_axis([None, None])
    )
    models = object.__new__(Models)
    models._tickers = tickers
    models._balance_sheet_statement = statement
    models._income_statement = statement
    models._cash_flow_statement = statement
    models._quarterly = quarterly
    models._rounding = 10
    models._start_date = None
    models._end_date = None
    models._period_end_dates_source = None
    models._profile_source = None
    models._historical_data = {
        "daily": pd.DataFrame(
            {("Close", ticker): [100.0] for ticker in tickers},
            index=pd.period_range("2023-12-29", periods=1, freq="D"),
        )
    }
    return models


def growing(start, length=QUARTERS):
    """Values that grow 3% a period."""
    return [start * GROWTH**period for period in range(length)]


def growing_company():
    """A company whose every item grows 3% a quarter, so 12.55% a year."""
    rows = {
        "Total Assets": 1000,
        "Total Current Assets": 400,
        "Total Current Liabilities": 200,
        "Total Liabilities": 500,
        "Cash and Short Term Investments": 100,
        "Cash and Cash Equivalents": 80,
        "Short Term Investments": 20,
        "Long Term Investments": 50,
        "Short Term Debt": 30,
        "Long Term Debt": 150,
        "Total Debt": 180,
        "Accounts Receivable": 60,
        "Inventory": 40,
        "Property, Plant and Equipment": 300,
        "Other Current Assets": 10,
        "Tax Payables": 5,
        "Revenue": 250,
        "Cost of Goods Sold": 150,
        "Operating Income": 50,
        "Income Before Tax": 40,
        "Income Tax Expense": 8,
        "Net Income": 25,
        "Research and Development Expenses": 12,
        "Selling and Marketing Expenses": 15,
        "Depreciation and Amortization": 10,
        "Operating Cash Flow": 30,
        "Free Cash Flow": 20,
        "Capital Expenditure": -10,
        "Cash Flow from Investing": -20,
    }
    items = {row: {"A": growing(start)} for row, start in rows.items()}
    items["Weighted Average Shares Diluted"] = {"A": [10.0] * QUARTERS}
    return items


def test_quarterly_scores_compare_year_over_year():
    import numpy as np  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    models = synthetic_models(growing_company())
    g = GROWTH ** np.arange(QUARTERS)
    yearly_growth = GROWTH**4 - 1
    average_assets = 1000 * (g[-1] + g[-5]) / 2

    montier = models.get_montier_c_score(trailing=4).loc["A"]
    quarter_over_quarter = models.get_montier_c_score(trailing=1).loc["A"]
    # 12.55% a year is above Montier's 10%, 3% a quarter is not.
    assert montier.loc["Total Asset Growth"].iloc[-1] == 1
    assert quarter_over_quarter.loc["Total Asset Growth"].iloc[-1] == 0
    # A full trailing sum and the one a year back are needed for the first signs.
    assert str(montier.columns[0]) == "2020Q4"

    dechow = models.get_dechow_f_score(trailing=4).loc["A"]
    assert dechow.loc["Change in Cash Sales"].iloc[-1] == pytest.approx(yearly_growth)
    assert dechow.loc["Change in Receivables"].iloc[-1] == pytest.approx(
        60 * (g[-1] - g[-5]) / average_assets
    )
    assert dechow.loc["Soft Assets"].iloc[-1] == pytest.approx(
        (1000 - 300 - 100) / 1000
    )

    accruals = models.get_accruals_ratio(trailing=4).loc["A"]
    assert accruals.loc["Cash Flow Accruals Ratio"].iloc[-1] == pytest.approx(
        (25 - 30 + 20) * g[-4:].sum() / average_assets
    )
    balance_sheet = (
        (400 - 80) * (g[-1] - g[-5])
        - (200 - 30 - 5) * (g[-1] - g[-5])
        - 10 * g[-4:].sum()
    )
    assert accruals.loc["Balance Sheet Accruals Ratio"].iloc[-1] == pytest.approx(
        balance_sheet / average_assets
    )

    # Three yearly growth rates of trailing sums take sixteen quarters.
    mohanram = models.get_mohanram_g_score(trailing=4).loc["A"]
    assert str(mohanram.columns[0]) == "2022Q4"
    assert mohanram.loc["G-Score"].notna().all()


def test_quarterly_scores_default_to_a_trailing_year():
    import pandas as pd  # noqa: PLC0415

    models = synthetic_models(growing_company())
    for method in (
        "get_dechow_f_score",
        "get_montier_c_score",
        "get_mohanram_g_score",
        "get_accruals_ratio",
    ):
        pd.testing.assert_frame_equal(
            getattr(models, method)(), getattr(models, method)(trailing=4)
        )


def test_default_wacc_covers_a_year():
    import pandas as pd  # noqa: PLC0415

    models = synthetic_models(growing_company())
    requested = []

    def weighted_average_cost_of_capital(trailing=None, **kwargs):  # noqa: ARG001
        requested.append(trailing)
        return pd.DataFrame(
            {"2023Q4": [0.09]},
            index=pd.MultiIndex.from_tuples(
                [("A", "Weighted Average Cost of Capital")]
            ),
        )

    models._weighted_average_cost_of_capital = weighted_average_cost_of_capital

    models.get_earnings_power_value()
    models.get_reverse_discounted_cash_flow()
    models.get_monte_carlo_intrinsic_valuation(growth_rate=0.05, simulations=10)
    models.get_earnings_power_value(trailing=2)
    models.get_reverse_discounted_cash_flow(trailing=2)
    models.get_monte_carlo_intrinsic_valuation(
        growth_rate=0.05, simulations=10, trailing=8
    )

    # The WACC is a yearly rate: a year of interest expense on quarterly data, whatever
    # the trailing of the cash flows.
    assert requested == [4, 4, 4, 4, 4, 4]


def test_quality_scores_use_gross_debt_issuance_and_fixed_assets():
    items = {
        "Total Assets": {"A": [1000.0] * 3, "B": [1000.0] * 3},
        "Property, Plant and Equipment": {
            "A": [500.0, 500.0, 400.0],
            "B": [500.0, 500.0, 400.0],
        },
        "Gross Property, Plant and Equipment": {"A": [1000.0] * 3},
        "Depreciation and Amortization": {
            "A": [100.0, 100.0, 90.0],
            "B": [100.0, 100.0, 90.0],
        },
        "Gross Long Term Debt Issued": {"A": [0.0, 0.0, 50.0]},
        "Long Term Debt Issued": {"A": [0.0, 0.0, -10.0], "B": [0.0, 0.0, -10.0]},
        "Common Stock Issued": {"A": [0.0] * 3, "B": [0.0] * 3},
        "Revenue": {"A": [100.0] * 3, "B": [100.0] * 3},
    }
    models = synthetic_models(items, quarterly=False)

    # Both issued 50 of debt and repaid 60; only the gross issuance, which A reports,
    # shows the issuance.
    dechow = models.get_dechow_f_score()
    assert dechow.loc[("A", "Actual Issuance")].iloc[-1] == 1
    assert dechow.loc[("B", "Actual Issuance")].iloc[-1] == 0

    # Depreciation fell relative to gross fixed assets (10% to 9%) while it rose relative
    # to the net amount (20% to 22.5%), which only the gross amount reveals.
    montier = models.get_montier_c_score()
    assert montier.loc[("A", "Depreciation to Fixed Assets")].iloc[-1] == 1
    assert montier.loc[("B", "Depreciation to Fixed Assets")].iloc[-1] == 0


def test_quarterly_valuations_use_a_year_of_cash_flow_and_revenue():
    import numpy as np  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    from financetoolkit.models.valuation import intrinsic_model  # noqa: PLC0415

    models = synthetic_models(growing_company())
    g = GROWTH ** np.arange(QUARTERS)
    last_year = g[-4:].sum()

    epv = models.get_earnings_power_value(weighted_average_cost_of_capital=0.1)
    assert epv.loc["A", "Normalized Operating Income"] == pytest.approx(
        0.2 * 250 * last_year
    )
    assert epv.loc["A", "Normalized NOPAT"] == pytest.approx(
        0.2 * 250 * last_year * 0.8
    )

    reverse = models.get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09, cash_flow_type="Free Cash Flow"
    )
    assert reverse.loc["A", "Cash Flow"] == pytest.approx(20 * last_year)
    # Trailing sums that grow 3% a quarter grow 12.55% a year.
    assert reverse.loc["A", "Historical Growth Rate"] == pytest.approx(GROWTH**4 - 1)

    simulated = models.get_monte_carlo_intrinsic_valuation(
        growth_rate=0.05,
        growth_rate_volatility=0,
        perpetual_growth_rate=0.02,
        perpetual_growth_rate_volatility=0,
        weighted_average_cost_of_capital=0.09,
        weighted_average_cost_of_capital_volatility=0,
        simulations=10,
        cash_flow_type="Free Cash Flow",
    )
    expected = float(
        intrinsic_model.get_intrinsic_value(
            20 * last_year,
            0.05,
            0.02,
            0.09,
            80 * g[-1],
            180 * g[-1],
            10,
            5,
            short_term_investments=20 * g[-1],
        )
        .loc["Intrinsic Value"]
        .iloc[0]
    )
    assert simulated.loc["A", "Mean"] == pytest.approx(expected)


def test_market_values_use_the_traded_close(models_module):
    import pytest  # noqa: PLC0415

    prices = models_module._period_prices()
    close = models_module._historical_data["yearly"]["Close"]
    period = prices.columns[prices.loc["AAPL"].notna()][-1]
    assert prices.loc["AAPL", period] == pytest.approx(close.loc[period, "AAPL"])
    assert models_module._latest_price("AAPL") == pytest.approx(
        models_module._historical_data["daily"]["Close"]["AAPL"].dropna().iloc[-1]
    )


def test_synthetic_credit_rating_without_interest_expense(models_module, monkeypatch):
    import copy  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    table = pd.DataFrame(
        {
            "Firm Type": "Large",
            "Lower": [-10.0, 1.0, 5.0],
            "Upper": [0.999, 4.999, 100000.0],
            "Rating": ["D", "BBB", "AAA"],
            "Default Spread": [0.19, 0.011, 0.004],
        }
    )
    monkeypatch.setattr(damodaran_model, "get_synthetic_rating_table", lambda: table)

    models = copy.copy(models_module)
    income = models_module._income_statement.copy()
    period = income.columns[-1]
    # No interest expense with a positive EBIT is an infinite coverage (Damodaran): the
    # highest rating, whether the interest expense is zero or not reported, and also next to
    # debt whose interest the statements do not report separately.
    income.loc[("AAPL", "Interest Expense"), period] = 0.0
    income.loc[("MSFT", "Interest Expense"), period] = np.nan
    assert (
        models_module._balance_sheet_statement.loc[("AAPL", "Total Debt"), period] > 0
    )
    models._income_statement = income

    rating = models.get_synthetic_credit_rating(firm_type="large")
    assert rating.loc[("AAPL", "Rating"), period] == "AAA"
    assert rating.loc[("MSFT", "Rating"), period] == "AAA"
    assert rating.loc[("AAPL", "Default Spread"), period] == pytest.approx(0.004)
    # The infinite ratio itself shows as NaN.
    assert pd.isna(rating.loc[("AAPL", "Interest Coverage Ratio"), period])

    # Without interest but with an operating loss there is nothing the coverage says about a
    # rating, and without an EBIT there is no ratio: no rating rather than the best one.
    income.loc[("AAPL", "Operating Income"), period] = -1e9
    income.loc[("MSFT", "Operating Income"), period] = np.nan
    rating = models.get_synthetic_credit_rating(firm_type="large")
    assert period not in rating.columns or (
        pd.isna(rating.loc[("AAPL", "Rating"), period])
        and pd.isna(rating.loc[("MSFT", "Rating"), period])
    )


def test_valuations_default_to_the_free_cash_flow_to_firm():
    import numpy as np  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    from financetoolkit.models.valuation import intrinsic_model  # noqa: PLC0415

    items = growing_company()
    # A use of cash of 5 for working capital: an increase in net working capital.
    items["Change in Working Capital"] = {"A": growing(-5)}
    models = synthetic_models(items)
    g = GROWTH ** np.arange(QUARTERS)
    last_year = g[-4:].sum()
    # NOPAT (Operating Income 50 taxed at 8 / 40) + D&A 10 - capex 10 - ΔNWC 5, before
    # the interest that the reported Free Cash Flow of 20 is after.
    fcff = (50 * 0.8 + 10 - 10 - 5) * last_year

    reverse = models.get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09
    )
    assert reverse.loc["A", "Cash Flow"] == pytest.approx(fcff)

    simulated = models.get_monte_carlo_intrinsic_valuation(
        growth_rate=0.05,
        growth_rate_volatility=0,
        perpetual_growth_rate=0.02,
        perpetual_growth_rate_volatility=0,
        weighted_average_cost_of_capital=0.09,
        weighted_average_cost_of_capital_volatility=0,
        simulations=10,
    )
    expected = float(
        intrinsic_model.get_intrinsic_value(
            fcff,
            0.05,
            0.02,
            0.09,
            80 * g[-1],
            180 * g[-1],
            10,
            5,
            short_term_investments=20 * g[-1],
        )
        .loc["Intrinsic Value"]
        .iloc[0]
    )
    assert simulated.loc["A", "Mean"] == pytest.approx(expected)

    # Data errors give an empty result, which an unknown cash flow type is as well.
    assert models.get_reverse_discounted_cash_flow(cash_flow_type="Net Income").empty


def test_short_quarterly_scores_warn_how_many_quarters_they_need(monkeypatch):
    from financetoolkit.models import models_controller  # noqa: PLC0415

    items = {
        row: {ticker: values[:6] for ticker, values in tickers.items()}
        for row, tickers in growing_company().items()
    }
    models = synthetic_models(items)
    warnings = []
    monkeypatch.setattr(
        models_controller.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )

    for method, quarters in (
        ("get_dechow_f_score", 9),
        ("get_montier_c_score", 8),
        ("get_mohanram_g_score", 16),
    ):
        warnings.clear()
        assert getattr(models, method)().empty
        assert len(warnings) == 1
        assert f"at least {quarters} quarters" in warnings[0]
        assert "start_date" in warnings[0]

    # With enough quarters there is nothing to warn about.
    warnings.clear()
    synthetic_models(growing_company()).get_mohanram_g_score()
    assert warnings == []


def test_quarterly_valuations_skip_trailing_sums_with_a_missing_quarter():
    import numpy as np  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    g = GROWTH ** np.arange(QUARTERS)

    # The latest quarter but two is missing: the trailing sums that include it are not
    # stretched over five quarters, so the latest complete one is that up to quarter 16.
    items = growing_company()
    items["Free Cash Flow"]["A"][17] = np.nan
    reverse = synthetic_models(items).get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09, cash_flow_type="Free Cash Flow"
    )
    assert reverse.loc["A", "Cash Flow"] == pytest.approx(20 * g[13:17].sum())

    # A quarter missing in between: the years run from the first to the latest trailing
    # sum on the calendar (four), not over the number of sums that remain.
    items = growing_company()
    items["Free Cash Flow"]["A"][8] = np.nan
    reverse = synthetic_models(items).get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09, cash_flow_type="Free Cash Flow"
    )
    assert reverse.loc["A", "Cash Flow"] == pytest.approx(20 * g[-4:].sum())
    assert reverse.loc["A", "Historical Growth Rate"] == pytest.approx(GROWTH**4 - 1)
    # The period names the first and latest trailing sum the growth is measured over.
    assert reverse.loc["A", "Historical Growth Period"] == "2019Q4-2023Q4"

    # The margins a year apart are taken at calendar positions counted back from the
    # latest quarter; the year that includes the missing revenue is left out instead of
    # shifting the steps onto overlapping windows.
    items = growing_company()
    margins = 0.1 + 0.01 * np.arange(QUARTERS)
    items["Operating Income"]["A"] = list(np.array(items["Revenue"]["A"]) * margins)
    items["Revenue"]["A"][9] = np.nan
    epv = synthetic_models(items).get_earnings_power_value(
        weighted_average_cost_of_capital=0.1
    )
    revenue = 250 * g
    operating_income = revenue * margins

    def trailing_margin(end):
        window = slice(end - 3, end + 1)
        return operating_income[window].sum() / revenue[window].sum()

    expected = np.mean([trailing_margin(end) for end in (3, 7, 15, 19)])
    assert epv.loc["A", "Average Operating Margin"] == pytest.approx(expected)


def test_magic_formula_on_a_short_quarterly_window(monkeypatch):
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models import models_controller  # noqa: PLC0415

    warnings = []
    monkeypatch.setattr(
        models_controller.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )

    def models_with(quarters):
        items = {
            row: {ticker: values[:quarters] for ticker, values in tickers.items()}
            for row, tickers in growing_company().items()
        }
        models = synthetic_models(items)
        models._historical_data["quarterly"] = pd.DataFrame(
            {("Close", "A"): [100.0] * quarters},
            index=models._balance_sheet_statement.columns,
        )
        # Daily prices from before the first quarter end, which the market values take.
        models._historical_data["daily"] = pd.DataFrame(
            {("Close", "A"): 100.0},
            index=pd.period_range(
                models._balance_sheet_statement.columns[0].start_time,
                models._balance_sheet_statement.columns[-1].end_time,
                freq="D",
            ),
        )
        return models

    # Three quarters hold no trailing twelve months: an empty frame and a warning.
    result = models_with(3).get_magic_formula()
    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert len(warnings) == 1
    assert "at least 4 quarters" in warnings[0]

    # From the fourth quarter on, a frame with a rank per period and no warning.
    warnings.clear()
    result = models_with(6).get_magic_formula()
    assert list(result.columns.astype(str)) == ["2019Q4", "2020Q1", "2020Q2"]
    assert result.loc[("A", "Magic Formula Rank")].notna().all()
    assert warnings == []


def _fiscal_september_models(with_lookback):
    """
    Yearly statements of 2021 to 2023 of a company whose fiscal year ends in September, with
    daily prices from 1 December 2021 (a close of 200) and, with_lookback, the daily data of a
    year before (a close of 150 up to the start date).
    """
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models.helpers import (  # noqa: PLC0415
        determine_within_historical_data,
    )

    models = synthetic_models({"Total Assets": {"A": [1000.0] * 3}}, quarterly=False)
    statement = models._balance_sheet_statement.set_axis(
        pd.period_range("2021", periods=3, freq="Y"), axis=1
    )
    models._balance_sheet_statement = statement
    models._income_statement = statement
    models._cash_flow_statement = statement
    models._start_date = "2021-12-01"
    models._period_end_dates_source = pd.DataFrame(
        {
            column: [pd.Timestamp(f"{column.year}-09-24")]
            for column in models._balance_sheet_statement.columns
        },
        index=["A"],
    )
    days = pd.period_range("2020-12-01", "2023-12-31", freq="D")
    close = pd.Series(
        np.where(days < pd.Period("2021-12-01", "D"), 150.0, 200.0), index=days
    )
    # Returns of the benchmark alternate, and the ticker's are twice the benchmark's before the
    # start date and the same after it, which sets the beta apart.
    benchmark = pd.Series(
        np.where(np.arange(len(days)) % 2 == 0, 0.01, -0.01), index=days
    )
    ticker = benchmark * np.where(days < pd.Period("2021-12-01", "D"), 2.0, 1.0)
    lookback = pd.DataFrame(
        {
            ("Close", "A"): close,
            ("Return", "A"): ticker,
            ("Return", "Benchmark"): benchmark,
        }
    )
    daily = lookback.loc["2021-12-01":]
    models._benchmark_name = "Benchmark"
    models._historical_data = {
        "daily": daily,
        "yearly": pd.DataFrame(
            {("Close", "A"): [200.0, 200.0, 200.0]},
            index=models._balance_sheet_statement.columns,
        ),
    }
    if with_lookback:
        models._historical_data["lookback"] = lookback
    models._within_historical_data = {
        "yearly": determine_within_historical_data("yearly", daily)
    }
    return models


def test_the_first_period_is_valued_at_its_own_fiscal_year_end(monkeypatch):
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models import models_controller  # noqa: PLC0415

    warnings = []
    monkeypatch.setattr(
        models_controller.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )

    # Fiscal 2021 ends on 24 September 2021, before the daily prices start: its close comes
    # from the year before the start date, not the 200 of 31 December 2021.
    prices = _fiscal_september_models(with_lookback=True)._period_prices()
    assert prices.loc["A"].tolist() == [150.0, 200.0, 200.0]
    assert warnings == []

    # Without that data the column is left empty, with a warning naming it.
    prices = _fiscal_september_models(with_lookback=False)._period_prices()
    assert pd.isna(prices.loc["A", pd.Period("2021", "Y")])
    assert prices.loc["A"].iloc[1:].tolist() == [200.0, 200.0]
    assert len(warnings) == 1
    assert "A's 2021" in warnings[0]


def test_unpriced_periods_before_the_start_date_are_not_warned_about(monkeypatch):
    import pandas as pd  # noqa: PLC0415

    from financetoolkit.models import models_controller  # noqa: PLC0415

    warnings = []
    monkeypatch.setattr(
        models_controller.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )

    # Fiscal 2021 has no price, but with a start date in 2022 it is cut from every answer,
    # so it is not worth a warning.
    models = _fiscal_september_models(with_lookback=False)
    models._start_date = "2022-06-01"
    prices = models._period_prices()
    assert pd.isna(prices.loc["A", pd.Period("2021", "Y")])
    assert warnings == []


def test_the_first_period_has_a_beta_of_its_full_year():
    import pytest  # noqa: PLC0415

    # 2021 is covered from January on: before the start date the ticker moves twice as much
    # as the benchmark, after it as much, so the beta of the year lies between 1 and 2.
    beta = _fiscal_september_models(with_lookback=True)._beta_per_period(
        "2021", "2023", None
    )
    assert 1.5 < beta.loc["2021", "A"] < 2.0
    assert beta.loc["2022", "A"] == pytest.approx(1.0)

    # Without the data of the year before, the beta of 2021 rests on December alone.
    beta = _fiscal_september_models(with_lookback=False)._beta_per_period(
        "2021", "2023", None
    )
    assert beta.loc["2021", "A"] == pytest.approx(1.0)


def test_monte_carlo_valuation_without_a_share_price(models_module, monkeypatch):
    import pandas as pd  # noqa: PLC0415

    ticker = models_module._tickers[0]
    latest_price = models_module._latest_price
    monkeypatch.setattr(
        models_module,
        "_latest_price",
        lambda symbol: float("nan") if symbol == ticker else latest_price(symbol),
    )

    valuation = models_module.get_monte_carlo_intrinsic_valuation(
        growth_rate=0.08, weighted_average_cost_of_capital=0.09, simulations=200
    )

    assert pd.isna(valuation.loc[ticker, "Probability Undervalued"])
    assert valuation.drop(index=ticker)["Probability Undervalued"].notna().all()


def test_z_scores_describe_the_periods_shown(models_module, monkeypatch):
    from financetoolkit.utilities.statistics_model import (  # noqa: PLC0415
        calculate_standardization,
    )

    periods = models_module.get_dupont_analysis().columns
    monkeypatch.setattr(models_module, "_start_date", str(periods[2]))

    shown = models_module.get_dupont_analysis()
    standardized = models_module.get_dupont_analysis(standardize=True)

    assert standardized.columns[0] == periods[2]
    pd.testing.assert_frame_equal(
        standardized, calculate_standardization(shown, rounding=4, axis="columns")
    )


def test_cost_of_equity_uses_the_country_premium_of_each_company(test_toolkit):
    import numpy as np
    import pandas as pd

    def cost_of_equity(models, **kwargs):
        return models.get_weighted_average_cost_of_capital(rounding=None, **kwargs).xs(
            "Cost of Equity", level=1
        )

    historical = cost_of_equity(test_toolkit.models)

    models = test_toolkit.models
    models._country_risk_premiums_source = pd.Series({"AAPL": 0.05, "MSFT": np.nan})
    mixed = cost_of_equity(models)

    # AAPL takes its country's premium, MSFT (no premium known) the historical one.
    pd.testing.assert_series_equal(
        mixed.loc["AAPL"],
        cost_of_equity(test_toolkit.models, market_risk_premium=0.05).loc["AAPL"],
    )
    pd.testing.assert_series_equal(mixed.loc["MSFT"], historical.loc["MSFT"])


def test_wacc_names_the_periods_without_a_reported_interest_expense(
    models_module, monkeypatch, caplog
):
    models_module.get_weighted_average_cost_of_capital()
    assert "No interest expense is reported" not in caplog.text

    income = models_module._income_statement.copy()
    income.loc[("AAPL", "Interest Expense"), income.columns[-2:]] = [0, float("nan")]
    monkeypatch.setattr(models_module, "_income_statement", income)
    wacc = models_module.get_weighted_average_cost_of_capital()

    first, last = income.columns[-2:]
    assert f"the debt of AAPL in {first}, {last}, so" in caplog.text
    # A period only the balance sheet has, and a window that is not full, are no missing interest.
    caplog.clear()
    monkeypatch.setattr(
        models_module, "_income_statement", income.drop(columns=[first, last])
    )
    models_module.get_weighted_average_cost_of_capital(trailing=2)
    assert "No interest expense is reported" not in caplog.text
    monkeypatch.setattr(models_module, "_income_statement", income)
    assert (
        wacc.loc[("AAPL", "Weighted Average Cost of Capital"), [first, last]]
        .isna()
        .all()
    )


def test_country_premiums_need_no_key(test_toolkit, monkeypatch):
    from financetoolkit.economics.sources import damodaran_model

    table = pd.DataFrame(
        {"Total Equity Risk Premium": [0.0446, 0.0487, 0.0423]},
        index=pd.Index(["United States", "Korea", "Guernsey"], name="Country"),
    )
    # Yahoo Finance gives the name of the country, and none for a fund.
    profile = pd.DataFrame(
        {"AAPL": ["United States"], "MSFT": ["South Korea"]}, index=["Country"]
    )
    asked = []

    def get_market_risk_premium(api_key, overwrite):
        asked.append((api_key, overwrite))
        return table

    monkeypatch.setattr(
        damodaran_model, "get_market_risk_premium", get_market_risk_premium
    )
    monkeypatch.setattr(test_toolkit, "_market_risk_premium", pd.DataFrame())
    monkeypatch.setattr(test_toolkit, "get_profile", lambda: profile)

    premiums = test_toolkit._get_country_risk_premiums()
    assert premiums.to_dict() == {"AAPL": 0.0446, "MSFT": 0.0487}

    for country in ("Guernsey", "Puerto Rico"):
        profile["MSFT"] = country
        premium = {"Guernsey": 0.0423, "Puerto Rico": 0.0446}[country]
        assert test_toolkit._get_country_risk_premiums()["MSFT"] == premium
    profile["MSFT"] = None
    assert test_toolkit._get_country_risk_premiums().isna().tolist() == [
        False,
        True,
    ]
    assert asked == [(None, False)]


def test_country_premiums_follow_the_premium_table_names(
    test_toolkit, monkeypatch, caplog
):
    table = pd.DataFrame(
        {"Total Equity Risk Premium": [0.0433, 0.0487, 0.0584, 0.0499]},
        index=pd.Index(
            ["United States", "Korea", "Cayman Islands", "South Korea"], name="Country"
        ),
    )
    profile = pd.DataFrame({"AAPL": ["US"], "MSFT": ["KY"]}, index=["Country"])

    def get_profile():
        # The real profile marks and, with remove_invalid_tickers, drops invalid tickers.
        test_toolkit._invalid_tickers = ["MSFT"]
        test_toolkit._tickers = ["AAPL"]
        return profile

    tickers = list(test_toolkit._tickers)
    monkeypatch.setattr(test_toolkit, "_api_key", "key")
    monkeypatch.setattr(test_toolkit, "get_market_risk_premium", lambda: table)
    monkeypatch.setattr(test_toolkit, "get_profile", get_profile)

    premiums = test_toolkit._get_country_risk_premiums()

    assert premiums.to_dict() == {"AAPL": 0.0433, "MSFT": 0.0584}
    # The tickers stay; the invalid tickers the profile found stay recorded for get_profile.
    assert test_toolkit._tickers == tickers
    assert test_toolkit._invalid_tickers == ["MSFT"]

    # A country the table does not cover is named in a warning.
    profile.loc["Country", "MSFT"] = "VG"
    premiums = test_toolkit._get_country_risk_premiums()

    assert premiums.isna().to_dict() == {"AAPL": False, "MSFT": True}
    assert "VG" in caplog.text


def test_get_quality_score_needs_three_tickers(models_module, caplog):
    # The offline dataset holds two tickers, which cannot be ranked into z-scores.
    assert models_module.get_quality_score().empty
    assert "at least three tickers" in caplog.text


def test_get_h_model_values_every_period(models_module):
    h_model = models_module.get_h_model(
        rate_of_return=0.10, high_growth_rate=0.12, stable_growth_rate=0.03
    )
    dividends = models_module._annual_dividends_per_share().loc[h_model.index]

    expected = dividends * 1.03 / 0.07 + dividends * 5 * 0.09 / 0.07
    pd.testing.assert_frame_equal(
        h_model, expected.round(4)[h_model.columns], check_names=False
    )


def test_three_stage_model_adds_a_transition_phase(models_module):
    two_stage = models_module.get_two_stage_dividend_discount_model(
        rate_of_return=0.10, high_growth_rate=0.12, stable_growth_rate=0.03
    )
    three_stage = models_module.get_two_stage_dividend_discount_model(
        rate_of_return=0.10,
        high_growth_rate=0.12,
        stable_growth_rate=0.03,
        transition_periods=4,
    )

    # A slower decline to the stable rate keeps the growth higher for longer.
    assert (
        three_stage.xs("Intrinsic Value", level=1).iloc[:, 0]
        > two_stage.xs("Intrinsic Value", level=1).iloc[:, 0]
    ).all()


def test_get_justified_multiples(models_module):
    multiples = models_module.get_justified_multiples(
        rate_of_return=0.10, growth_rate=0.04
    )
    payout = multiples.xs("Payout Ratio", level=1)
    return_on_equity = multiples.xs("Return on Equity", level=1)

    pd.testing.assert_frame_equal(
        multiples.xs("Justified Leading P/E", level=1),
        (payout / 0.06).round(4),
        check_names=False,
        atol=1e-2,
    )
    pd.testing.assert_frame_equal(
        multiples.xs("Justified P/B", level=1),
        ((return_on_equity - 0.04) / 0.06).round(4),
        check_names=False,
        atol=1e-3,
    )
    exact = models_module.get_justified_multiples(
        rate_of_return=0.10, growth_rate=0.04, rounding=15
    )
    pd.testing.assert_frame_equal(
        exact.xs("Justified P/S", level=1),
        exact.xs("Net Profit Margin", level=1)
        * exact.xs("Payout Ratio", level=1)
        * 1.04
        / 0.06,
        check_names=False,
    )
    income = models_module._income_statement.loc["AAPL"]
    assert exact.loc[("AAPL", "Net Profit Margin"), "2022"] == pytest.approx(
        income.loc["Net Income", "2022"] / income.loc["Revenue", "2022"]
    )


def test_historical_intrinsic_valuation_ends_at_the_single_valuation(models_module):
    single = models_module.get_intrinsic_valuation(
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        weighted_average_cost_of_capital=0.10,
    ).xs("Intrinsic Value", level=1)
    historical = models_module.get_intrinsic_valuation(
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        weighted_average_cost_of_capital=0.10,
        historical=True,
    )

    assert not historical.empty
    for ticker in historical.index:
        last_period = historical.loc[ticker].dropna().index[-1]
        if last_period == historical.columns[-1]:
            assert historical.loc[ticker, last_period] == single.loc[ticker].iloc[0]


def test_get_return_decomposition(recorder, models_module):
    recorder.capture(models_module.get_return_decomposition())
    recorder.capture(models_module.get_return_decomposition(logarithmic=True))


def test_default_growth_uses_no_later_periods(models_module):
    import pandas as pd
    import pytest

    growth = models_module._operating_growth()
    components = models_module.get_free_cash_flow_to_firm(rounding=15)
    reinvestment = (
        components.xs("Net Operating Profit After Taxes", level=1)
        - components.xs("Free Cash Flow to Firm", level=1)
    ).loc["AAPL"]
    invested_capital = (
        models_module._rows(
            models_module._balance_sheet_statement, "Total Shareholder Equity"
        )
        + models_module._rows(models_module._balance_sheet_statement, "Total Debt")
    ).loc["AAPL"]

    # Each period's growth only uses the reinvestment and capital up to that period.
    period = growth.columns[2]
    up_to = reinvestment.loc[:period].dropna()
    expected = (
        up_to.sum()
        / len(up_to)
        / invested_capital.reindex(reinvestment.index).loc[:period].mean()
    )
    assert growth.loc["AAPL", period] == pytest.approx(expected)

    # The stable growth stays within 0 and the long-run rate.
    stable = models_module._stable_growth(
        pd.DataFrame([[-0.1, 0.01, 0.2, float("nan")]], index=["AAPL"])
    ).loc["AAPL"]
    assert stable.tolist()[:4] == pytest.approx([0, 0.01, 0.025, 0.025])


def _models_without_benchmark():
    from financetoolkit import Toolkit  # noqa: PLC0415

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=pd.read_pickle("tests/datasets/historical_dataset.pickle").drop(
            columns="Benchmark", level=1
        ),
        balance=pd.read_pickle("tests/datasets/balance_dataset.pickle"),
        income=pd.read_pickle("tests/datasets/income_dataset.pickle"),
        cash=pd.read_pickle("tests/datasets/cash_dataset.pickle"),
        benchmark_ticker=None,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")
    return toolkit.models


def test_the_wacc_without_a_benchmark_is_reported_like_the_models_using_it(caplog):
    models = _models_without_benchmark()

    for metric in (
        models.get_weighted_average_cost_of_capital,
        models.get_economic_value_added,
        models.get_present_value_of_growth_opportunities,
    ):
        caplog.clear()
        assert metric().empty
        assert (
            f"benchmark_ticker in the Toolkit class to calculate {metric.__name__}"
            in (caplog.text)
        )


def test_the_wacc_keeps_no_results_between_calls(models_module):
    plain = models_module.get_weighted_average_cost_of_capital()

    models_module.get_weighted_average_cost_of_capital(growth=True, standardize=True)

    pd.testing.assert_frame_equal(
        models_module.get_weighted_average_cost_of_capital(), plain
    )
    assert not hasattr(models_module, "_weighted_average_cost_of_capital_growth")


def test_distress_scores_sum_a_year_of_quarters_by_default(models_module, monkeypatch):
    import pandas as pd

    _use_quarterly_statements(models_module, monkeypatch)

    # The scores were estimated on yearly statements, so quarterly data is a trailing year.
    for method in [
        models_module.get_altman_z_score,
        models_module.get_taffler_z_score,
        models_module.get_ohlson_o_score,
        models_module.get_springate_score,
    ]:
        pd.testing.assert_frame_equal(method(), method(trailing=4))


def test_get_campbell_hilscher_szilagyi_score(recorder, models_module, monkeypatch):
    # The S&P 500 offline: the benchmark of the pickled prices as both its price and its
    # total return index, and a total market value of 30 trillion on the last day.
    benchmark = models_module._historical_data["daily"]["Adj Close"]["Benchmark"]
    benchmark.index = benchmark.index.to_timestamp()

    def sp500(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:  # noqa: ARG001
        index_data = pd.DataFrame(
            {"Price Index": benchmark, "Total Return Index": benchmark}
        )
        return index_data, pd.Series({benchmark.index[-1]: 3e13})

    monkeypatch.setattr(models_module, "_sp500_function", sp500)
    recorder.capture(models_module.get_campbell_hilscher_szilagyi_score())
    recorder.capture(models_module.get_campbell_hilscher_szilagyi_score(rounding=2))

    # Without the S&P 500, the relative size and the probability are NaN.
    monkeypatch.setattr(models_module, "_sp500_function", None)
    result = models_module.get_campbell_hilscher_szilagyi_score()
    assert result.xs("Failure Probability", level=1).isna().all().all()


def test_basket_models_leave_the_tickers_as_they_are(
    models_module, basket_toolkit, caplog
):
    basket_models = basket_toolkit.models

    # The Total is a company of its own in the scores built on its statements...
    piotroski = basket_models.get_piotroski_score()
    assert "Total" in piotroski.index.get_level_values(0)
    pd.testing.assert_frame_equal(
        piotroski.drop(index="Total", level=0), models_module.get_piotroski_score()
    )
    # ...but no peer of its own tickers in the scores that rank them against each other.
    magic_formula = basket_models.get_magic_formula()
    assert "Total" not in magic_formula.index.get_level_values(0)
    pd.testing.assert_frame_equal(magic_formula, models_module.get_magic_formula())
    assert basket_models.get_quality_score().empty
    assert "while 2 were given" in caplog.text

    # A value per share needs shares, which the Total has none of.
    intrinsic_valuation = basket_models.get_intrinsic_valuation()
    assert "Total" not in intrinsic_valuation.index.get_level_values(0)
    pd.testing.assert_frame_equal(
        intrinsic_valuation, models_module.get_intrinsic_valuation()
    )


def _fiscal_year_ends(models_module):
    """Apple's fiscal years end on 30 September and Microsoft's on 30 June."""
    columns = models_module._balance_sheet_statement.columns
    return pd.DataFrame(
        {
            period: [
                pd.Timestamp(f"{period.year}-09-30"),
                pd.Timestamp(f"{period.year}-06-30"),
            ]
            for period in columns
        },
        index=["AAPL", "MSFT"],
    )


def _daily(models_module, column, data=None):
    """A daily column of the historical data with a DatetimeIndex."""
    # Not `data or ...`: the risk free rate data is a LazyDict, empty (so falsy) until a
    # calculation first asks for a period.
    daily = (models_module._historical_data if data is None else data)["daily"][
        column
    ].copy()
    daily.index = daily.index.to_timestamp()
    return daily


def test_market_values_use_the_close_at_the_fiscal_period_end(
    models_module, monkeypatch
):
    dates = _fiscal_year_ends(models_module)
    monkeypatch.setattr(models_module, "_period_end_dates", dates)
    close = _daily(models_module, "Close")
    shares = models_module._income_statement.xs(
        "Weighted Average Shares Diluted", level=1
    )
    periods = [pd.Period("2021", freq="Y"), pd.Period("2022", freq="Y")]

    prices = models_module._period_prices()
    for ticker in ["AAPL", "MSFT"]:
        for period in periods:
            expected = close[ticker].loc[: dates.loc[ticker, period]].dropna().iloc[-1]
            assert prices.loc[ticker, period] == pytest.approx(expected)
    # The close of the last trading day of Apple's fiscal year 2021, not of December 2021.
    assert prices.loc["AAPL", periods[0]] == pytest.approx(141.5)
    assert prices.loc["MSFT", periods[0]] == pytest.approx(270.9)

    market_cap = prices * shares
    altman = models_module.get_altman_z_score(rounding=10)
    tobin = models_module.get_tobins_q_ratio(rounding=10)
    breakdown = models_module.get_enterprise_value_breakdown(rounding=10)
    wacc = models_module.get_weighted_average_cost_of_capital(rounding=10)
    mva = models_module.get_market_value_added(rounding=10)
    merton = models_module.get_merton_distance_to_default(rounding=10)
    multiples = models_module.get_justified_multiples(
        rate_of_return=0.1, growth_rate=0.02, rounding=10
    )
    total_liabilities = models_module._balance_sheet_statement.xs(
        "Total Liabilities", level=1
    )
    equity = models_module._balance_sheet_statement.xs(
        "Total Shareholder Equity", level=1
    )
    for ticker in ["AAPL", "MSFT"]:
        for period in periods:
            cap = market_cap.loc[ticker, period]
            assert altman.loc[
                (ticker, "Market Value to Total Liabilities"), period
            ] == pytest.approx(cap / total_liabilities.loc[ticker, period])
            assert tobin.loc[(ticker, "Market Value of Equity"), period] == (
                pytest.approx(cap)
            )
            assert breakdown.loc[(ticker, "Market Capitalization"), period] == (
                pytest.approx(cap)
            )
            assert wacc.loc[(ticker, "Market Value Equity"), period] == (
                pytest.approx(cap)
            )
            assert mva.loc[(ticker, "Market Value of Equity"), period] == (
                pytest.approx(cap)
            )
            assert merton.loc[(ticker, "Equity Value"), period] == pytest.approx(cap)
            assert multiples.loc[
                (ticker, "Price-to-Book Ratio"), period
            ] == pytest.approx(
                prices.loc[ticker, period]
                / (equity.loc[ticker, period] / shares.loc[ticker, period])
            )


def test_merton_measures_volatility_and_rates_at_the_fiscal_period_end(
    models_module, monkeypatch
):
    dates = _fiscal_year_ends(models_module)
    monkeypatch.setattr(models_module, "_period_end_dates", dates)
    returns = _daily(models_module, "Return")
    volatility = returns.rolling(252, min_periods=60).std() * 252**0.5
    risk_free = _daily(models_module, "Adj Close", models_module._risk_free_rate_data)

    merton = models_module.get_merton_distance_to_default(rounding=10)
    period = pd.Period("2021", freq="Y")
    for ticker in ["AAPL", "MSFT"]:
        date = dates.loc[ticker, period]
        assert merton.loc[(ticker, "Equity Volatility"), period] == pytest.approx(
            volatility[ticker].loc[:date].dropna().iloc[-1]
        )
    # The model is solved with the rate of the fiscal period end, converted from its
    # semi-annual quote to continuous compounding: the same inputs give the same distance to
    # default.
    from financetoolkit.options.options_model import (  # noqa: PLC0415
        get_continuously_compounded_rate,
    )

    date = dates.loc["AAPL", period]
    balance = models_module._balance_sheet_statement
    expected = credit_model.get_merton_model(
        equity_value=float(merton.loc[("AAPL", "Equity Value"), period]),
        equity_volatility=float(merton.loc[("AAPL", "Equity Volatility"), period]),
        default_point=float(
            balance.loc[("AAPL", "Short Term Debt"), period]
            + 0.5 * balance.loc[("AAPL", "Long Term Debt"), period]
        ),
        risk_free_rate=get_continuously_compounded_rate(
            float(risk_free.loc[:date].dropna().iloc[-1])
        ),
    )
    assert merton.loc[("AAPL", "Distance to Default"), period] == pytest.approx(
        expected["Distance to Default"]
    )


def test_present_value_of_growth_opportunities_uses_the_fiscal_period_end(
    models_module, monkeypatch
):
    period = pd.Period("2021", freq="Y")
    label = models_module.get_present_value_of_growth_opportunities(rounding=10)
    label_prices = models_module._period_prices()

    dates = _fiscal_year_ends(models_module)
    monkeypatch.setattr(models_module, "_period_end_dates", dates)
    fiscal = models_module.get_present_value_of_growth_opportunities(rounding=10)
    fiscal_prices = models_module._period_prices()

    # The no-growth value is the same; only the price is taken on another day.
    for ticker in ["AAPL", "MSFT"]:
        assert fiscal.loc[period, ticker] - label.loc[period, ticker] == (
            pytest.approx(
                fiscal_prices.loc[ticker, period] - label_prices.loc[ticker, period]
            )
        )

    # Daily, the fiscal year's earnings apply from the day after it ends, not from January.
    no_growth = fiscal_prices.loc["AAPL", period] - fiscal.loc[period, "AAPL"]
    daily = models_module.get_present_value_of_growth_opportunities(
        calculate_daily=True, rounding=10
    )
    close = models_module._historical_data["daily"]["Close"]["AAPL"]
    after = pd.Period("2021-10-01", freq="D")
    before = pd.Period("2021-09-29", freq="D")
    previous_no_growth = (
        fiscal_prices.loc["AAPL", period - 1] - fiscal.loc[period - 1, "AAPL"]
    )
    assert daily.loc[after, "AAPL"] == pytest.approx(close.loc[after] - no_growth)
    assert daily.loc[before, "AAPL"] == pytest.approx(
        close.loc[before] - previous_no_growth
    )


def test_return_decomposition_takes_the_dividends_of_the_fiscal_period(
    models_module, monkeypatch
):
    dates = _fiscal_year_ends(models_module)
    monkeypatch.setattr(models_module, "_period_end_dates", dates)
    dividends = _daily(models_module, "Dividends")
    prices = models_module._period_prices()

    decomposition = models_module.get_return_decomposition(rounding=10)
    period = pd.Period("2022", freq="Y")
    for ticker in ["AAPL", "MSFT"]:
        begin, end = dates.loc[ticker, period - 1], dates.loc[ticker, period]
        paid = dividends[ticker].loc[begin:end].drop(begin, errors="ignore").sum()
        assert decomposition.loc[(ticker, "Dividend Return"), period] == (
            pytest.approx(paid / prices.loc[ticker, period - 1])
        )
        assert decomposition.loc[(ticker, "Price Return"), period] == (
            pytest.approx(
                prices.loc[ticker, period] / prices.loc[ticker, period - 1] - 1
            )
        )


def test_return_on_equity_excludes_minority_interests(models_module, monkeypatch):
    import copy  # noqa: PLC0415

    models = copy.copy(models_module)
    balance = models_module._balance_sheet_statement.copy()
    # A minority interest makes the Total Equity larger than the shareholders' equity.
    for ticker in ["AAPL", "MSFT"]:
        balance.loc[(ticker, "Total Equity")] = (
            balance.loc[(ticker, "Total Shareholder Equity")] + 1e10
        )
    models._balance_sheet_statement = balance

    equity = balance.xs("Total Shareholder Equity", level=1)
    assets = balance.xs("Total Assets", level=1)
    net_income = models_module._income_statement.xs("Net Income", level=1)
    period = pd.Period("2022", freq="Y")
    average_equity = (equity[period] + equity[period - 1]) / 2
    average_assets = (assets[period] + assets[period - 1]) / 2

    dupont = models.get_dupont_analysis(rounding=10)
    extended = models.get_dupont_analysis(method="extended", rounding=10)
    for ticker in ["AAPL", "MSFT"]:
        for analysis in (dupont, extended):
            assert analysis.loc[(ticker, "Equity Multiplier"), period] == (
                pytest.approx(average_assets[ticker] / average_equity[ticker])
            )
            assert analysis.loc[(ticker, "Return on Equity"), period] == (
                pytest.approx(net_income.loc[ticker, period] / average_equity[ticker])
            )

    return_on_equity, _ = models._return_on_equity_and_payout(None)
    assert return_on_equity.loc["AAPL", period] == pytest.approx(
        net_income.loc["AAPL", period] / equity.loc["AAPL", period - 1]
    )


def test_trailing_scores_use_the_balances_at_the_period_end(models_module):
    balance = models_module._balance_sheet_statement
    period = pd.Period("2022", freq="Y")

    def closing(item):
        return balance.loc[("AAPL", item), period]

    # With trailing=2 the flows cover two years, while the balances, the shares and the
    # market values stay those at the end of the period.
    altman = models_module.get_altman_z_score(trailing=2, rounding=10)
    assert altman.loc[("AAPL", "Working Capital to Total Assets"), period] == (
        pytest.approx(
            (closing("Total Current Assets") - closing("Total Current Liabilities"))
            / closing("Total Assets")
        )
    )
    market_cap = (
        models_module._period_prices()
        * models_module._income_statement.xs("Weighted Average Shares Diluted", level=1)
    ).loc["AAPL", period]
    assert altman.loc[("AAPL", "Market Value to Total Liabilities"), period] == (
        pytest.approx(market_cap / closing("Total Liabilities"))
    )

    for method, item, row in [
        (models_module.get_ohlson_o_score, "Total Liabilities to Total Assets", None),
        (models_module.get_zmijewski_score, None, None),
        (models_module.get_springate_score, None, None),
        (models_module.get_grover_score, None, None),
        (models_module.get_fulmer_h_score, None, None),
        (models_module.get_taffler_z_score, None, None),
    ]:
        trailing = method(trailing=2, rounding=10)
        single = method(rounding=10)
        if item:
            assert trailing.loc[("AAPL", item), period] == pytest.approx(
                closing("Total Liabilities") / closing("Total Assets")
            )
        # Every component without a flow is the same as without trailing.
        balance_only = [
            component
            for component in single.loc["AAPL"].index
            if component
            in (
                "Total Liabilities to Total Assets",
                "Working Capital to Total Assets",
                "Current Liabilities to Current Assets",
                "Current Assets to Total Liabilities",
                "Current Liabilities to Total Assets",
                "Current Ratio",
                "Debt to Assets",
            )
        ]
        for component in balance_only:
            assert trailing.loc[("AAPL", component), period] == pytest.approx(
                single.loc[("AAPL", component), period]
            )

    tobin = models_module.get_tobins_q_ratio(rounding=10)
    assert tobin.loc[("AAPL", "Total Assets"), period] == closing("Total Assets")
    assert tobin.loc[("AAPL", "Market Value of Equity"), period] == (
        pytest.approx(market_cap)
    )

    wacc = models_module.get_weighted_average_cost_of_capital(
        trailing=2, rounding=10, market_risk_premium=0.05
    )
    assert wacc.loc[("AAPL", "Market Value Debt"), period] == closing("Total Debt")
    assert wacc.loc[("AAPL", "Market Value Equity"), period] == pytest.approx(
        market_cap
    )


def test_free_cash_flow_to_firm_clips_the_tax_rate():
    import numpy as np  # noqa: PLC0415

    items = growing_company()
    items["Change in Working Capital"] = {"A": growing(-5)}
    # A tax benefit on a profit: the corporate tax rate is 0, not negative, so the NOPAT
    # does not exceed the operating income.
    items["Income Tax Expense"] = {"A": growing(-8)}
    models = synthetic_models(items)
    last_year = (GROWTH ** np.arange(QUARTERS))[-4:].sum()

    reverse = models.get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09
    )
    assert reverse.loc["A", "Cash Flow"] == pytest.approx(
        (50 + 10 - 10 - 5) * last_year
    )


def test_ohlson_size_is_deflated_by_the_gnp_price_level(models_module, monkeypatch):
    import numpy as np  # noqa: PLC0415

    from financetoolkit.models.distress import distress_controller  # noqa: PLC0415

    total_assets = models_module._balance_sheet_statement.xs("Total Assets", level=1)
    ohlson = models_module.get_ohlson_o_score(rounding=10)
    deflator = GNP_DEFLATOR["United States"]
    for year in ["2021", "2022"]:
        period = pd.Period(year, freq="Y")
        index = deflator[period] / deflator[pd.Period("1968", freq="Y")] * 100
        assert ohlson.loc[("AAPL", "Log of Total Assets"), period] == pytest.approx(
            np.log(total_assets.loc["AAPL", period] / index)
        )

    # A year the deflator is not published for yet uses the latest published year.
    columns = pd.PeriodIndex(["2025Q4", "2026Q1"], freq="Q")
    latest = models_module._gross_national_product_price_level(columns)
    assert latest.iloc[1] == latest.iloc[0]

    # Without the deflator, the size and the score are NaN rather than on another scale.
    warnings = []
    monkeypatch.setattr(
        distress_controller.bea_model,
        "get_gross_national_product_deflator",
        pd.DataFrame,
    )
    monkeypatch.setattr(
        distress_controller.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    missing = models_module.get_ohlson_o_score()
    assert missing.xs("Log of Total Assets", level=1).isna().all().all()
    assert missing.xs("Ohlson O-Score", level=1).isna().all().all()
    assert missing.xs("Total Liabilities to Total Assets", level=1).notna().any().any()
    assert any("GNP price deflator" in warning for warning in warnings)


def test_market_value_added_compares_values_at_the_same_date(models_module):
    balance = models_module._balance_sheet_statement
    mva = models_module.get_market_value_added(rounding=10)
    period = pd.Period("2022", freq="Y")

    for ticker in ["AAPL", "MSFT"]:
        invested_capital = (
            balance.loc[(ticker, "Total Equity"), period]
            + balance.loc[(ticker, "Total Debt"), period]
        )
        assert mva.loc[(ticker, "Invested Capital"), period] == pytest.approx(
            invested_capital
        )
        # The debt at its book value cancels out: market value of equity minus book equity.
        assert mva.loc[(ticker, "Market Value Added"), period] == pytest.approx(
            mva.loc[(ticker, "Market Value of Equity"), period]
            - balance.loc[(ticker, "Total Equity"), period]
        )

    averaged = models_module.get_market_value_added(trailing=2, rounding=10)
    assert averaged.loc[("AAPL", "Invested Capital"), period] == pytest.approx(
        (
            balance.loc[("AAPL", "Total Equity"), [period - 1, period]].sum()
            + balance.loc[("AAPL", "Total Debt"), [period - 1, period]].sum()
        )
        / 2
    )


def test_the_wacc_with_debt_but_no_interest_expense_is_unknown(models_module):
    import copy  # noqa: PLC0415

    models = copy.copy(models_module)
    income = models_module._income_statement.copy()
    period = income.columns[-2]
    # A zero interest expense next to debt is interest the statements do not report.
    income.loc[("AAPL", "Interest Expense"), period] = 0.0
    models._income_statement = income

    wacc = models.get_weighted_average_cost_of_capital()

    assert pd.isna(wacc.loc[("AAPL", "Cost of Debt"), period])
    assert pd.isna(wacc.loc[("AAPL", "Weighted Average Cost of Capital"), period])
    assert wacc.loc[("MSFT", "Weighted Average Cost of Capital"), period] > 0


def _models_with_estimates(test_toolkit):
    """A Models instance with yearly consensus EPS estimates for 2017-2026."""
    models = test_toolkit.models
    years = pd.period_range("2017", periods=10, freq="Y")
    models._analyst_estimates = pd.DataFrame(
        [
            [1 + 0.1 * year for year in range(10)],
            [12] * 10,
            [2 + 0.3 * year for year in range(10)],
            [12] * 5 + [3] + [12] * 4,
        ],
        index=pd.MultiIndex.from_tuples(
            [
                ("AAPL", "Estimated EPS Average"),
                ("AAPL", "Number of Analysts EPS"),
                ("MSFT", "Estimated EPS Average"),
                ("MSFT", "Number of Analysts EPS"),
            ]
        ),
        columns=years,
    )
    return models


def test_get_implied_cost_of_capital(recorder, test_toolkit):
    models = _models_with_estimates(test_toolkit)

    recorder.capture(models.get_implied_cost_of_capital())
    recorder.capture(models.get_implied_cost_of_capital(modified=False))
    recorder.capture(models.get_implied_cost_of_capital(min_analysts=5))


def test_implied_cost_of_capital_uses_the_next_two_years_and_the_period_end_close(
    test_toolkit,
):
    models = _models_with_estimates(test_toolkit)
    result = models.get_implied_cost_of_capital(rounding=None)
    peg = models.get_implied_cost_of_capital(modified=False, rounding=None)

    # 2020: EPS1 the 2021 estimate (1.4), EPS2 the 2022 estimate (1.5), the close on
    # 2020-12-31 and the dividends paid over 2020.
    daily = test_toolkit._get_module_historical_data("daily")
    price = daily["Close"]["AAPL"].loc["2020-12-31"]
    dividends = daily["Dividends"]["AAPL"].loc["2020-01-01":"2020-12-31"].sum()
    half_yield = dividends / (2 * price)
    expected = half_yield + np.sqrt(half_yield**2 + 0.1 / price)

    assert result.loc["AAPL", "2020"] == pytest.approx(expected, abs=1e-4)
    assert peg.loc["AAPL", "2020"] == pytest.approx(np.sqrt(0.1 / price), abs=1e-4)
    # 2023 has no price in the offline data; MSFT 2021 needs the 2022 estimate, which
    # three analysts cover.
    assert result.loc[:, "2023"].isna().all()
    restricted = models.get_implied_cost_of_capital(min_analysts=5)
    assert pd.isna(restricted.loc["MSFT", "2021"])
    assert pd.isna(restricted.loc["MSFT", "2020"])
    assert not pd.isna(restricted.loc["MSFT", "2022"])


def test_implied_cost_of_capital_without_estimates_is_empty(test_toolkit):
    models = test_toolkit.models
    models._analyst_estimates = pd.DataFrame()

    assert models.get_implied_cost_of_capital().empty


def test_get_nissim_penman_decomposition(recorder, models_module):
    recorder.capture(models_module.get_nissim_penman_decomposition())
    recorder.capture(models_module.get_nissim_penman_decomposition(growth=True))


def test_nissim_penman_decomposition_equals_the_ratios(models_module, test_toolkit):
    decomposition = models_module.get_nissim_penman_decomposition(rounding=10)
    ratios = test_toolkit.ratios
    equity = models_module._balance_sheet_statement.xs(
        "Total Shareholder Equity", level=1
    ) - models_module._balance_sheet_statement.xs("Preferred Stock", level=1).fillna(0)
    net_income = models_module._income_statement.xs("Net Income", level=1)
    return_on_common_equity = net_income / equity.T.rolling(2).mean().T

    for name, method in [
        ("Return on Net Operating Assets", ratios.get_return_on_net_operating_assets),
        ("Net Borrowing Cost", ratios.get_net_borrowing_cost),
        ("Financial Leverage", ratios.get_financial_leverage),
    ]:
        expected = method(rounding=10)
        shown = decomposition.xs(name, level=1)
        pd.testing.assert_frame_equal(
            shown, expected.reindex_like(shown), check_names=False, atol=1e-9
        )

    shown = decomposition.xs("Return on Common Equity", level=1)
    pd.testing.assert_frame_equal(
        shown,
        return_on_common_equity.reindex_like(shown),
        check_names=False,
        atol=1e-9,
    )


def test_nissim_penman_decomposition_is_nan_without_interest_rows(models_module):
    import copy  # noqa: PLC0415

    models = copy.copy(models_module)
    income = models_module._income_statement.copy()
    period = pd.Period("2022", freq="Y")
    income.loc[("AAPL", "Interest Expense"), period] = 0
    income.loc[("AAPL", "Interest Income"), period] = 0
    models._income_statement = income

    base = models_module.get_nissim_penman_decomposition(rounding=10)
    decomposition = models.get_nissim_penman_decomposition(rounding=10)

    unknown = [
        "Return on Net Operating Assets",
        "Net Borrowing Cost",
        "Spread",
        "Leverage Effect",
        "Return on Common Equity",
    ]
    assert decomposition.loc[[("AAPL", name) for name in unknown], period].isna().all()
    assert decomposition.loc[("AAPL", "Financial Leverage"), period] == pytest.approx(
        base.loc[("AAPL", "Financial Leverage"), period]
    )
    # Every other cell is unchanged.
    pd.testing.assert_frame_equal(
        decomposition.drop(columns=period), base.drop(columns=period)
    )
    pd.testing.assert_series_equal(
        decomposition.loc["MSFT", period], base.loc["MSFT", period]
    )


# The US CPI-U of the BIS (2010 = 100) that the size-age index deflates the total assets with,
# rising 0.25% a month from its 2004 level.
CONSUMER_PRICES = pd.DataFrame(
    {"United States": [85.0 * 1.0025**month for month in range(240)]},
    index=pd.period_range("2004-01", periods=240, freq="M"),
)

PROFILE = pd.DataFrame(
    {
        "AAPL": {"IPO Date": "1980-12-12", "Industry": "Consumer Electronics"},
        "MSFT": {"IPO Date": "1986-03-13", "Industry": "Software - Infrastructure"},
    }
)


@pytest.fixture
def constraints_module(test_toolkit, monkeypatch):
    """A Models instance with company profiles and the CPI, without a download."""
    from financetoolkit.economics.sources import bis_model  # noqa: PLC0415

    monkeypatch.setattr(
        bis_model, "get_consumer_prices", lambda *args, **kwargs: CONSUMER_PRICES
    )
    module = test_toolkit.models
    module._profile_source = PROFILE
    return module


def test_get_kaplan_zingales_index(recorder, constraints_module):
    recorder.capture(constraints_module.get_kaplan_zingales_index())
    recorder.capture(constraints_module.get_kaplan_zingales_index(growth=True))
    recorder.capture(constraints_module.get_kaplan_zingales_index(standardize=True))


def test_get_whited_wu_index(recorder, constraints_module):
    recorder.capture(constraints_module.get_whited_wu_index())
    recorder.capture(constraints_module.get_whited_wu_index(growth=True))


def test_get_whited_wu_index_averages_the_industry(constraints_module):
    constraints_module._profile_source = PROFILE.replace(
        "Software - Infrastructure", "Consumer Electronics"
    )
    result = constraints_module.get_whited_wu_index()
    sales_growth = result.xs("Sales Growth", level=1)
    industry = result.xs("Industry Sales Growth", level=1)

    # Rounded to the Toolkit's 4 decimals after averaging.
    for ticker in ["AAPL", "MSFT"]:
        pd.testing.assert_series_equal(
            industry.loc[ticker], sales_growth.mean(), check_names=False, atol=1e-4
        )


def test_get_size_age_index(recorder, constraints_module):
    recorder.capture(constraints_module.get_size_age_index())
    recorder.capture(constraints_module.get_size_age_index(growth=True))


def test_get_size_age_index_without_a_profile_is_nan(constraints_module):
    constraints_module._profile_source = None
    result = constraints_module.get_size_age_index()

    assert result.empty or result.xs("Size-Age Index", level=1).isna().all().all()


def test_get_size_age_index_deflates_periods_before_the_base_year(
    constraints_module, monkeypatch
):
    import copy  # noqa: PLC0415
    import math  # noqa: PLC0415

    from financetoolkit.economics.sources import bis_model  # noqa: PLC0415

    # The CPI from 1990, 0.25% a month, returned from the requested start onwards.
    consumer_prices = pd.DataFrame(
        {"United States": [60.0 * 1.0025**month for month in range(480)]},
        index=pd.period_range("1990-01", periods=480, freq="M"),
    )
    requested = []

    def get_consumer_prices(measure, start_date, end_date):
        requested.append(start_date)
        return consumer_prices[consumer_prices.index >= pd.Period(start_date, "M")]

    monkeypatch.setattr(bis_model, "get_consumer_prices", get_consumer_prices)

    models = copy.copy(constraints_module)
    balance = constraints_module._balance_sheet_statement.copy()
    # The same statements labelled 1998 onwards, ending on the calendar year end.
    balance.columns = pd.period_range("1998", periods=len(balance.columns), freq="Y")
    # $100 million of assets, below the cap, so the Size moves with the price level.
    balance.loc[(slice(None), "Total Assets"), :] = 100e6
    models._balance_sheet_statement = balance
    models._period_end_dates = None

    size = models.get_size_age_index(rounding=10).xs("Size", level=1)

    assert requested[0] < "1998-01-01"
    base = consumer_prices.loc["2004"].mean().iloc[0]
    for period in size.columns:
        price_level = consumer_prices.loc[pd.Period(f"{period.year}-12", "M")].iloc[0]
        assert size.loc["AAPL", period] == pytest.approx(
            math.log(100 / (price_level / base))
        )


def test_get_size_age_index_does_not_warn_about_the_basket_total(
    constraints_module, caplog
):
    import copy  # noqa: PLC0415

    models = copy.copy(constraints_module)
    # The basket's Total has no profile, so no IPO date, and is no company.
    models._tickers = ["AAPL", "MSFT", "Total"]

    with caplog.at_level("WARNING"):
        models.get_size_age_index()

    assert "No IPO date" not in caplog.text

    models._profile = PROFILE.drop(columns="MSFT")
    with caplog.at_level("WARNING"):
        models.get_size_age_index()

    assert "No IPO date is available for MSFT," in caplog.text


def test_get_graham_intrinsic_value(recorder, models_module, monkeypatch):
    import pandas as pd

    # Moody's Aaa yield offline: 4% rising by a basis point a month.
    days = pd.date_range("2015-01-01", "2023-12-31", freq="B")
    aaa = pd.Series(
        0.04 + 0.0001 * ((days.year - 2015) * 12 + days.month - 1), index=days
    )
    monkeypatch.setattr(
        models_module,
        "_corporate_bond_yield_function",
        lambda start, end: aaa.loc[start:end],
    )

    recorder.capture(models_module.get_graham_intrinsic_value())
    recorder.capture(models_module.get_graham_intrinsic_value(0.05, 0.044))

    # By hand: the EPS of the period, its compound growth since the first period (from
    # three years of history, kept within 0 and 0.20) and the yield on the last business
    # day up to the period end.
    income = models_module._income_statement
    earnings_per_share = (
        income.loc[:, "Net Income", :]
        / income.loc[:, "Weighted Average Shares Diluted", :]
    )
    value = models_module.get_graham_intrinsic_value(rounding=10)
    market_dates = models_module._market_dates()
    checked = 0
    for ticker in value.index:
        history = earnings_per_share.loc[ticker].dropna()
        for position, period in enumerate(history.index[1:], start=1):
            if period not in value.columns:
                continue
            if position < 3:
                assert pd.isna(value.loc[ticker, period])
                continue
            growth = min(
                max((history[period] / history.iloc[0]) ** (1 / position) - 1, 0), 0.2
            )
            bond_yield = aaa.loc[: market_dates.loc[ticker, period]].iloc[-1]
            expected = history[period] * (8.5 + 200 * growth) * 4.4 / (bond_yield * 100)
            assert value.loc[ticker, period] == pytest.approx(expected, rel=1e-9)
            checked += 1
    assert checked >= 2


def test_graham_intrinsic_value_without_a_bond_yield_source(models_module, monkeypatch):
    monkeypatch.setattr(models_module, "_corporate_bond_yield_function", None)

    # Without a source the bond yield must be given.
    with pytest.raises(InvalidArgumentError, match="pass a bond_yield"):
        models_module.get_graham_intrinsic_value()
    assert not models_module.get_graham_intrinsic_value(bond_yield=0.05).empty


@pytest.mark.parametrize(
    ("quarterly", "trailing"), [(False, None), (False, 2), (True, None), (True, 4)]
)
def test_dupont_analyses_multiply_to_the_reported_return_on_equity(quarterly, trailing):
    from financetoolkit.models.models_controller import Models  # noqa: PLC0415
    from financetoolkit.ratios.ratios_controller import Ratios  # noqa: PLC0415

    statements = [
        pd.read_pickle(f"tests/datasets/{name}_dataset.pickle")
        for name in ("balance", "income", "cash")
    ]
    if quarterly:
        # Eight quarters out of the four years of the datasets, so that a trailing year of
        # four quarters, which averages the balances over five quarter ends, has values.
        statements = [
            pd.concat([statement, statement * 1.07], axis=1).set_axis(
                pd.period_range("2019Q1", periods=8, freq="Q"), axis=1
            )
            for statement in statements
        ]

    tickers = ["AAPL", "MSFT"]
    models = Models(tickers, {}, {}, *statements, quarterly=quarterly, rounding=None)
    ratios = Ratios(tickers, {}, *statements, quarterly=quarterly, rounding=None)

    return_on_equity = ratios.get_return_on_equity(trailing=trailing)
    asset_turnover = ratios.get_asset_turnover_ratio(trailing=trailing)
    return_on_assets = ratios.get_return_on_assets(trailing=trailing)
    dupont = models.get_dupont_analysis(trailing=trailing)
    extended = models.get_dupont_analysis(method="extended", trailing=trailing)

    for ticker in tickers:
        reported = return_on_equity.loc[ticker]
        assert reported.notna().sum() >= 2

        margin = dupont.loc[(ticker, "Net Profit Margin")]
        turnover = dupont.loc[(ticker, "Asset Turnover")]
        product = margin * turnover * dupont.loc[(ticker, "Equity Multiplier")]
        extended_product = (
            extended.loc[(ticker, "Interest Burden Ratio")]
            * extended.loc[(ticker, "Tax Burden Ratio")]
            * extended.loc[(ticker, "Operating Profit Margin")]
            * extended.loc[(ticker, "Asset Turnover")]
            * extended.loc[(ticker, "Equity Multiplier")]
        )

        for decomposed in (
            product,
            extended_product,
            dupont.loc[(ticker, "Return on Equity")],
            extended.loc[(ticker, "Return on Equity")],
        ):
            pd.testing.assert_series_equal(
                decomposed, reported, check_names=False, rtol=1e-12, atol=0
            )
        pd.testing.assert_series_equal(
            turnover, asset_turnover.loc[ticker], check_names=False, rtol=1e-12
        )
        pd.testing.assert_series_equal(
            margin * turnover,
            return_on_assets.loc[ticker],
            check_names=False,
            rtol=1e-12,
            atol=0,
        )


@pytest.mark.parametrize(
    ("quarterly", "trailing"), [(False, None), (False, 2), (True, None), (True, 4)]
)
def test_economic_value_added_uses_the_invested_capital_of_the_roic(
    quarterly, trailing
):
    from financetoolkit.models.models_controller import Models  # noqa: PLC0415
    from financetoolkit.ratios.ratios_controller import Ratios  # noqa: PLC0415

    statements = [
        pd.read_pickle(f"tests/datasets/{name}_dataset.pickle")
        for name in ("balance", "income", "cash")
    ]
    if quarterly:
        statements = [
            pd.concat([statement, statement * 1.07], axis=1).set_axis(
                pd.period_range("2019Q1", periods=8, freq="Q"), axis=1
            )
            for statement in statements
        ]

    tickers = ["AAPL", "MSFT"]
    models = Models(tickers, {}, {}, *statements, quarterly=quarterly, rounding=None)
    ratios = Ratios(tickers, {}, *statements, quarterly=quarterly, rounding=None)
    # The WACC needs market data and does not enter the NOPAT or the invested capital.
    wacc = pd.DataFrame(
        0.08,
        index=pd.MultiIndex.from_product(
            [tickers, ["Weighted Average Cost of Capital"]]
        ),
        columns=statements[0].columns,
    )
    models._weighted_average_cost_of_capital = lambda **_: wacc

    eva = models.get_economic_value_added(trailing=trailing)
    return_on_invested_capital = ratios.get_return_on_invested_capital(
        trailing=trailing
    )

    for ticker in tickers:
        reported = return_on_invested_capital.loc[ticker]
        assert reported.notna().sum() >= 2
        pd.testing.assert_series_equal(
            eva.loc[(ticker, "Net Operating Profit After Taxes")]
            / eva.loc[(ticker, "Invested Capital")],
            reported,
            check_names=False,
            rtol=1e-12,
            atol=0,
        )


def test_get_discretionary_accruals(recorder, models_module):
    # The offline statements cover too few years (and tickers) to estimate on, so only the
    # Total Accruals have values; the estimates are tested on synthetic statements below.
    recorder.capture(models_module.get_discretionary_accruals())


def test_discretionary_accruals_estimate_on_the_same_quarter_of_earlier_years():
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(7)
    quarters = 4 * 14
    assets = 1000 * np.cumprod(1 + rng.normal(0.01, 0.03, quarters))
    revenue = assets * rng.uniform(0.1, 0.3, quarters)
    fixed_assets = assets * rng.uniform(0.2, 0.6, quarters)
    # Accruals that follow the Jones model exactly on trailing twelve months and changes
    # over a year: a1 + a2 ΔRevenue + a3 PPE, spread evenly over the quarters.
    yearly_revenue = np.convolve(revenue, np.ones(4))[: len(revenue)]
    change = np.full(quarters, np.nan)
    change[4:] = yearly_revenue[4:] - yearly_revenue[:-4]
    yearly_accruals = 30 + 0.04 * change + -0.06 * fixed_assets
    quarterly_accruals = np.full(quarters, np.nan)
    quarterly_accruals[:4] = 1.0
    for quarter in range(4, quarters):
        quarterly_accruals[quarter] = (
            yearly_accruals[quarter] - quarterly_accruals[quarter - 3 : quarter].sum()
        )

    models = synthetic_models(
        {
            "Total Assets": {"A": list(assets)},
            "Revenue": {"A": list(revenue)},
            "Accounts Receivable": {"A": [50.0] * quarters},
            "Property, Plant and Equipment": {"A": list(fixed_assets)},
            "Net Income": {"A": list(quarterly_accruals)},
            "Operating Cash Flow": {"A": [0.0] * quarters},
        },
        quarterly=True,
    )
    result = models.get_discretionary_accruals().loc["A"]
    discretionary = result.loc["Discretionary Accruals"].dropna()
    # The first change of trailing twelve months is in the eighth quarter (position 7),
    # so the first estimate on ten earlier years of the same quarter is at position 47.
    assert len(discretionary) == quarters - (7 + 4 * 10)
    assert np.abs(discretionary.to_numpy()).max() < 1e-10
    # Accruals that follow the model without a constant give a zero constant when one is added.
    with_intercept = models.get_discretionary_accruals(intercept=True).loc["A"]
    np.testing.assert_allclose(
        with_intercept.loc["Discretionary Accruals"].dropna(), 0, atol=1e-10
    )
    assert with_intercept.loc["Discretionary Accruals"].notna().sum() == len(
        discretionary
    )

    cross_section = models.get_discretionary_accruals(method="cross_section")
    assert cross_section.loc["A"].loc["Discretionary Accruals"].isna().all()
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models.get_discretionary_accruals(method="panel")


def test_quarterly_intrinsic_valuation_sums_the_quarters_of_a_year():
    import numpy as np  # noqa: PLC0415
    import pytest  # noqa: PLC0415

    g = GROWTH ** np.arange(QUARTERS)
    settings = {
        "growth_rate": 0.0,
        "perpetual_growth_rate": 0.02,
        "weighted_average_cost_of_capital": 0.09,
        "cash_flow_type": "Free Cash Flow",
    }

    # Every quarter reported: the base is the trailing twelve months.
    models = synthetic_models(growing_company())
    valuation = models.get_intrinsic_valuation(**settings)
    assert valuation.loc["A"].iloc[:, -1]["Cash Flow Projection"] == pytest.approx(
        20 * g[-4:].sum()
    )

    # The latest quarter but one is not reported (no column at all): the base is the latest
    # four quarters in a row, not the latest four reported columns spanning five quarters.
    models = synthetic_models(growing_company())
    kept = models._cash_flow_statement.columns.delete(QUARTERS - 2)
    models._balance_sheet_statement = models._income_statement = (
        models._cash_flow_statement
    ) = models._cash_flow_statement.loc[:, kept]
    valuation = models.get_intrinsic_valuation(**settings)
    assert valuation.loc["A"].iloc[:, -1]["Cash Flow Projection"] == pytest.approx(
        20 * g[-6:-2].sum()
    )
    historical = models.get_intrinsic_valuation(historical=True, **settings)
    # The fourth quarter's year includes the missing third quarter: only the second
    # quarter's trailing year, the latest complete one, is valued last.
    assert str(historical.loc["A"].dropna().index[-1]) == "2023Q2"

    # A company reporting half-yearly (second and fourth quarters only) has no complete year
    # of quarters, so it is not valued instead of summing two years of cash flow.
    models = synthetic_models(growing_company())
    columns = models._cash_flow_statement.columns
    half_yearly = columns[columns.quarter.isin([2, 4])]
    models._balance_sheet_statement = models._income_statement = (
        models._cash_flow_statement
    ) = models._cash_flow_statement.loc[:, half_yearly]
    assert models.get_intrinsic_valuation(**settings).empty
    assert (
        models.get_intrinsic_valuation(historical=True, **settings).isna().all().all()
    )


def test_get_fundamental_growth_rate(recorder, models_module):
    recorder.capture(models_module.get_fundamental_growth_rate())
    recorder.capture(models_module.get_fundamental_growth_rate(growth=True))


def test_get_rule_of_40(recorder, models_module):
    recorder.capture(models_module.get_rule_of_40())
    recorder.capture(models_module.get_rule_of_40(margin="ebitda"))
    with pytest.raises(InvalidArgumentError, match="margin must be one of"):
        models_module.get_rule_of_40(margin="operating")


def test_get_sales_efficiency(recorder, models_module):
    recorder.capture(models_module.get_sales_efficiency())
    recorder.capture(models_module.get_sales_efficiency(growth=True))

    result = models_module.get_sales_efficiency(rounding=10)
    # Microsoft in 2023, in billions: revenue from 198.270 to 211.915, 21.825 of selling and
    # marketing expenses in 2022 and a cost of goods sold of 65.863.
    microsoft = result.loc["MSFT"]["2023"]
    assert microsoft["Magic Number"] == pytest.approx(0.6252, abs=1e-4)
    assert microsoft["Payback Period"] == pytest.approx(27.85, abs=0.005)
    # Apple reports its selling and marketing expenses only within the SG&A (0 in the data).
    assert result.loc["AAPL"].loc[["Magic Number", "Payback Period"]].isna().all().all()


def test_the_sales_efficiency_between_two_quarters_by_hand(caplog):
    models = synthetic_models(
        {
            "Revenue": {
                "FLAT": [100.0, 100.0],
                "GROW": [100.0, 110.0],
                "LUMPED": [100.0, 110.0],
                "SHRINK": [100.0, 95.0],
            },
            "Cost of Goods Sold": {
                "FLAT": [20.0, 20.0],
                "GROW": [20.0, 22.0],
                "LUMPED": [20.0, 22.0],
                "SHRINK": [20.0, 19.0],
            },
            "Selling and Marketing Expenses": {
                "FLAT": [50.0, 50.0],
                "GROW": [50.0, 60.0],
                "LUMPED": [0.0, 0.0],
                "SHRINK": [50.0, 50.0],
            },
        }
    )
    latest = models.get_sales_efficiency(trailing=1).iloc[:, -1].unstack()

    # 10 * 4 / 50, and not 0.67 on the expenses of the same quarter (60) or 0.2 without
    # annualizing. The gross profit of 40 * 0.8 a year earns the 50 back in 18.75 months.
    assert latest.loc["GROW", "Magic Number"] == pytest.approx(0.8)
    assert latest.loc["GROW", "Payback Period"] == pytest.approx(18.75)
    # Revenue that does not grow never earns the expenses back.
    assert latest.loc["SHRINK", "Magic Number"] == pytest.approx(-0.4)
    assert latest.loc["FLAT", "Magic Number"] == pytest.approx(0)
    assert latest.loc[["SHRINK", "FLAT"], "Payback Period"].isna().all()
    # Expenses that are not reported are unknown, not zero, and the ticker is named.
    assert latest.loc["LUMPED", ["Magic Number", "Payback Period"]].isna().all()
    assert "expenses data is available for LUMPED in" in caplog.text


def test_the_sales_efficiency_compares_whole_years_of_quarters():
    # Every quarter of the second year is 10 above the first, with a strong fourth quarter.
    revenue = [100.0, 100.0, 100.0, 180.0, 110.0, 110.0, 110.0, 190.0]
    items = {
        "Revenue": {"A": revenue},
        "Cost of Goods Sold": {"A": [value * 0.2 for value in revenue]},
        "Selling and Marketing Expenses": {"A": [10.0, 20.0, 20.0, 30.0] + [40.0] * 4},
    }
    models = synthetic_models(items)

    # 520 against 480 a year on 80 of expenses in the first year, as on yearly data.
    result = models.get_sales_efficiency().loc["A"]
    assert result.loc["Magic Number"].dropna().index.astype(str).tolist() == ["2020Q4"]
    assert result.loc["Magic Number"].iloc[-1] == pytest.approx(0.5)
    assert result.loc["Payback Period"].iloc[-1] == pytest.approx(30)
    years = {
        row: {"A": [sum(values["A"][:4]), sum(values["A"][4:])]}
        for row, values in items.items()
    }
    yearly = synthetic_models(years, quarterly=False).get_sales_efficiency().loc["A"]
    assert yearly.iloc[:, -1].tolist() == pytest.approx(result.iloc[:, -1].tolist())

    # Between two quarters the season dominates: 80 * 4 / 40 and before that -70 * 4 / 30.
    quarters = models.get_sales_efficiency(trailing=1).loc["A"].loc["Magic Number"]
    assert quarters["2020Q4"] == pytest.approx(8)
    assert quarters["2020Q1"] == pytest.approx(-70 * 4 / 30)
    # Two quarters against the two before: (300 - 220) * 2 / 80.
    halves = models.get_sales_efficiency(trailing=2).loc["A"].loc["Magic Number"]
    assert halves["2020Q4"] == pytest.approx(2)


def test_the_sales_efficiency_leaves_out_quarters_that_are_not_reported():
    models = synthetic_models(growing_company())
    # 3% growth a quarter of 250 times four on 15 of expenses, with a gross margin of 40%.
    complete = models.get_sales_efficiency(trailing=1).loc["A"]
    assert complete.loc["Magic Number"].iloc[-1] == pytest.approx(2)
    assert complete.loc["Payback Period"].iloc[-1] == pytest.approx(15)

    # Half a year of growth is not taken for the growth of one quarter.
    columns = models._income_statement.columns
    models._income_statement = models._income_statement.loc[
        :, columns[columns.quarter.isin([2, 4])]
    ]
    half_yearly = models.get_sales_efficiency(trailing=1).loc["A"]
    assert half_yearly.loc[["Magic Number", "Payback Period"]].isna().all().all()


def test_get_calculated_billings(recorder, models_module):
    recorder.capture(models_module.get_calculated_billings())
    recorder.capture(models_module.get_calculated_billings(growth=True))

    # Microsoft in 2023, in billions: revenue of 211.915 and deferred revenue from 45.538 current
    # and 2.870 non-current to 50.901 and 2.912.
    microsoft = models_module.get_calculated_billings().loc["MSFT"]["2023"]
    assert microsoft["Deferred Revenue"] == pytest.approx(53.813e9)
    assert microsoft["Calculated Billings"] == pytest.approx(217.320e9)


# Five quarters with a strong fourth one, on deferred revenue that is mostly current.
BILLINGS_QUARTERS = {
    "Revenue": {"A": [100.0, 110.0, 120.0, 130.0, 140.0]},
    "Deferred Revenue": {"A": [50.0, 45.0, 40.0, 90.0, 80.0]},
    "Deferred Revenue Non Current": {"A": [10.0, 10.0, 15.0, 20.0, 25.0]},
}


def test_the_calculated_billings_of_quarters_add_up_to_the_year():
    models = synthetic_models(BILLINGS_QUARTERS)

    # Total deferred revenue of 60, 55, 55, 110 and 105, so 110 - 5, 120 + 0, 130 + 55, 140 - 5.
    quarters = models.get_calculated_billings(trailing=1).loc["A"]
    billings = quarters.loc["Calculated Billings"]
    assert np.isnan(billings.iloc[0])
    assert billings.iloc[1:].tolist() == pytest.approx([105, 120, 185, 135])

    # The year is 500 of revenue and a deferred revenue from 60 to 105: 545, the four together.
    year = models.get_calculated_billings().loc["A"]
    assert year.loc["Calculated Billings"].dropna().tolist() == pytest.approx([545])
    assert year.loc["Revenue"].iloc[-1] == pytest.approx(500)

    yearly = synthetic_models(
        {
            "Revenue": {"A": [400.0, 500.0]},
            "Deferred Revenue": {"A": [50.0, 80.0]},
            "Deferred Revenue Non Current": {"A": [10.0, 25.0]},
        },
        quarterly=False,
    ).get_calculated_billings()
    assert yearly.loc[("A", "Calculated Billings")].iloc[-1] == pytest.approx(545)


def test_the_calculated_billings_leave_out_a_quarter_that_is_not_reported():
    models = synthetic_models(BILLINGS_QUARTERS)
    columns = models._income_statement.columns
    models._income_statement = models._income_statement[columns.delete(2)]
    models._balance_sheet_statement = models._balance_sheet_statement[columns.delete(2)]

    # Without 2019Q3 the change to 2019Q4 is that of half a year and not of the quarter.
    billings = models.get_calculated_billings(trailing=1).loc[
        ("A", "Calculated Billings")
    ]
    assert np.isnan(billings["2019Q4"])
    assert billings["2020Q1"] == pytest.approx(135)
    # A year of revenue that misses a quarter is not a year.
    result = models.get_calculated_billings()
    assert "Calculated Billings" not in result.dropna().index.get_level_values(1)


def test_the_calculated_billings_without_reported_deferred_revenue(caplog):
    models = synthetic_models(
        {
            "Revenue": {"LUMPED": [100.0] * 3, "NEW": [100.0] * 3},
            "Deferred Revenue": {"LUMPED": [0.0] * 3, "NEW": [0.0, 30.0, 40.0]},
            "Deferred Revenue Non Current": {"LUMPED": [0.0] * 3, "NEW": [0.0] * 3},
        },
        quarterly=False,
    )
    billings = models.get_calculated_billings().xs("Calculated Billings", level=1)

    # A deferred revenue of 0 is unknown: no billings equal to the revenue, and none of 130 for
    # the first year it is reported. A non-current part of 0 next to a current one is just 0.
    assert billings.loc["LUMPED"].isna().all()
    assert np.isnan(billings.loc["NEW", "2011"])
    assert billings.loc["NEW", "2012"] == pytest.approx(110)
    assert "No deferred revenue data is available for LUMPED, NEW in" in caplog.text


def test_get_cash_runway(recorder, models_module):
    recorder.capture(models_module.get_cash_runway())
    recorder.capture(models_module.get_cash_runway(include_capital_expenditure=True))

    # Microsoft in 2023, in billions: 34.704 of cash, 76.552 of short term investments and an operating
    # cash flow of 87.582, so 7.2985 a month comes in and there is no runway.
    microsoft = models_module.get_cash_runway().loc["MSFT"]["2023"]
    assert microsoft["Cash and Short Term Investments"] == pytest.approx(111.256e9)
    assert microsoft["Monthly Cash Burn"] == pytest.approx(-7.2985e9)
    assert np.isnan(microsoft["Cash Runway"])


# Five quarters of a company that uses 30, 60, 30, 90 and 60 of cash, or 6 more each quarter with
# its capital expenditure.
RUNWAY_QUARTERS = {
    "Cash and Short Term Investments": {"A": [400.0, 340.0, 310.0, 220.0, 160.0]},
    "Operating Cash Flow": {"A": [-30.0, -60.0, -30.0, -90.0, -60.0]},
    "Free Cash Flow": {"A": [-36.0, -66.0, -36.0, -96.0, -66.0]},
}


def test_the_cash_runway_by_hand():
    models = synthetic_models(RUNWAY_QUARTERS)

    # A quarter has three months: 400 / 10, 340 / 20, 310 / 10, 220 / 30 and 160 / 20.
    quarters = models.get_cash_runway(trailing=1).loc["A"]
    assert quarters.loc["Monthly Cash Burn"].tolist() == [10, 20, 10, 30, 20]
    assert quarters.loc["Cash Runway"].tolist() == pytest.approx(
        [40, 17, 31, 22 / 3, 8]
    )

    # The year uses 210 and then 240, so 17.5 and 20 a month: 220 / 17.5 and 160 / 20.
    year = models.get_cash_runway().loc["A"]
    assert year.loc["Cash Runway"].iloc[:3].isna().all()
    assert year.loc["Cash Runway"].iloc[3:].tolist() == pytest.approx([88 / 7, 8])

    # With the capital expenditure the last year uses 264, so 22 a month.
    free = models.get_cash_runway(include_capital_expenditure=True).loc["A"]
    assert free.loc["Cash Runway"].iloc[-1] == pytest.approx(160 / 22)

    yearly = synthetic_models(
        {
            "Cash and Short Term Investments": {"A": [220.0, 160.0]},
            "Operating Cash Flow": {"A": [-210.0, -240.0]},
        },
        quarterly=False,
    )
    assert yearly.get_cash_runway().loc[("A", "Cash Runway")].tolist() == pytest.approx(
        [88 / 7, 8]
    )
    # Two years use 450, so 18.75 a month.
    assert yearly.get_cash_runway(trailing=2).loc[("A", "Cash Runway")].iloc[
        -1
    ] == pytest.approx(160 / 18.75)


def test_the_cash_runway_leaves_out_a_quarter_that_is_not_reported():
    models = synthetic_models(RUNWAY_QUARTERS)
    columns = models._cash_flow_statement.columns.delete(2)
    models._cash_flow_statement = models._cash_flow_statement[columns]
    models._balance_sheet_statement = models._balance_sheet_statement[columns]

    # Without 2019Q3 no four quarters in a row are left; single quarters are unaffected.
    assert "Cash Runway" not in models.get_cash_runway().dropna(
        how="all"
    ).index.get_level_values(1)
    quarters = models.get_cash_runway(trailing=1).loc[("A", "Cash Runway")]
    assert quarters["2020Q1"] == pytest.approx(8)


def test_the_cash_runway_without_a_burn_or_a_reported_balance(caplog):
    models = synthetic_models(
        {
            "Cash and Short Term Investments": {
                "BURNS": [240.0, 120.0],
                "EARNS": [240.0, 300.0],
                "UNKNOWN": [0.0, 120.0],
            },
            "Operating Cash Flow": {
                "BURNS": [0.0, -120.0],
                "EARNS": [-120.0, 60.0],
                "UNKNOWN": [-120.0, -120.0],
            },
        },
        quarterly=False,
    )
    runway = models.get_cash_runway().xs("Cash Runway", level=1)

    # No infinite runway without a cash flow, no negative one when cash comes in and none of 0
    # months for a balance that is not reported.
    assert np.isnan(runway.loc["BURNS", "2010"])
    assert np.isnan(runway.loc["EARNS", "2011"])
    assert np.isnan(runway.loc["UNKNOWN", "2010"])
    assert runway["2011"].dropna().to_dict() == {"BURNS": 12, "UNKNOWN": 12}
    assert runway.loc["EARNS", "2010"] == 24
    assert (
        "No cash and short term investments data is available for UNKNOWN in"
        in caplog.text
    )


def test_get_owner_earnings(recorder, models_module):
    recorder.capture(models_module.get_owner_earnings())
    recorder.capture(models_module.get_owner_earnings(method="greenwald"))


def test_get_return_on_incremental_invested_capital(recorder, models_module):
    recorder.capture(models_module.get_return_on_incremental_invested_capital())
    recorder.capture(models_module.get_return_on_incremental_invested_capital(years=2))


def test_get_unlevered_beta(recorder, models_module):
    recorder.capture(models_module.get_unlevered_beta())
    recorder.capture(models_module.get_unlevered_beta(rounding=2))
    for method in ("harris_pringle", "miles_ezzell"):
        recorder.capture(models_module.get_unlevered_beta(method=method, debt_beta=0.1))


def test_get_capitalized_research_and_development(recorder, models_module):
    recorder.capture(
        models_module.get_capitalized_research_and_development(amortization_years=2)
    )
    recorder.capture(
        models_module.get_capitalized_research_and_development(amortization_years=1)
    )
    # The four years of the offline statements are too few for the default five-year life.
    default = models_module.get_capitalized_research_and_development()
    assert default.xs("Research Asset", level=1).isna().all().all()


def test_get_cash_flow_return_on_investment(recorder, models_module):
    recorder.capture(models_module.get_cash_flow_return_on_investment())
    recorder.capture(models_module.get_cash_flow_return_on_investment(rounding=2))


def test_get_beneish_five_variable_m_score(recorder, models_module):
    five = models_module.get_beneish_m_score(method="five", rounding=10)
    recorder.capture(five)
    eight = models_module.get_beneish_m_score(rounding=10)[five.columns]
    indices = eight.xs("Days Sales in Receivables Index", level=1)
    pd.testing.assert_frame_equal(
        five.xs("Days Sales in Receivables Index", level=1), indices
    )
    expected = (
        -6.065
        + 0.823 * indices
        + 0.906 * eight.xs("Gross Margin Index", level=1)
        + 0.593 * eight.xs("Asset Quality Index", level=1)
        + 0.717 * eight.xs("Sales Growth Index", level=1)
        + 0.107 * eight.xs("Depreciation Index", level=1)
    )
    pd.testing.assert_frame_equal(
        five.xs("Beneish M-Score", level=1), expected, atol=1e-8
    )
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_beneish_m_score(method="six")


def test_get_shumway_score(recorder, models_module, monkeypatch):
    # The S&P 500 offline, as in the Campbell-Hilscher-Szilagyi test.
    benchmark = models_module._historical_data["daily"]["Adj Close"]["Benchmark"]
    benchmark.index = benchmark.index.to_timestamp()

    def sp500(start: str, end: str) -> tuple[pd.DataFrame, pd.Series]:  # noqa: ARG001
        index_data = pd.DataFrame(
            {"Price Index": benchmark, "Total Return Index": benchmark}
        )
        return index_data, pd.Series({benchmark.index[-1]: 3e13})

    monkeypatch.setattr(models_module, "_sp500_function", sp500)
    recorder.capture(models_module.get_shumway_score())
    recorder.capture(models_module.get_shumway_score(method="market"))

    # Without the S&P 500, the relative size and the probability are NaN.
    monkeypatch.setattr(models_module, "_sp500_function", None)
    result = models_module.get_shumway_score()
    assert result.xs("Bankruptcy Probability", level=1).isna().all().all()


def test_get_graham_criteria(recorder, models_module):
    recorder.capture(models_module.get_graham_criteria())
    recorder.capture(models_module.get_graham_criteria(minimum_revenue=3e11))


def long_history_models():
    """A company with 25 years of statements, for the measures that need long histories."""
    rng = np.random.default_rng(7)
    years = 25
    trend = 1.05 ** np.arange(years)
    net_income = 60 * trend + 10 * rng.standard_normal(years)
    items = {
        "Total Assets": 1000 * trend * (1 + 0.05 * rng.standard_normal(years)),
        "Operating Cash Flow": 80 * trend + 15 * rng.standard_normal(years),
        "Change in Working Capital": 10 * rng.standard_normal(years),
        "Net Income": net_income,
        "Net Income from Continuing Operations": net_income,
        "Weighted Average Shares": np.full(years, 10.0),
        "Revenue": 900 * 1.06 ** np.arange(years) + 30 * rng.standard_normal(years),
        "Property, Plant and Equipment": 300 * 1.04 ** np.arange(years),
    }
    return synthetic_models(
        {row: {"A": list(values)} for row, values in items.items()}, quarterly=False
    )


def test_get_accrual_quality(recorder, models_module):
    # The offline statements are too short for a regression of eight years.
    short = models_module.get_accrual_quality()
    assert short.xs("Accrual Quality", level=1).isna().all().all()
    models = long_history_models()
    recorder.capture(models.get_accrual_quality())
    recorder.capture(models.get_accrual_quality(method="mcnichols", window=10))


def test_get_earnings_attributes(recorder):
    models = long_history_models()
    recorder.capture(models.get_earnings_attributes())
    recorder.capture(models.get_earnings_attributes(window=5))


def _offline_toolkit(income=None, cash=None):
    """The offline Toolkit of the fixtures, with statements changed by the test."""
    from financetoolkit import Toolkit  # noqa: PLC0415

    def read(name):
        return pd.read_pickle(f"tests/datasets/{name}_dataset.pickle")

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=read("historical"),
        balance=read("balance"),
        income=read("income") if income is None else income,
        cash=read("cash") if cash is None else cash,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
        use_cached_data=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")
    return toolkit


def test_zero_shares_leave_the_value_per_share_out_for_that_ticker_only():
    income = pd.read_pickle("tests/datasets/income_dataset.pickle")
    for row in ("Weighted Average Shares", "Weighted Average Shares Diluted"):
        income.loc[("MSFT", row)] = 0.0
    models = _offline_toolkit(income=income).models

    earnings_power_value = models.get_earnings_power_value()
    assert earnings_power_value.loc["AAPL"].notna().all()
    assert np.isnan(earnings_power_value.loc["MSFT", "Earnings Power Value per Share"])

    intrinsic_value = models.get_intrinsic_valuation().xs("Intrinsic Value", level=1)
    assert np.isfinite(intrinsic_value.loc["AAPL"]).all()
    assert intrinsic_value.loc["MSFT"].isna().all()

    growth_opportunities = models.get_present_value_of_growth_opportunities()
    assert not np.isinf(growth_opportunities.to_numpy(dtype=float)).any()
    assert growth_opportunities["AAPL"].notna().any()

    simulated = models.get_monte_carlo_intrinsic_valuation(simulations=100)
    assert not np.isinf(simulated.to_numpy(dtype=float)).any()
    assert simulated.loc["AAPL"].notna().all()


def test_a_period_without_revenue_has_no_margin():
    income = pd.read_pickle("tests/datasets/income_dataset.pickle")
    income.loc[("MSFT", "Revenue"), pd.Period("2023", "Y")] = 0.0
    models = _offline_toolkit(income=income).models

    dupont = models.get_dupont_analysis()
    assert not np.isinf(dupont.to_numpy(dtype=float)).any()
    assert np.isnan(dupont.loc[("MSFT", "Net Profit Margin"), "2023"])

    margin = models.get_earnings_power_value()["Average Operating Margin"]
    assert np.isfinite(margin).all()


def test_get_gordon_growth_model_methods(recorder, models_module):
    recorder.capture(
        models_module.get_gordon_growth_model(
            rate_of_return=0.08, growth_rate=0.02, method="total_payout"
        )
    )
    recorder.capture(
        models_module.get_gordon_growth_model(rate_of_return=0.08, method="walter")
    )


def test_get_gordon_growth_model_total_payout_adds_the_net_buybacks(models_module):
    dividends = models_module.get_gordon_growth_model(
        rate_of_return=0.08, growth_rate=0.02, rounding=15
    )
    total_payout = models_module.get_gordon_growth_model(
        rate_of_return=0.08, growth_rate=0.02, method="total_payout", rounding=15
    )
    cash_flow = models_module._cash_flow_statement.loc["AAPL"]
    shares = models_module._income_statement.loc["AAPL"].loc[
        "Weighted Average Shares Diluted", "2021"
    ]
    buybacks = -(
        cash_flow.loc["Common Stock Purchased", "2021"]
        + cash_flow.loc["Common Stock Issued", "2021"]
    )

    assert total_payout.loc["2021", "AAPL"] - dividends.loc[
        "2021", "AAPL"
    ] == pytest.approx(buybacks / shares * 1.02 / 0.06)


def test_get_intrinsic_valuation_terminal_methods(recorder, models_module):
    rates = {
        "growth_rate": 0.05,
        "perpetual_growth_rate": 0.02,
        "weighted_average_cost_of_capital": 0.08,
    }
    recorder.capture(
        models_module.get_intrinsic_valuation(**rates, terminal_method="value_driver")
    )
    recorder.capture(
        models_module.get_intrinsic_valuation(
            **rates, terminal_method="value_driver", return_on_new_invested_capital=0.2
        )
    )
    recorder.capture(
        models_module.get_intrinsic_valuation(**rates, terminal_method="exit_multiple")
    )
    recorder.capture(
        models_module.get_intrinsic_valuation(
            **rates, terminal_method="exit_multiple", exit_multiple=12
        )
    )


def test_get_intrinsic_valuation_value_driver_without_growth_is_nopat_over_wacc(
    models_module,
):
    result = models_module.get_intrinsic_valuation(
        growth_rate=0.0,
        perpetual_growth_rate=0.0,
        weighted_average_cost_of_capital=0.08,
        terminal_method="value_driver",
        periods=1,
    )
    nopat = (
        models_module.get_free_cash_flow_to_firm()
        .loc["AAPL"]
        .loc["Net Operating Profit After Taxes"]
        .dropna()
        .iloc[-1]
    )

    assert result.loc["AAPL"].loc["Terminal Value"].iloc[0] == pytest.approx(
        nopat / 0.08, rel=1e-6
    )


def test_get_intrinsic_valuation_terminal_methods_value_the_firm(models_module):
    with pytest.raises(InvalidArgumentError):
        models_module.get_intrinsic_valuation(
            terminal_method="exit_multiple", historical=True
        )
    with pytest.raises(InvalidArgumentError):
        models_module.get_intrinsic_valuation(
            terminal_method="value_driver", cash_flow_type="Free Cash Flow to Equity"
        )


def test_get_intrinsic_valuation_names_the_missing_free_cash_flow_to_firm(caplog):
    cash = pd.read_pickle("tests/datasets/cash_dataset.pickle")
    models = _offline_toolkit(
        cash=cash.drop(index="Capital Expenditure", level=1)
    ).models

    assert models.get_intrinsic_valuation().empty
    assert "free cash flow to firm is not available" in caplog.text


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("get_intrinsic_valuation", {"periods": 0}),
        ("get_monte_carlo_intrinsic_valuation", {"periods": -1}),
        ("get_monte_carlo_intrinsic_valuation", {"growth_rate_volatility": -0.5}),
        (
            "get_monte_carlo_intrinsic_valuation",
            {"weighted_average_cost_of_capital_volatility": -0.01},
        ),
        ("get_reverse_discounted_cash_flow", {"periods": 0}),
        ("get_earnings_power_value", {"periods": 0}),
        ("get_accrual_quality", {"window": 4}),
        ("get_accrual_quality", {"method": "mcnichols", "window": 6}),
        ("get_earnings_attributes", {"window": 2}),
        ("get_discretionary_accruals", {"min_observations": 2}),
        ("get_discretionary_accruals", {"min_observations": 3, "intercept": True}),
        ("get_mohanram_g_score", {"variance_periods": 1}),
        ("get_capitalized_research_and_development", {"amortization_years": 0}),
        ("get_return_on_incremental_invested_capital", {"years": 0}),
        ("get_factor_analysis", {"metrics": "bogus"}),
    ],
)
def test_arguments_outside_their_range_are_refused(models_module, method, arguments):
    with pytest.raises(InvalidArgumentError):
        getattr(models_module, method)(**arguments)


def test_measures_without_enough_years_say_so(models_module, caplog):
    assert models_module.get_earnings_attributes().empty
    assert "The Earnings Attributes could not be calculated" in caplog.text

    models_module.get_accrual_quality()
    assert "The Accrual Quality needs 10 years of statements" in caplog.text


def test_get_capitalized_research_and_development_without_research_says_so(caplog):
    income = pd.read_pickle("tests/datasets/income_dataset.pickle")
    models = _offline_toolkit(
        income=income.drop(index="Research and Development Expenses", level=1)
    ).models

    models.get_capitalized_research_and_development()
    assert "No Research and Development Expenses are reported for AAPL, MSFT" in (
        caplog.text
    )


def test_a_trailing_window_below_one_is_refused(models_module, caplog):
    for trailing in (0, -1, 2.5):
        with pytest.raises(InvalidArgumentError, match="trailing"):
            models_module.get_kaplan_zingales_index(trailing=trailing)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        models_module.get_kaplan_zingales_index(trailing=100)
    assert caplog.text.count("The trailing window of 100 periods is longer") == 1


def test_a_reverse_discounted_cash_flow_after_the_prices_says_why(caplog):
    from financetoolkit import Toolkit

    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=pd.read_pickle("tests/datasets/historical_dataset.pickle"),
        balance=pd.read_pickle("tests/datasets/balance_dataset.pickle"),
        income=pd.read_pickle("tests/datasets/income_dataset.pickle"),
        cash=pd.read_pickle("tests/datasets/cash_dataset.pickle"),
        convert_currency=False,
        start_date="2023-06-01",
        end_date="2023-12-31",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = toolkit.models.get_reverse_discounted_cash_flow()

    assert result["Implied Growth Rate"].isna().all()
    assert caplog.text.count("AAPL, MSFT has no share price between") == 1


def test_reverse_discounted_cash_flow_names_the_years_of_the_historical_growth():
    items = growing_company()
    items["Free Cash Flow"]["B"] = list(items["Free Cash Flow"]["A"])
    # B's first cash flow is negative, so it has no historical growth and no period.
    items["Free Cash Flow"]["B"][0] = -1.0
    for values in items.values():
        values.setdefault("B", list(values["A"]))
    reverse = synthetic_models(items, quarterly=False).get_reverse_discounted_cash_flow(
        weighted_average_cost_of_capital=0.09, cash_flow_type="Free Cash Flow"
    )
    assert reverse.loc["A", "Historical Growth Period"] == "2010-2029"
    assert np.isnan(reverse.loc["B", "Historical Growth Rate"])
    assert pd.isna(reverse.loc["B", "Historical Growth Period"])
    # The numbers keep their float dtype next to the period labels.
    assert reverse["Historical Growth Rate"].dtype == float
    assert reverse["Share Price"].dtype == float


def test_intrinsic_valuation_present_values_add_up_to_the_enterprise_value():
    valuation = synthetic_models(growing_company()).get_intrinsic_valuation(
        growth_rate=0.08,
        perpetual_growth_rate=0.025,
        weighted_average_cost_of_capital=0.1,
        cash_flow_type="Free Cash Flow",
        rounding=None,
    )
    a = valuation.loc["A"].iloc[:, -1]
    assert a["Present Value of Cash Flows"] + a[
        "Present Value of Terminal Value"
    ] == pytest.approx(a["Enterprise Value"], rel=1e-12)
    assert a["Present Value of Terminal Value"] == pytest.approx(
        a["Terminal Value"] / 1.1**5, rel=1e-12
    )
    assert list(valuation.loc["A"].index[2:5]) == [
        "Present Value of Cash Flows",
        "Present Value of Terminal Value",
        "Enterprise Value",
    ]


def test_intrinsic_valuation_of_the_free_cash_flow_to_equity(models_module):
    result = models_module.get_intrinsic_valuation(
        cash_flow_type="Free Cash Flow to Equity",
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        rounding=10,
    ).loc["AAPL"]
    cash_flow = (
        models_module.get_free_cash_flow_to_equity(rounding=15)
        .xs("Free Cash Flow to Equity", level=1)
        .loc["AAPL"]
        .dropna()
        .iloc[-1]
    )
    cost_of_equity = models_module._latest_cost_of_equity()["AAPL"]

    present_value = sum(
        cash_flow * 1.05**t / (1 + cost_of_equity) ** t for t in range(1, 6)
    )
    terminal = cash_flow * 1.05**5 * 1.02 / (cost_of_equity - 0.02)
    equity_value = present_value + terminal / (1 + cost_of_equity) ** 5

    # Discounted at the cost of equity into the equity value, without a bridge from the enterprise value.  # noqa: E501
    assert result.loc["Equity Value"].iloc[0] == pytest.approx(equity_value)
    assert result.loc["Enterprise Value"].iloc[0] == pytest.approx(equity_value)
    historical = models_module.get_intrinsic_valuation(
        cash_flow_type="Free Cash Flow to Equity",
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        historical=True,
    )
    assert historical.notna().all().all()


def test_get_adjusted_present_value(models_module):
    result = (
        models_module.get_adjusted_present_value(
            growth_rate=0.05,
            perpetual_growth_rate=0.02,
            unlevered_cost_of_capital=0.09,
            rounding=10,
        )
        .loc["AAPL"]
        .iloc[:, 0]
    )

    assert result["Adjusted Present Value"] == pytest.approx(
        result["Unlevered Firm Value"] + result["Present Value of Tax Shields"]
    )
    assert result["Unlevered Cost of Capital"] == 0.09
    assert result["Present Value of Tax Shields"] > 0
    unlevered = models_module.get_intrinsic_valuation(
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        weighted_average_cost_of_capital=0.09,
        rounding=10,
    ).loc["AAPL"]
    assert result["Unlevered Firm Value"] == pytest.approx(
        unlevered.loc["Enterprise Value"].iloc[0]
    )
    # The default unlevered cost of capital is the CAPM with the unlevered beta.
    default = models_module.get_adjusted_present_value(rounding=10)
    assert (
        default.xs("Unlevered Cost of Capital", level=1)
        .iloc[:, 0]
        .between(0, 0.3)
        .all()
    )


def test_get_fama_french_cost_of_equity(models_module, monkeypatch):
    from financetoolkit.performance import performance_model  # noqa: PLC0415

    days = pd.period_range("2015-01-01", "2023-06-30", freq="D")
    rng = np.random.default_rng(0)
    factors = pd.DataFrame(
        rng.normal(0.0003, 0.01, (len(days), 3)),
        index=days,
        columns=["Mkt-RF", "SMB", "HML"],
    )
    factors["RF"] = 0.0001
    monkeypatch.setattr(
        performance_model,
        "obtain_fama_and_french_dataset",
        lambda region="United States": factors,
    )

    result = models_module.get_fama_french_cost_of_equity(window=24, rounding=10)
    aapl = result.loc["AAPL"]
    period = aapl.columns[-2]
    expected = aapl.loc["Risk Free Rate", period] + sum(
        aapl.loc[f"{factor} Beta", period] * aapl.loc[f"{factor} Premium", period]
        for factor in ["Mkt-RF", "SMB", "HML"]
    )
    assert aapl.loc["Cost of Equity", period] == pytest.approx(expected)
    # The premiums are the yearly averages of the monthly factors up to the period end.
    assert aapl.loc["Mkt-RF Premium"].notna().all()
    with pytest.raises(InvalidArgumentError):
        models_module.get_fama_french_cost_of_equity(window=12)


# The year whose archive file is missing in _industry_betas_by_year.
MISSING_BETA_YEAR = 2021
# The year the current file in _industry_betas_by_year was published.
CURRENT_BETA_YEAR = 2023


def _industry_betas_by_year(region, year=None, failures=None):
    """Industry betas that differ per year published: 1 + year / 10000, and 2 in the current file."""
    if year == MISSING_BETA_YEAR:
        failures[f"betas{(year - 1) % 100:02d}"] = "Damodaran answered HTTP 404"
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "Unlevered beta corrected for cash": [
                2.0 if year is None else 1 + year / 10000
            ],
            "Year Published": [year or CURRENT_BETA_YEAR],
        },
        index=["Computers/Peripherals"],
    )


def test_get_bottom_up_beta(models_module, monkeypatch, caplog):
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    companies = pd.DataFrame(
        {
            "Company Name": ["apple"],
            "Industry": ["Computers/Peripherals"],
            "Country": ["United States"],
            "Region": ["United States"],
        },
        index=["NasdaqGS:AAPL"],
    )
    monkeypatch.setattr(damodaran_model, "get_company_industries", lambda: companies)
    monkeypatch.setattr(
        damodaran_model,
        "get_industry_betas",
        _industry_betas_by_year,
    )

    result = models_module.get_bottom_up_beta(rounding=10)
    aapl = result.loc["AAPL"]
    years = [int(str(period)[:4]) for period in aapl.columns]
    published = pd.Series(
        [
            (
                np.nan
                if year == MISSING_BETA_YEAR
                else 2.0 if year >= CURRENT_BETA_YEAR else 1 + year / 10000
            )
            for year in years
        ],
        index=aapl.columns,
    )

    # Each year uses the betas published in its January: the archive file of the year before, and
    # the current file from the year it was published.
    pd.testing.assert_series_equal(
        aapl.loc["Industry Unlevered Beta"], published, check_names=False
    )
    assert MISSING_BETA_YEAR in years
    assert CURRENT_BETA_YEAR in years
    assert "betas20.xls (Damodaran answered HTTP 404)" in caplog.text
    relevered = aapl.loc["Industry Unlevered Beta"] * (
        1 + (1 - aapl.loc["Tax Rate"]) * aapl.loc["Debt to Equity"]
    )
    assert aapl.loc["Bottom-Up Beta"].dropna().to_numpy() == pytest.approx(
        relevered.dropna().to_numpy()
    )
    # Microsoft is not in the list given, so it has no bottom-up beta.
    assert result.loc["MSFT"].loc["Bottom-Up Beta"].isna().all()
    assert "MSFT could not be found" in caplog.text
    with pytest.raises(InvalidArgumentError):
        models_module.get_bottom_up_beta(region="Mars")


def _synthetic_estimates():
    """Consensus EPS growing 10% a year from 2015, with a range of 20% around it."""
    years = pd.period_range("2015", "2027", freq="Y")
    rows = {}
    for ticker, base in {"AAPL": 3.0, "MSFT": 5.0}.items():
        average = [base * 1.1**year for year in range(len(years))]
        rows[(ticker, "Estimated EPS Average")] = average
        rows[(ticker, "Estimated EPS High")] = [value * 1.1 for value in average]
        rows[(ticker, "Estimated EPS Low")] = [value * 0.9 for value in average]
        rows[(ticker, "Number of Analysts EPS")] = [20.0] * len(years)
    return pd.DataFrame(rows, index=years).T


def test_implied_cost_of_capital_methods(models_module, monkeypatch):
    from financetoolkit.models.valuation import easton_model  # noqa: PLC0415

    monkeypatch.setattr(
        models_module, "_analyst_estimates", _synthetic_estimates(), raising=False
    )
    rates = {
        method: models_module.get_implied_cost_of_capital(
            method=method, target_return_on_equity=0.2, rounding=10
        )
        for method in [
            "easton",
            "gebhardt_lee_swaminathan",
            "claus_thomas",
            "ohlson_juettner_nauroth",
            "gordon",
        ]
    }
    average = models_module.get_implied_cost_of_capital(
        method="average", target_return_on_equity=0.2, rounding=10
    )

    # The Gordon rate is next year's estimate over the price at the period end.
    price = models_module._period_prices()
    estimate = _synthetic_estimates().loc[
        ("AAPL", "Estimated EPS Average"), pd.Period("2021", "Y")
    ]
    assert rates["gordon"].loc["AAPL", pd.Period("2020", "Y")] == pytest.approx(
        estimate / price.loc["AAPL", pd.Period("2020", "Y")]
    )
    for frame in rates.values():
        assert frame.loc[:, "2020":"2022"].notna().all().all()
        assert frame.loc[:, "2020":"2022"].gt(0).all().all()
    stacked = pd.concat(rates.values())
    assert average.loc[:, "2020":"2022"].to_numpy() == pytest.approx(
        stacked.groupby(level=0)
        .mean()
        .reindex(average.index)
        .loc[:, "2020":"2022"]
        .to_numpy()
    )
    # The default target is each company's own median return on equity, from three years of history.
    assert (
        models_module.get_implied_cost_of_capital(method="gebhardt_lee_swaminathan")
        .loc[:, "2020":"2022"]
        .isna()
        .all()
        .all()
    )
    assert easton_model.REAL_RISK_FREE_RATE == 0.03
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_implied_cost_of_capital(method="fama_french")


def test_get_frankel_lee_value(models_module, monkeypatch):
    from financetoolkit.models.valuation import intrinsic_model  # noqa: PLC0415

    monkeypatch.setattr(
        models_module, "_analyst_estimates", _synthetic_estimates(), raising=False
    )
    result = models_module.get_frankel_lee_value(cost_of_equity=0.09, rounding=10)
    period = pd.Period("2021", "Y")
    row = result.loc["MSFT"]
    estimates = _synthetic_estimates().loc["MSFT"].loc["Estimated EPS Average"]

    expected = intrinsic_model.get_frankel_lee_value(
        row.loc["Book Value per Share", period],
        estimates[pd.Period("2022", "Y")],
        estimates[pd.Period("2023", "Y")],
        estimates[pd.Period("2024", "Y")],
        row.loc["Payout Ratio", period],
        0.09,
    )
    assert row.loc["Intrinsic Value", period] == pytest.approx(expected)
    assert row.loc["Value to Price", period] == pytest.approx(
        expected / row.loc["Share Price", period]
    )
    assert row.loc["Cost of Equity", period] == 0.09


def test_get_equity_duration(models_module):
    duration = models_module.get_equity_duration()

    # The first year has no year before it; the others are a few decades at most.
    assert duration.loc[:, "2021":"2022"].notna().all().all()
    assert duration.loc[:, "2021":"2022"].stack().between(5, 60).all()
    with pytest.raises(InvalidArgumentError):
        models_module.get_equity_duration(forecast_years=0)


def test_get_analyst_forecast_dispersion(models_module, monkeypatch):
    estimates = _synthetic_estimates()
    estimates.loc[("AAPL", "Number of Analysts EPS"), pd.Period("2027", "Y")] = 2
    monkeypatch.setattr(models_module, "_analyst_estimates", estimates, raising=False)

    dispersion = models_module.get_analyst_forecast_dispersion()
    thin = models_module.get_analyst_forecast_dispersion(min_analysts=3)

    assert dispersion.loc[:, "2020":].stack().to_numpy() == pytest.approx(0.2)
    # The estimates beyond the end date are kept: they are the forecasts.
    assert pd.Period("2027", "Y") in dispersion.columns
    assert pd.isna(thin.loc["AAPL", pd.Period("2027", "Y")])


def test_get_analyst_forecast_dispersion_of_revenue_and_ebitda(
    models_module, monkeypatch
):
    estimates = _synthetic_estimates()
    for ticker in ("AAPL", "MSFT"):
        average = estimates.loc[(ticker, "Estimated EPS Average")] * 100
        for name, spread in {"Revenue": 0.05, "EBITDA": 0.15}.items():
            estimates.loc[(ticker, f"Estimated {name} Average"), :] = average
            estimates.loc[(ticker, f"Estimated {name} High"), :] = average * (
                1 + spread
            )
            estimates.loc[(ticker, f"Estimated {name} Low"), :] = average * (1 - spread)
        estimates.loc[(ticker, "Number of Analysts Revenue"), :] = 10.0
    # Revenue and EBITDA count the revenue analysts, the EPS its own.
    estimates.loc[("AAPL", "Number of Analysts Revenue"), pd.Period("2027", "Y")] = 2
    monkeypatch.setattr(models_module, "_analyst_estimates", estimates, raising=False)

    revenue = models_module.get_analyst_forecast_dispersion(item="revenue")
    ebitda = models_module.get_analyst_forecast_dispersion(
        item="ebitda", min_analysts=3
    )
    eps = models_module.get_analyst_forecast_dispersion(min_analysts=3)

    assert revenue.loc[:, "2020":].stack().to_numpy() == pytest.approx(0.1)
    assert ebitda.loc["MSFT", "2020":].to_numpy() == pytest.approx(0.3)
    assert pd.isna(ebitda.loc["AAPL", pd.Period("2027", "Y")])
    assert eps.loc["AAPL", pd.Period("2027", "Y")] == pytest.approx(0.2)
    with pytest.raises(InvalidArgumentError):
        models_module.get_analyst_forecast_dispersion(item="ebit")


def test_get_analyst_growth_forecast(models_module, monkeypatch):
    estimates = _synthetic_estimates()
    monkeypatch.setattr(models_module, "_analyst_estimates", estimates, raising=False)

    forecast = models_module.get_analyst_growth_forecast(rounding=10)

    # The estimates after the last reported year (2023) grow 10% a year; the short-term
    # growth runs from the reported EPS to the first of them.
    eps_2024 = estimates.loc[("AAPL", "Estimated EPS Average"), pd.Period("2024", "Y")]
    reported = models_module._income_statement.loc[("AAPL", "EPS"), "2023"]
    assert forecast.loc["AAPL", "Last Reported Period"] == "2023"
    assert forecast.loc["AAPL", "Furthest Period"] == "2027"
    assert forecast.loc["AAPL", "Short-Term Growth"] == pytest.approx(
        eps_2024 / reported - 1
    )
    assert forecast["Long-Term Growth"].to_numpy() == pytest.approx(0.1)


def test_get_value_score_ranks_the_cheapest_highest():
    items = growing_company()
    items = {
        row: {"A": values["A"], "B": values["A"], "C": values["A"]}
        for row, values in items.items()
    }
    items["Total Shareholder Equity"] = {
        "A": growing(600),
        "B": growing(300),
        "C": growing(100),
    }
    items["EBITDA"] = {ticker: growing(60) for ticker in "ABC"}
    items["Dividends Paid"] = {ticker: growing(-5) for ticker in "ABC"}
    items["Common Stock Purchased"] = {ticker: growing(-5) for ticker in "ABC"}
    items["Common Stock Issued"] = {ticker: growing(1) for ticker in "ABC"}
    items["Minority Interest"] = {ticker: [0.0] * QUARTERS for ticker in "ABC"}
    items["Preferred Stock"] = {ticker: [0.0] * QUARTERS for ticker in "ABC"}
    models = synthetic_models(items)
    models._period_prices = lambda: pd.DataFrame(
        {"A": 50.0, "B": 100.0, "C": 200.0},
        index=models._balance_sheet_statement.columns,
    ).T

    scores = models.get_value_score()
    value_score = scores.xs("Value Score", level=1)

    # The same company at a quarter and a half of C's price is the cheapest on every yield.
    assert (value_score.loc["A"] > value_score.loc["B"]).all()
    assert (value_score.loc["B"] > value_score.loc["C"]).all()
    assert "Shareholder Yield" in scores.index.get_level_values(1)


def test_get_accrual_components(recorder, models_module):
    recorder.capture(models_module.get_accrual_components())


def test_accrual_components_add_up_to_the_total_accruals(models_module):
    components = models_module.get_accrual_components(rounding=10)
    for ticker in ("AAPL", "MSFT"):
        rows = components.loc[ticker]
        assert (
            rows.loc["Change in Working Capital"]
            + rows.loc["Change in Net Non-Current Operating Assets"]
            + rows.loc["Change in Net Financial Assets"]
        ).to_numpy() == pytest.approx(rows.loc["Total Accruals"].to_numpy())


def test_get_accounting_conservatism(recorder, models_module):
    recorder.capture(models_module.get_accounting_conservatism())
    recorder.capture(models_module.get_accounting_conservatism(years=1))


def test_get_benford_score(recorder, models_module):
    recorder.capture(models_module.get_benford_score())


def test_get_earnings_consistency(recorder, models_module):
    recorder.capture(models_module.get_earnings_consistency())
    recorder.capture(models_module.get_earnings_consistency(window=2, diluted=False))


def test_get_earnings_attributes_leuz(recorder, models_module):
    recorder.capture(models_module.get_earnings_attributes(method="leuz", window=3))
    with pytest.raises(InvalidArgumentError):
        models_module.get_earnings_attributes(method="dechow")


def test_get_merton_distance_to_default_methods(recorder, models_module):
    for method in ("iterative", "naive", "black_cox", "creditgrades"):
        recorder.capture(models_module.get_merton_distance_to_default(method=method))


def test_merton_methods_follow_their_models(models_module):
    merton = models_module.get_merton_distance_to_default(rounding=10)
    black_cox = models_module.get_merton_distance_to_default(
        method="black_cox", rounding=10
    )
    naive = models_module.get_merton_distance_to_default(method="naive", rounding=10)
    period = merton.columns[-2]
    rows = merton.loc["AAPL", period]

    # Default at the first passage is at least as likely as default at the horizon.
    assert (
        black_cox.loc[("AAPL", "Probability of Default"), period]
        >= rows["Probability of Default"]
    )
    assert black_cox.loc[("AAPL", "Asset Value"), period] == pytest.approx(
        rows["Asset Value"]
    )
    assert rows["Expected Loss"] == pytest.approx(
        rows["Probability of Default"] * (1 - rows["Recovery Rate"]), abs=1e-9
    )
    # Bharath and Shumway's asset value is the equity plus the default point.
    assert naive.loc[("AAPL", "Asset Value"), period] == pytest.approx(
        rows["Equity Value"] + rows["Default Point"]
    )

    with pytest.raises(InvalidArgumentError):
        models_module.get_merton_distance_to_default(method="kmv")


def test_altman_rating_equivalents(models_module):
    emerging = models_module.get_altman_z_score(method="emerging", rating=True)
    scores = emerging.xs("Altman Z-Score", level=1).iloc[:, -1].astype(float)
    ratings = emerging.xs("Rating Equivalent", level=1).iloc[:, -1]

    for ticker, score in scores.dropna().items():
        assert ratings[ticker] == credit_model.get_altman_rating_equivalent(score)

    non_manufacturing = models_module.get_altman_z_score(
        method="non-manufacturing", rating=True
    )
    assert (
        non_manufacturing.xs("Rating Equivalent", level=1).iloc[:, -1].tolist()
        == ratings.tolist()
    )
    with pytest.raises(InvalidArgumentError):
        models_module.get_altman_z_score(rating=True)


def test_get_organization_capital(recorder, constraints_module):
    recorder.capture(constraints_module.get_organization_capital())


def test_organization_capital_without_inflation_builds_up_the_expenses(models_module):
    result = models_module.get_organization_capital(
        inflation_adjusted=False, rounding=8
    )
    expenses = result.loc[("AAPL", "Selling, General and Administrative Expenses")]
    capital = result.loc[("AAPL", "Organization Capital")]

    assert capital.iloc[0] == pytest.approx(expenses.iloc[0] / 0.25)
    assert capital.iloc[1] == pytest.approx(0.85 * capital.iloc[0] + expenses.iloc[1])


def test_organization_capital_is_nan_without_the_price_index(
    models_module, monkeypatch, caplog
):
    from financetoolkit.economics.sources import bis_model  # noqa: PLC0415

    monkeypatch.setattr(
        bis_model, "get_consumer_prices", lambda *args, **kwargs: pd.DataFrame()
    )
    result = models_module.get_organization_capital()

    assert result.loc[("AAPL", "Organization Capital")].isna().all()
    assert "consumer price index could not be retrieved" in caplog.text


def test_organization_capital_rejects_a_depreciation_rate_outside_zero_and_one(
    models_module,
):
    with pytest.raises(InvalidArgumentError, match="depreciation_rate"):
        models_module.get_organization_capital(depreciation_rate=1.5)


def test_get_economic_value_added_momentum(recorder, models_module):
    momentum = models_module.get_economic_value_added(method="momentum", rounding=15)
    recorder.capture(momentum.round(4))

    aapl = momentum.loc["AAPL"]
    # The change in EVA from 2021 to 2022 over the revenue of 2021.
    assert aapl.loc["Economic Value Added Momentum", "2022"] == pytest.approx(
        (
            aapl.loc["Economic Value Added", "2022"]
            - aapl.loc["Economic Value Added", "2021"]
        )
        / aapl.loc["Prior Revenue", "2022"]
    )
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_economic_value_added(method="cash_value_added")


def test_get_normalized_earnings(recorder, models_module):
    for method in ("margin", "return_on_capital", "average"):
        recorder.capture(models_module.get_normalized_earnings(method=method, window=3))

    margin = models_module.get_normalized_earnings(window=3, rounding=15).loc["MSFT"]
    margins = margin.loc["Operating Income"] / margin.loc["Revenue"]
    assert margin.loc["Normalized Operating Income", "2022"] == pytest.approx(
        margins.loc["2020":"2022"].mean() * margin.loc["Revenue", "2022"]
    )
    with pytest.raises(InvalidArgumentError, match="window"):
        models_module.get_normalized_earnings(window=1)


def test_get_lintner_dividend_model(models_module):
    # Four years of statements give three dividend changes, too few for the fit.
    lintner = models_module.get_lintner_dividend_model()

    assert list(lintner.index) == ["AAPL", "MSFT"]
    assert lintner["Observations"].tolist() == [3, 3]
    assert lintner["Speed of Adjustment"].isna().all()


def test_lintner_dividend_model_says_it_needs_more_years(models_module, caplog):
    from financetoolkit.mcp_server.registry.diagnostics_model import (  # noqa: PLC0415
        MISSING_DATA_PATTERN,
    )

    caplog.set_level("WARNING", logger="financetoolkit")

    models_module.get_lintner_dividend_model()

    message = (
        "No Lintner dividend model data is available for AAPL, MSFT: its three coefficients "
        "are fitted on the yearly changes of the dividends and need 4 years of them with the "
        "earnings. There are 3 for each. Pass an earlier start_date."
    )
    assert message in caplog.messages
    # Words the MCP server passes on as a note beside the answer.
    assert MISSING_DATA_PATTERN.search(message)


def _dividend_models(lookback_start):
    """
    Yearly statements of 2022 to 2024 of a company paying 0.25 per share every quarter, with
    daily data from 1 July 2023 to the end of 2024 and a year before that from lookback_start.
    """
    models = synthetic_models({"Total Assets": {"A": [1000.0] * 3}}, quarterly=False)
    days = pd.period_range(lookback_start, "2024-12-31", freq="D")
    paid = np.where(
        (days.day == 15) & np.isin(days.month, [2, 5, 8, 11]),
        0.25,
        0.0,  # noqa: PLR2004
    )
    lookback = pd.DataFrame({("Dividends", "A"): paid}, index=days)
    daily = lookback.loc["2023-07-01":]
    models._historical_data = {
        "daily": daily,
        "lookback": lookback,
        "yearly": pd.DataFrame(
            {
                ("Dividends", "A"): daily[("Dividends", "A")]
                .groupby(daily.index.asfreq("Y"))
                .sum()
            }
        ),
    }
    return models


def test_dividends_of_the_first_year_come_from_before_the_start_date():
    # 2023 is half covered by the daily data from July; the lookback from January completes it.
    dividends = _dividend_models("2023-01-01")._complete_period_dividends()
    assert dividends["A"].to_dict() == {
        pd.Period("2023", "Y"): 1.0,
        pd.Period("2024", "Y"): 1.0,
    }

    # Without a full year before the start date, the half year is left out rather than
    # valued at half its dividends.
    dividends = _dividend_models("2023-03-01")._complete_period_dividends()
    assert dividends["A"].to_dict() == {pd.Period("2024", "Y"): 1.0}


def test_methods_without_rounding(models_module, monkeypatch):
    # A Toolkit without rounding (the MCP server builds one) keeps the full precision.
    monkeypatch.setattr(models_module, "_rounding", None)

    lintner = models_module.get_lintner_dividend_model()
    capital = models_module.get_weighted_average_cost_of_capital(transform="diff")
    decomposition = models_module.get_nissim_penman_decomposition(transform="diff")

    assert list(lintner.index) == ["AAPL", "MSFT"]
    assert not capital.empty
    assert not decomposition.empty


def test_get_competitive_advantage_period(recorder, models_module):
    periods = models_module.get_reverse_discounted_cash_flow(
        method="competitive_advantage_period",
        weighted_average_cost_of_capital=0.08,
        growth_rate=0.1,
    )
    recorder.capture(periods)

    assert periods["Competitive Advantage Period"].between(0, 100).all()
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_reverse_discounted_cash_flow(method="years")


def test_get_economic_profit_valuation(recorder, models_module):
    valuation = models_module.get_intrinsic_valuation(
        cash_flow_type="Economic Profit",
        growth_rate=0.05,
        perpetual_growth_rate=0.02,
        weighted_average_cost_of_capital=0.10,
    )
    recorder.capture(valuation)

    assert valuation.loc[("AAPL", "Enterprise Value")].iloc[0] == pytest.approx(
        valuation.loc[
            [
                ("AAPL", "Invested Capital"),
                ("AAPL", "Present Value of Economic Profits"),
                ("AAPL", "Present Value of Continuing Value"),
            ]
        ]
        .iloc[:, 0]
        .sum(),
        rel=1e-6,
    )
    with pytest.raises(InvalidArgumentError, match="own continuing value"):
        models_module.get_intrinsic_valuation(
            cash_flow_type="Economic Profit", historical=True
        )


def test_get_relative_valuation(recorder, models_module):
    for method in ("price_to_earnings", "price_to_book", "price_to_sales"):
        recorder.capture(
            models_module.get_relative_valuation(method=method, growth_years=1)
        )

    # Two companies are too few for a fit with three fundamentals and an intercept.
    valuation = models_module.get_relative_valuation(growth_years=1)
    assert valuation.loc[("Regression", "Observations")].max() == 2  # noqa: PLR2004
    assert valuation.loc[("AAPL", "Predicted Price-to-Earnings")].isna().all()
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        models_module.get_relative_valuation(method="ev_to_ebitda")


def _synthetic_rating_table():
    import pandas as pd  # noqa: PLC0415

    bounds = [-100000, 0.8, 1.5, 2.5, 4.25, 8.5]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "Firm Type": firm_type,
                    "Lower": [bound * scale for bound in bounds],
                    "Upper": [bound * scale for bound in bounds[1:]] + [100000],
                    "Rating": ["D", "CCC", "B", "BBB", "A", "AAA"],
                    "Default Spread": [0.19, 0.09, 0.03, 0.011, 0.008, 0.004],
                }
            )
            for firm_type, scale in (("Large", 1), ("Small", 1.5), ("Financial", 0.3))
        ]
    )


def test_get_weighted_average_cost_of_capital_market_debt(
    recorder, models_module, monkeypatch
):
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    monkeypatch.setattr(
        damodaran_model, "get_synthetic_rating_table", _synthetic_rating_table
    )
    wacc = models_module.get_weighted_average_cost_of_capital(
        debt_value="market", debt_maturity=7, rounding=15
    )
    recorder.capture(wacc.round(4))

    rating = models_module.get_synthetic_credit_rating(rounding=15)
    msft = wacc.loc["MSFT"]
    cost = rating.loc[("MSFT", "Pre-tax Cost of Debt"), "2021"]
    interest = models_module._income_statement.loc[("MSFT", "Interest Expense"), "2021"]
    debt = models_module._balance_sheet_statement.loc[("MSFT", "Total Debt"), "2021"]
    assert msft.loc["Cost of Debt", "2021"] == pytest.approx(cost)
    assert msft.loc["Market Value Debt", "2021"] == pytest.approx(
        abs(interest) * (1 - (1 + cost) ** -7) / cost + debt / (1 + cost) ** 7
    )
    with pytest.raises(InvalidArgumentError, match="debt_value must be one of"):
        models_module.get_weighted_average_cost_of_capital(debt_value="face")


def test_get_optimal_capital_structure(recorder, models_module, monkeypatch):
    from financetoolkit.models.valuation import damodaran_model  # noqa: PLC0415

    monkeypatch.setattr(
        damodaran_model, "get_synthetic_rating_table", _synthetic_rating_table
    )
    structure = models_module.get_optimal_capital_structure(market_risk_premium=0.05)
    recorder.capture(structure)

    for ticker in ("AAPL", "MSFT"):
        wacc = structure.loc[ticker, "Weighted Average Cost of Capital"]
        assert structure.loc[ticker, "Optimal"].sum() == 1
        assert structure.loc[ticker, "Optimal"].idxmax() == wacc.idxmin()
    assert structure.loc[("AAPL", 0.0), "Cost of Equity"] == pytest.approx(
        structure.loc[("AAPL", 0.0), "Weighted Average Cost of Capital"]
    )
    with pytest.raises(InvalidArgumentError, match="firm_type must be one of"):
        models_module.get_optimal_capital_structure(firm_type="tiny")


@pytest.mark.parametrize(
    ("quarters", "trailing", "warned"),
    [
        (["2024Q2", "2024Q4", "2025Q2", "2025Q4"], None, "NESN.SW (6 months)"),
        (["2024Q1", "2024Q4", "2025Q1", "2025Q3"], None, "NESN.SW (6 months)"),
        (["2024Q2", "2024Q4", "2025Q2", "2025Q4"], 2, None),
        ([f"{y}Q{q}" for y in (2024, 2025) for q in range(1, 5)], None, None),
    ],
    ids=["half-yearly", "irregular", "trailing", "quarterly"],
)
def test_a_company_reporting_less_often_than_its_quarterly_columns_is_said(
    caplog, quarters, trailing, warned
):
    from types import SimpleNamespace

    from financetoolkit.mcp_server.registry.diagnostics_model import (
        MISSING_DATA_PATTERN,
    )
    from financetoolkit.models.models_controller import Models

    columns = pd.period_range("2024Q1", "2025Q4", freq="Q")
    statement = pd.DataFrame(
        [
            [1.0 if str(column) in quarters else np.nan for column in columns],
            # AAPL reports every quarter.
            [1.0] * len(columns),
        ],
        index=pd.MultiIndex.from_tuples(
            [("NESN.SW", "Interest Expense"), ("AAPL", "Interest Expense")]
        ),
        columns=columns,
    )
    models = SimpleNamespace(_quarterly=True, _cash_flow_statement=statement)

    with caplog.at_level("WARNING"):
        Models._capital_asset_pricing_inputs(
            models,
            pd.Series(0.04, index=columns),
            pd.Series(0.02, index=columns),
            0.05,
            trailing,
        )

    messages = [
        record.getMessage()
        for record in caplog.records
        if "cover more than a quarter" in record.getMessage()
    ]
    if warned is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert warned in messages[0] and "AAPL" not in messages[0]
        assert MISSING_DATA_PATTERN.search(messages[0])


def test_a_dividend_model_without_dividend_growth_says_why(
    models_module, monkeypatch, caplog
):
    growth = models_module._dividend_growth()
    monkeypatch.setattr(
        models_module, "_dividend_growth", lambda: growth * float("nan")
    )

    with caplog.at_level("WARNING"):
        models_module.get_h_model()
        models_module.get_two_stage_dividend_discount_model()

    message = (
        f"No dividend growth for {', '.join(models_module._tickers)}, the default high "
        "growth rate"
    )
    assert caplog.text.count(message) == 2


def test_scores_for_non_financial_companies_name_the_financial_ones(
    test_toolkit, caplog
):
    models = test_toolkit.models
    caplog.set_level("WARNING", logger="financetoolkit")

    # Both report a cost of goods sold and have no profile, so neither is named.
    models.get_altman_z_score()
    assert "is meant for non-financial companies" not in caplog.text

    # A bank by the industry of its profile is named, also with a cost of goods sold.
    models = test_toolkit.models
    models._profile_source = PROFILE.replace(
        "Software - Infrastructure", "Banks - Diversified"
    )
    for method, score in [
        (models.get_altman_z_score, "Altman Z-Score"),
        (models.get_zmijewski_score, "Zmijewski Score"),
        (models.get_springate_score, "Springate Score"),
        (models.get_grover_score, "Grover Score"),
        (models.get_taffler_z_score, "Taffler Z-Score"),
        (models.get_beneish_m_score, "Beneish M-Score"),
        (models.get_montier_c_score, "Montier C-Score"),
    ]:
        caplog.clear()
        method()
        assert f"The {score} is meant for non-financial companies" in caplog.text, score
        assert "says little about MSFT (by the industry" in caplog.text, score
        assert "AAPL" not in caplog.text.split("says little about")[1], score


def test_latest_rate_names_an_earlier_period(models_module, caplog):
    balance = models_module._balance_sheet_statement
    periods = balance.columns
    rates = pd.DataFrame(0.08, index=models_module._tickers, columns=periods)
    # MSFT has no rate for its latest period with a balance sheet, so the one before is used.
    rates.loc["MSFT", periods[-1]] = np.nan
    caplog.set_level("WARNING", logger="financetoolkit")

    latest = models_module._latest_rate(rates, "weighted average cost of capital")

    assert latest.to_dict() == {"AAPL": 0.08, "MSFT": 0.08}
    assert (
        f"MSFT has none for {periods[-1]}, so its default is that of {periods[-2]} "
        "(0.0800)" in caplog.text
    )
    assert "AAPL has none" not in caplog.text

    # A rate for every latest period is the rate of today, without a warning.
    caplog.clear()
    models_module._latest_rate(rates.fillna(0.07), "weighted average cost of capital")
    assert "is not available" not in caplog.text


def _company_with_changing_growth(length):
    """The growing company with a growth that changes per item and period, with every item it lacks."""
    starts = {
        row: values["A"][0]
        for row, values in growing_company().items()
        if row != "Weighted Average Shares Diluted"
    } | {
        "Total Equity": 500,
        "Total Shareholder Equity": 490,
        "Preferred Stock": 5,
        "Net Receivables": 40,
        "Prepaids": 5,
        "Accounts Payable": 30,
        "Gross Property, Plant and Equipment": 450,
        "Interest Expense": 4,
        "Selling, General and Administrative Expenses": 30,
        "Change in Working Capital": -3,
        "Dividends Paid": -5,
        "Common Stock Issued": 1,
        "Long Term Debt Issued": 1,
        "Weighted Average Shares": 10,
        "Weighted Average Shares Diluted": 10,
        "EPS": 2.5,
        "EPS Diluted": 2.4,
    }
    periods = np.arange(length)
    return {
        row: {"A": start * GROWTH**periods * (1 + 0.1 * np.sin(1.3 * periods + number))}
        for number, (row, start) in enumerate(starts.items())
    }


def _with_unreported_periods(items, quarterly, unreported):
    """
    The models of a company on its own, whose statements leave out the periods it did not report,
    and those of the same company next to one that did report them, where they are empty.
    """
    result = []
    for left_out in (True, False):
        models = synthetic_models(items, quarterly=quarterly)
        models._period_prices = lambda models=models: pd.DataFrame(
            100.0, index=models._tickers, columns=models._income_statement.columns
        )
        statement = models._income_statement
        unreported = pd.PeriodIndex(unreported, freq=statement.columns.freq)
        reported = ~statement.columns.isin(unreported)
        statement = statement.loc[:, reported]
        if not left_out:
            statement = statement.reindex(columns=models._income_statement.columns)
        models._income_statement = statement
        models._balance_sheet_statement = statement
        models._cash_flow_statement = statement
        result.append(models)
    return result


UNREPORTED_PERIODS = {
    "a year": (False, ["2020"]),
    "a quarter": (True, ["2021Q2"]),
    "half-yearly": (
        True,
        [f"{year}Q{quarter}" for year in range(2019, 2025) for quarter in (1, 3)],
    ),
}


@pytest.mark.parametrize("unreported", UNREPORTED_PERIODS)
@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("get_accrual_components", {}),
        ("get_accrual_quality", {"window": 5}),
        ("get_accrual_quality", {"method": "mcnichols", "window": 7}),
        ("get_accounting_conservatism", {"years": 1}),
        ("get_accruals_ratio", {}),
        ("get_beneish_m_score", {}),
        ("get_earnings_consistency", {"window": 3}),
        ("get_capitalized_research_and_development", {"amortization_years": 2}),
        ("get_cash_flow_return_on_investment", {}),
        ("get_dechow_f_score", {}),
        ("get_discretionary_accruals", {}),
        ("get_earnings_attributes", {"window": 3}),
        ("get_earnings_attributes", {"method": "leuz", "window": 3}),
        ("get_fundamental_growth_rate", {}),
        ("get_graham_criteria", {}),
        ("get_montier_c_score", {}),
        ("get_ohlson_o_score", {}),
        ("get_owner_earnings", {"method": "greenwald"}),
        ("get_piotroski_score", {}),
        ("get_return_on_incremental_invested_capital", {}),
        ("get_return_on_incremental_invested_capital", {"years": 2}),
        ("get_rule_of_40", {}),
        ("get_sustainable_growth_rate", {}),
    ],
)
def test_a_company_scores_the_same_on_its_own_as_next_to_others(
    method, arguments, unreported
):
    """
    A period that a company does not report is left out of its statements when it is on its own
    and empty next to a company that does report it, which must not change its results.
    """
    quarterly, periods = UNREPORTED_PERIODS[unreported]
    alone, next_to_others = _with_unreported_periods(
        _company_with_changing_growth(24 if quarterly else 20), quarterly, periods
    )

    result = getattr(alone, method)(**arguments).astype(float)
    expected = getattr(next_to_others, method)(**arguments).astype(float)

    # On its own a half-yearly reporter has no trailing year, so some results are empty.
    assert unreported == "half-yearly" or result.notna().any(axis=None)
    pd.testing.assert_frame_equal(result, expected.reindex(columns=result.columns))


def test_a_missing_year_is_not_taken_for_a_year_of_growth():
    # Revenue of 100, 110, a year that is not reported, 132 and 165.
    alone, _ = _with_unreported_periods(
        {
            "Revenue": {"A": [100, 110, 120, 132, 165]},
            "Free Cash Flow": {"A": [10, 11, 12, 13.2, 16.5]},
        },
        quarterly=False,
        unreported=["2012"],
    )
    score = alone.get_rule_of_40().loc["A"]

    assert score.loc["Revenue Growth", "2011"] == pytest.approx(0.1)
    # 132 / 110 - 1 = 20% is the growth of two years.
    assert np.isnan(score.loc["Revenue Growth", "2013"])
    assert np.isnan(score.loc["Rule of 40 Score", "2013"])
    # The margin needs no earlier year, and 2014 has its year before again: 165 / 132 - 1.
    assert score.loc["Free Cash Flow Margin", "2013"] == pytest.approx(0.1)
    assert score.loc["Revenue Growth", "2014"] == pytest.approx(0.25)
    assert score.loc["Rule of 40 Score", "2014"] == pytest.approx(0.35)


def test_a_missing_quarter_keeps_the_invested_capital_of_a_year_before():
    # An invested capital of 150 in 2019Q1 that grows by 10 a quarter, without 2020Q2.
    quarters = 16
    items = _company_with_changing_growth(quarters)
    items["Total Equity"] = {"A": [100.0 + 10 * quarter for quarter in range(quarters)]}
    items["Total Debt"] = {"A": [50.0] * quarters}
    items["Cash and Short Term Investments"] = {"A": [0.0] * quarters}
    alone, _ = _with_unreported_periods(items, quarterly=True, unreported=["2020Q2"])

    # The opening capital of the year to 2020Q4 is that of 2019Q4, 150 + 3 * 10. Four reported
    # quarters back is 2019Q3, with 170.
    growth = alone.get_fundamental_growth_rate().loc["A"]
    assert growth.loc["Invested Capital", "2020Q4"] == pytest.approx(180)

    # Up to 2021Q4 the opening capital grew from 180 in 2019Q4 to 220 in 2020Q4.
    incremental = alone.get_return_on_incremental_invested_capital().loc["A"]
    assert incremental.loc["Invested Capital", "2021Q4"] == pytest.approx(220)
    assert incremental.loc["Change in Invested Capital", "2021Q4"] == pytest.approx(40)
    # Over two years up to 2022Q2 it grew from 160 in 2019Q2 to 240 in 2021Q2, which does not
    # need the missing quarter in between.
    incremental = alone.get_return_on_incremental_invested_capital(years=2).loc["A"]
    assert incremental.loc["Change in Invested Capital", "2022Q2"] == pytest.approx(80)


def test_a_missing_year_of_research_and_development_leaves_its_asset_out():
    # Written off over two years, the asset holds this year's expense and half of last year's,
    # and the amortization is half of each of the two years before.
    alone, _ = _with_unreported_periods(
        _company_with_changing_growth(6)
        | {"Research and Development Expenses": {"A": [100, 60, 50, 80, 40, 20]}},
        quarterly=False,
        unreported=["2012"],
    )
    capitalized = alone.get_capitalized_research_and_development(
        amortization_years=2
    ).loc["A"]

    # 2015: 20 + 40 / 2 = 40 and (40 + 80) / 2 = 60, while 2013 and 2014 need the missing 2012.
    assert capitalized.loc["Research Asset", "2015"] == pytest.approx(40)
    amortization = capitalized.loc["Amortization of Research Asset"]
    assert amortization["2015"] == pytest.approx(60)
    assert amortization[["2013", "2014"]].isna().all()


def test_the_residual_income_after_a_missing_year_has_no_beginning_book_value():
    balance = pd.read_pickle("tests/datasets/balance_dataset.pickle")
    equity = balance.loc[("MSFT", "Total Shareholder Equity")]
    models = _offline_toolkit().models
    models._balance_sheet_statement = models._balance_sheet_statement.drop(
        columns=pd.Period("2021", "Y")
    )

    book_value = models.get_residual_income(market_risk_premium=0.05).loc[
        ("MSFT", "Book Value of Equity")
    ]

    assert np.isnan(book_value["2022"])
    assert book_value["2023"] == pytest.approx(equity["2022"])


def test_the_mohanram_score_compares_calendar_years():
    # Its signals compare a company with the median of the others, so it takes several.
    rng = np.random.default_rng(3)
    items = {
        row: {
            ticker: list(values["A"] * rng.uniform(0.8, 1.2, len(values["A"])))
            for ticker in "ABC"
        }
        for row, values in _company_with_changing_growth(20).items()
    }
    left_out, empty = _with_unreported_periods(items, False, ["2020"])

    result = left_out.get_mohanram_g_score()
    assert result["2022"].notna().any(axis=None)
    pd.testing.assert_frame_equal(result, empty.get_mohanram_g_score()[result.columns])


def test_the_quality_score_compares_calendar_years(monkeypatch):
    from financetoolkit.models.quality import (  # noqa: PLC0415
        quality_controller,
        quality_model,
    )

    items = {
        row: {ticker: values["A"] * scale for scale, ticker in enumerate("ABC", 1)}
        for row, values in _company_with_changing_growth(8).items()
    }
    measures = []

    def keep_measures(components):
        measures.append(components)
        return components["Growth"]

    monkeypatch.setattr(quality_model, "get_quality_minus_junk", keep_measures)
    for models in _with_unreported_periods(items, False, ["2015"]):
        periods = models._income_statement.columns
        scores = pd.concat(
            {
                (ticker, score): pd.Series(1.0, index=periods)
                for ticker in "ABC"
                for score in ("Ohlson O-Score", "Altman Z-Score")
            }
        ).unstack()
        beta = pd.DataFrame(1.0, index=periods, columns=list("ABC"))
        monkeypatch.setattr(quality_controller, "get_beta", lambda *_, beta=beta: beta)
        models._benchmark_name = "Benchmark"
        models._within_historical_data = {
            "yearly": pd.DataFrame(
                columns=pd.MultiIndex.from_product([["Return"], [*"ABC", "Benchmark"]])
            )
        }
        models.get_ohlson_o_score = lambda scores=scores, **_: scores
        models.get_altman_z_score = lambda scores=scores, **_: scores
        models.get_quality_score(growth_years=2)

    alone, next_to_others = measures
    for component, name in [
        ("Growth", "Gross Margin"),
        ("Payout", "Low Equity Issuance"),
    ]:
        result = alone[component][name]
        assert result.notna().any(axis=None)
        pd.testing.assert_frame_equal(
            result, next_to_others[component][name][result.columns]
        )


def test_the_quality_score_leaves_out_years_that_are_not_reported(monkeypatch):
    """
    The five-year volatility and the changes of the quality score count calendar years, so a year
    no ticker reports gives the same scores whether its column is missing or empty.
    """
    company = _company_with_changing_growth(20)
    items = {
        row: {
            ticker: [
                value * (1 + 0.05 * position * (i % 3))
                for i, value in enumerate(values["A"])
            ]
            for position, ticker in enumerate(("A", "B", "C"))
        }
        for row, values in company.items()
    }
    scores = []
    for models in _with_unreported_periods(items, False, ["2020"]):
        columns = pd.period_range("2010", periods=20, freq="Y")
        days = pd.MultiIndex.from_product([columns, range(20)])
        noise = np.random.default_rng(1).normal(0, 0.1, (len(days), 4))
        models._within_historical_data = {
            "yearly": {
                "Return": pd.DataFrame(
                    noise, index=days, columns=["A", "B", "C", "Benchmark"]
                )
            }
        }
        models._benchmark_name = "Benchmark"
        zeros = pd.DataFrame(
            0.0,
            index=pd.MultiIndex.from_product(
                [["A", "B", "C"], ["Ohlson O-Score", "Altman Z-Score"]]
            ),
            columns=columns,
        )
        monkeypatch.setattr(
            models, "get_ohlson_o_score", lambda zeros=zeros, **_: zeros
        )
        monkeypatch.setattr(
            models, "get_altman_z_score", lambda zeros=zeros, **_: zeros
        )
        scores.append(models.get_quality_score().astype(float))

    alone, next_to_others = scores
    assert alone.notna().any(axis=None)
    pd.testing.assert_frame_equal(alone, next_to_others[alone.columns])


def test_monte_carlo_rates_that_work_for_no_company_are_refused(models_module):
    from financetoolkit.utilities.error_model import InvalidArgumentError

    with pytest.raises(InvalidArgumentError, match="below the perpetual growth rate"):
        models_module.get_monte_carlo_intrinsic_valuation(
            perpetual_growth_rate=0.09, weighted_average_cost_of_capital=0.05
        )


def test_monte_carlo_names_a_company_without_a_cash_flow(
    models_module, monkeypatch, caplog
):
    cash_flows = models_module._valuation_cash_flows(
        "Free Cash Flow to Firm", None
    ).copy()
    cash_flows.loc["MSFT"] = float("nan")
    monkeypatch.setattr(
        models_module, "_valuation_cash_flows", lambda *_: cash_flows, raising=False
    )

    result = models_module.get_monte_carlo_intrinsic_valuation(
        weighted_average_cost_of_capital=0.09
    )

    assert list(result.index) == ["AAPL"]
    assert "intrinsic value for MSFT, which is left out" in caplog.text

    cash_flows.loc["AAPL"] = float("nan")
    assert models_module.get_monte_carlo_intrinsic_valuation().empty
    assert "it has no cash flow" in caplog.text


def test_monte_carlo_with_rates_of_the_data_does_not_blame_the_call(
    models_module, monkeypatch
):
    # A company with a low beta: its own discount rate lies below the growth rate.
    monkeypatch.setattr(
        models_module,
        "_latest_weighted_average_cost_of_capital",
        lambda: pd.Series({"AAPL": 0.001, "MSFT": 0.001}),
        raising=False,
    )

    assert models_module.get_monte_carlo_intrinsic_valuation(
        perpetual_growth_rate=0.025
    ).empty


def test_monte_carlo_simulates_equal_mean_rates(models_module):
    # The draws with the discount rate above the growth rate still have a value.
    result = models_module.get_monte_carlo_intrinsic_valuation(
        perpetual_growth_rate=0.05,
        weighted_average_cost_of_capital=0.05,
        weighted_average_cost_of_capital_volatility=0.02,
    )

    assert result["Mean"].notna().all()
