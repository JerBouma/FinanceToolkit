"""Tests of the macro indicators derived from the Economics data: the credit impulse, PCE and annualized inflation,
the terms of trade, the house price ratios, corporate profits, the velocity of money and the real interest rate gap
to the natural rate."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Economics
from financetoolkit.cache.cache_controller import clear_active_cache
from financetoolkit.economics import (
    get_annualized_inflation_rate,
    get_credit_impulse,
    get_excess_money_growth,
    get_velocity_of_money,
)
from financetoolkit.economics.sources import (
    bea_model,
    bis_model,
    bls_model,
    gmdb_model,
    nyfed_model,
    oecd_model,
)
from financetoolkit.utilities.error_model import InvalidArgumentError


@pytest.fixture(autouse=True)
def isolate_from_the_active_cache():
    clear_active_cache()
    yield
    clear_active_cache()


def _quarters(start: str, values: list[float]) -> pd.Series:
    return pd.Series(
        values, index=pd.period_range(start, periods=len(values), freq="Q")
    )


def test_credit_impulse_is_the_change_in_new_credit_to_gdp():
    credit = _quarters(
        "2020Q1", [100, 101, 102, 103, 105, 107, 109, 111, 112, 113, 114, 115.0]
    )
    gdp = _quarters("2020Q1", [50.0] * 12)

    impulse = get_credit_impulse(credit, gdp)

    # New credit over 2021Q4: 111 - 103 = 8, of 50; over 2020Q4 the series has no year before.
    assert np.isnan(impulse.loc["2021Q4"])
    # Over 2022Q4: 115 - 111 = 4, against 8 a year earlier: (4 - 8) / 50.
    assert impulse.loc["2022Q4"] == pytest.approx((4 - 8) / 50)


def test_get_credit_impulse_takes_gdp_from_the_credit_to_gdp_ratio(monkeypatch):
    quarters = pd.period_range("2022Q1", periods=12, freq="Q")
    # The BIS model returns the levels in national currency and the ratio in percent divided by 100.
    level = pd.DataFrame({"China": np.linspace(200, 255, 12)}, index=quarters)
    # A GDP of 100 a year throughout: the ratio is the level over 100.
    ratio = level / 100
    keys = []

    def credit_statistics(dataflow, key, start_date, end_date):
        keys.append(key)
        return ratio if ".770." in key else level / 100

    monkeypatch.setattr(bis_model, "get_credit_statistics", credit_statistics)

    impulse = Economics(
        start_date="2024-01-01", end_date="2024-12-31"
    ).get_credit_impulse(rounding=8)

    assert keys == ["Q..P.A.M.770.A", "Q..P.A.M.XDC.A"]
    # A straight line of credit has the same new credit every year, so no impulse.
    assert impulse["China"].abs().max() == pytest.approx(0.0)
    assert impulse.index[0] == pd.Period("2024Q1", "Q")


def test_annualized_inflation_rate_compounds_the_months():
    index = pd.Series(
        [100.0, 100.5, 101.0, 101.2, 101.9],
        index=pd.period_range("2026-01", periods=5, freq="M"),
    )

    three_months = get_annualized_inflation_rate(index, 3)

    assert three_months.iloc[3] == pytest.approx((101.2 / 100) ** 4 - 1)
    assert get_annualized_inflation_rate(index, 1).iloc[1] == pytest.approx(
        1.005**12 - 1
    )


def test_get_inflation_rate_of_pce_and_over_a_horizon(monkeypatch):
    months = pd.period_range("2024-01", periods=24, freq="M")
    pce = pd.DataFrame(
        {"pce": np.linspace(120, 125, 24), "core_pce": np.linspace(119, 123, 24)},
        index=months,
    )
    adjusted = pd.DataFrame(
        {"all": np.linspace(310, 320, 24), "core": np.linspace(315, 324, 24)},
        index=months,
    )
    monkeypatch.setattr(bea_model, "get_personal_consumption_price_index", lambda: pce)
    monkeypatch.setattr(
        bls_model, "get_seasonally_adjusted_consumer_price_index", lambda: adjusted
    )
    economics = Economics(
        start_date="2025-01-01", end_date="2025-12-31", fred_api_key=""
    )

    core_pce = economics.get_inflation_rate(measure="core_pce", rounding=8)
    assert list(core_pce.columns) == ["United States"]
    assert core_pce.loc["2025-12", "United States"] == pytest.approx(
        pce["core_pce"].iloc[23] / pce["core_pce"].iloc[11] - 1, abs=1e-8
    )

    three_months = economics.get_inflation_rate(
        countries="United States", horizon=3, rounding=8
    )
    assert three_months.loc["2025-12", "United States"] == pytest.approx(
        (adjusted["all"].iloc[23] / adjusted["all"].iloc[20]) ** 4 - 1, abs=1e-8
    )

    with pytest.raises(InvalidArgumentError):
        economics.get_inflation_rate(measure="pce", period="yearly")
    with pytest.raises(InvalidArgumentError):
        economics.get_inflation_rate(measure="energy", horizon=3)
    with pytest.raises(InvalidArgumentError):
        economics.get_inflation_rate(horizon=24)


def test_get_terms_of_trade_divides_export_by_import_prices(monkeypatch):
    months = pd.period_range("2024-01", periods=24, freq="M")
    prices = {
        "export": pd.DataFrame({"Japan": 110.0, "Germany": 105.0}, index=months),
        "import": pd.DataFrame({"Japan": 125.0}, index=months),
    }
    monkeypatch.setattr(
        Economics,
        "_get_monthly_industrial_prices",
        lambda self, measure, countries=None: prices[measure],
    )

    terms_of_trade = Economics(
        start_date="2025-01-01", end_date="2025-12-31"
    ).get_terms_of_trade(period="quarterly", rounding=6)

    assert list(terms_of_trade.columns) == ["Japan"]
    assert terms_of_trade.loc["2025Q2", "Japan"] == pytest.approx(88.0)


def test_get_house_prices_ratios(monkeypatch):
    requested = []

    def ratio(measure, quarterly, start_date, end_date):
        requested.append((measure, quarterly))
        return pd.DataFrame(
            {"Canada": [138.7]}, index=pd.PeriodIndex(["2024Q1"], freq="Q")
        )

    monkeypatch.setattr(oecd_model, "get_house_price_ratio", ratio)
    economics = Economics(start_date="2024-01-01", end_date="2024-03-31")

    price_to_income = economics.get_house_prices(measure="price_to_income")

    assert requested == [("price_to_income", True)]
    assert price_to_income.loc["2024Q1", "Canada"] == pytest.approx(138.7)

    with pytest.raises(InvalidArgumentError):
        economics.get_house_prices(measure="price_to_rent", inflation_adjusted=True)
    with pytest.raises(InvalidArgumentError):
        economics.get_house_prices(measure="price_to_earnings")


def test_get_corporate_profits_as_a_share_of_income(monkeypatch):
    quarters = pd.period_range("2024Q1", periods=7, freq="Q")
    profits = pd.DataFrame(
        {
            "Corporate Profits": [4000.0, 4100, 4200, 4300, 4400, 4500, 4600],
            "Profits Before Tax": 4500.0,
            "Profits After Tax": 3500.0,
            "Gross Domestic Income": 30000.0,
        },
        index=quarters,
    )
    monkeypatch.setattr(bea_model, "get_corporate_profits", profits.copy)
    economics = Economics(start_date="2024-01-01", end_date="2025-12-31")

    share = economics.get_corporate_profits(share_of_income=True, rounding=6)
    yearly = economics.get_corporate_profits(period="yearly")

    assert list(share.columns) == [
        "Corporate Profits",
        "Profits Before Tax",
        "Profits After Tax",
    ]
    assert share.loc["2024Q2", "Corporate Profits"] == pytest.approx(
        4100 / 30000, abs=1e-6
    )
    # 2025 has three quarters and is left out.
    assert yearly.index.tolist() == [pd.Period("2024", "Y")]
    assert yearly.loc["2024", "Corporate Profits"] == pytest.approx(4150.0)


def test_velocity_and_excess_growth_of_money():
    gdp = pd.Series([1000.0, 1100.0])
    money = pd.Series([500.0, 600.0])

    assert get_velocity_of_money(gdp, money).tolist() == [
        2.0,
        pytest.approx(1100 / 600),
    ]
    assert get_excess_money_growth(gdp, money).iloc[1] == pytest.approx(0.2 - 0.1)


def test_get_money_supply_velocity_per_aggregate(monkeypatch):
    years = pd.period_range("2018", periods=4, freq="Y")
    money = pd.DataFrame(
        {
            ("M2", "Japan"): [1000.0, 1040, 1100, 1250],
            ("M2", "Chile"): [10.0, 11, 12, 13],
        },
        index=years,
    )
    gdp = pd.DataFrame(
        {"Japan": [550.0, 556, 539, 550], "Chile": [20.0, 21, 22, 23]}, index=years
    )
    monkeypatch.setattr(Economics, "_get_gmdb_dataset", lambda self, **kwargs: None)
    monkeypatch.setattr(gmdb_model, "get_money_supply", lambda gmd_dataset: money)
    monkeypatch.setattr(
        gmdb_model, "get_nominal_gross_domestic_product", lambda gmd_dataset: gdp
    )
    economics = Economics(start_date="2019-01-01", end_date="2021-12-31")

    velocity = economics.get_money_supply(
        countries="Japan", measure="M2", method="velocity", rounding=6
    )
    excess = economics.get_money_supply(
        countries="Japan", measure="M2", method="excess_growth", rounding=6
    )

    assert velocity.loc["2021", "Japan"] == pytest.approx(550 / 1250, abs=1e-6)
    assert excess.loc["2020", "Japan"] == pytest.approx(
        round(1100 / 1040 - 539 / 556, 6)
    )

    with pytest.raises(InvalidArgumentError):
        economics.get_money_supply(method="turnover")


def test_get_real_interest_rate_gap_to_the_natural_rate(monkeypatch, caplog):
    months = pd.period_range("2025-11", periods=8, freq="M")
    days = pd.period_range("2025-10-01", "2026-06-30", freq="D")
    policy_rate = pd.DataFrame({"United States": 0.04, "Japan": 0.005}, index=days)
    inflation_rate = pd.DataFrame({"United States": 0.03, "Japan": 0.02}, index=months)
    estimates = pd.DataFrame(
        [[0.0109], [0.0101]],
        index=pd.PeriodIndex(["2026Q1", "2026Q2"], freq="Q"),
        columns=pd.MultiIndex.from_tuples(
            [("United States", "Natural Rate")], names=["Country", "Component"]
        ),
    )
    monkeypatch.setattr(
        Economics,
        "_get_daily_central_bank_policy_rate",
        lambda self, start_date, countries=None: policy_rate,
    )
    monkeypatch.setattr(
        Economics,
        "_get_monthly_price_data",
        lambda self, measure, countries=None, component="all": inflation_rate,
    )
    monkeypatch.setattr(
        nyfed_model, "get_natural_rate_of_interest", lambda model: estimates
    )

    gap = Economics(
        start_date="2026-01-01", end_date="2026-06-30"
    ).get_real_interest_rate(
        countries=["United States", "Japan"],
        rate_type="policy",
        natural_rate_gap=True,
        rounding=6,
    )

    assert list(gap.columns) == ["United States"]
    assert gap.loc["2026-02", "United States"] == pytest.approx(0.04 - 0.03 - 0.0109)
    assert gap.loc["2026-05", "United States"] == pytest.approx(0.04 - 0.03 - 0.0101)
    assert "No natural rate of interest data is available for Japan" in caplog.text


class FakeResponse:
    def __init__(self, text):
        self.text = text


def test_bea_reads_the_pce_price_indices_and_corporate_profits(monkeypatch):
    monthly = (
        'DPCERG,2026M09,"132.283"\nDPCCRG,2026M09,"130.929"\nW875RX,2026M09,"17,015,175"\n'
        'DPCERG,2026M10,"132.703"\nDPCCRG,2026M10,"131.312"\n'
    )
    quarterly = (
        'A051RC,2026Q3,"4,915,491"\nA053RC,2026Q3,"5,308,370"\nA551RC,2026Q3,"4,026,156"\n'
        'A261RC,2026Q3,"33,228,451"\nA051RC,2026Q2,"4,709,453"\n'
    )
    monkeypatch.setattr(
        bea_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse(
            quarterly if url.endswith("Q.txt") else monthly
        ),
    )

    pce = bea_model.get_personal_consumption_price_index()
    profits = bea_model.get_corporate_profits()

    assert pce.loc["2026-10", "core_pce"] == pytest.approx(131.312)
    assert pce.index.freqstr == "M"
    # Billions of dollars at an annual rate.
    assert profits.loc["2026Q3", "Corporate Profits"] == pytest.approx(4915.491)
    assert np.isnan(profits.loc["2026Q2", "Gross Domestic Income"])

    monkeypatch.setattr(
        bea_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse("X,2026M01,1\n"),
    )
    clear_active_cache()
    with pytest.raises(ValueError, match="layout changed"):
        bea_model._read_series(
            bea_model.URL, bea_model.PERSONAL_CONSUMPTION_PRICES, "M"
        )
