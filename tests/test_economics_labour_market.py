"""Tests of the labour market indicators calculated from the Economics data: the unemployment gap, Okun's law, the
labour market tightness, wage growth, the labour force participation and the labour share.
"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Economics
from financetoolkit.cache.cache_controller import (
    Cache,
    clear_active_cache,
    set_active_cache,
)
from financetoolkit.economics import get_labour_market_tightness, get_okuns_law
from financetoolkit.economics.sources import (
    bls_model,
    eurostat_model,
    fred_model,
    ilo_model,
    world_bank_model,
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


def test_okuns_law_recovers_an_exact_line():
    growth = _quarters("2010Q1", [0.01, 0.02, 0.03, -0.01, 0.025, 0.04])
    change = 0.008 - 0.4 * growth

    okuns_law = get_okuns_law(change, growth).iloc[0]

    assert okuns_law["Okun Coefficient"] == pytest.approx(-0.4)
    assert okuns_law["Intercept"] == pytest.approx(0.008)
    # The growth at which the unemployment rate is unchanged: 0.008 / 0.4.
    assert okuns_law["Potential Growth"] == pytest.approx(0.02)
    assert okuns_law["R Squared"] == pytest.approx(1.0)
    assert okuns_law["Observations"] == 6  # noqa: PLR2004


def test_okuns_law_matches_a_least_squares_fit_on_a_rolling_window():
    rng = np.random.default_rng(1)
    growth = _quarters("2000Q1", list(rng.normal(0.02, 0.02, 30)))
    change = 0.005 - 0.3 * growth + rng.normal(0, 0.003, 30)

    rolling = get_okuns_law(change, growth, window=10)
    slope, intercept = np.polyfit(growth.iloc[-10:], change.iloc[-10:], 1)

    assert rolling.iloc[:9]["Okun Coefficient"].isna().all()
    assert rolling.iloc[-1]["Okun Coefficient"] == pytest.approx(slope)
    assert rolling.iloc[-1]["Intercept"] == pytest.approx(intercept)
    correlation = np.corrcoef(growth.iloc[-10:], change.iloc[-10:])[0, 1]
    assert rolling.iloc[-1]["R Squared"] == pytest.approx(correlation**2)


def test_labour_market_tightness_is_vacancies_per_unemployed():
    # 50 vacancies on 950 occupied posts and 40 unemployed on 960 employed: 50 / 40 when the
    # occupied posts equal the employed.
    tightness = get_labour_market_tightness(pd.Series([0.05]), pd.Series([0.04]))

    assert tightness.iloc[0] == pytest.approx(0.05 / 0.95 * 0.96 / 0.04)
    assert np.isnan(
        get_labour_market_tightness(pd.Series([0.05]), pd.Series([0.0])).iloc[0]
    )


def test_get_okuns_law_per_country_and_rolling(monkeypatch):
    growth = _quarters("2015Q1", [0.01, 0.02, 0.03, -0.01, 0.025, 0.04, 0.015, 0.0])
    unemployment_change = pd.DataFrame(
        {"United States": 0.008 - 0.4 * growth, "Japan": 0.002 - 0.1 * growth}
    )
    output_growth = pd.DataFrame(
        {"United States": growth, "Japan": growth, "Germany": growth}
    )
    calls = {}

    def unemployment_rate(self, countries, period, gmdb_source, transform, rounding):
        calls["unemployment"] = (period, transform)
        return unemployment_change

    monkeypatch.setattr(Economics, "get_unemployment_rate", unemployment_rate)
    monkeypatch.setattr(
        Economics,
        "get_gross_domestic_product_growth",
        lambda self, countries, year_over_year, rounding: output_growth,
    )
    economics = Economics(start_date="2015-01-01", end_date="2016-12-31")

    okuns_law = economics.get_okuns_law(rounding=6)

    # The change over a year, as the year-over-year growth.
    assert calls["unemployment"] == ("quarterly", "diff:4")
    assert list(okuns_law.index) == ["United States", "Japan"]
    assert okuns_law.loc["United States", "Okun Coefficient"] == pytest.approx(-0.4)
    assert okuns_law.loc["Japan", "Potential Growth"] == pytest.approx(0.02)

    rolling = economics.get_okuns_law(window=4, rounding=6)
    assert rolling.columns.names == ["Country", None]
    assert rolling.index[0] == pd.Period("2015Q4", "Q")
    assert rolling.loc["2016Q4", ("Japan", "Okun Coefficient")] == pytest.approx(-0.1)

    with pytest.raises(InvalidArgumentError):
        economics.get_okuns_law(window=2)


def test_get_labour_market_tightness_averages_the_unemployment_rate_to_quarters(
    monkeypatch,
):
    vacancy_rate = pd.DataFrame(
        {"Germany": [0.04, 0.03]}, index=pd.period_range("2025Q1", periods=2, freq="Q")
    )
    months = pd.period_range("2025-01", periods=5, freq="M")
    unemployment_rate = pd.DataFrame(
        {"Germany": [0.03, 0.04, 0.05, 0.035, 0.035]}, index=months
    )

    monkeypatch.setattr(
        Economics, "_get_job_vacancy_rate", lambda self, countries, period: vacancy_rate
    )
    monkeypatch.setattr(
        Economics,
        "_get_monthly_unemployment_rate",
        lambda self, countries: unemployment_rate,
    )

    tightness = Economics(
        start_date="2025-01-01", end_date="2025-06-30"
    ).get_labour_market_tightness(countries="Germany", rounding=6)

    assert tightness.loc["2025Q1", "Germany"] == pytest.approx(
        round(0.04 / 0.96 * 0.96 / 0.04, 6)
    )
    # The second quarter has two of its months, so it is not averaged.
    assert "2025Q2" not in tightness.index.astype(str)


def test_get_wage_growth_nominal_and_real(monkeypatch):
    months = pd.period_range("2024-01", periods=24, freq="M")
    earnings = pd.DataFrame({"United States": np.linspace(30, 32.4, 24)}, index=months)
    prices = pd.DataFrame({"United States": np.linspace(300, 309, 24)}, index=months)

    monkeypatch.setattr(bls_model, "get_average_hourly_earnings", lambda: earnings)
    monkeypatch.setattr(
        Economics,
        "_get_monthly_price_data",
        lambda self, measure, countries, component="all": prices,
    )
    economics = Economics(
        start_date="2025-01-01", end_date="2025-12-31", fred_api_key=""
    )

    nominal = economics.get_wage_growth(rounding=8)
    real = economics.get_wage_growth(real=True, rounding=8)

    wage_growth = earnings.iloc[12, 0] / earnings.iloc[0, 0] - 1
    inflation_rate = prices.iloc[12, 0] / prices.iloc[0, 0] - 1
    assert nominal.loc["2025-01", "United States"] == pytest.approx(
        wage_growth, abs=1e-8
    )
    assert real.loc["2025-01", "United States"] == pytest.approx(
        (1 + wage_growth) / (1 + inflation_rate) - 1, abs=1e-8
    )

    with pytest.raises(InvalidArgumentError):
        economics.get_wage_growth(measure="labour_cost", period="monthly")


def test_get_wage_growth_of_the_labour_cost_index_by_year(monkeypatch):
    quarters = pd.period_range("2023Q1", periods=11, freq="Q")
    index = pd.DataFrame(
        {"Germany": [100.0, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]},
        index=quarters,
    )
    monkeypatch.setattr(
        eurostat_model, "get_labour_cost_index", lambda start_date, end_date: index
    )

    yearly = Economics(start_date="2024-01-01", end_date="2025-12-31").get_wage_growth(
        measure="labour_cost", period="yearly", rounding=8
    )

    # 2024 averages 105.5 against 101.5 in 2023; 2025 has three quarters and is left out.
    assert yearly.loc["2024", "Germany"] == pytest.approx(105.5 / 101.5 - 1, abs=1e-8)
    assert len(yearly) == 1


def test_get_unemployment_rate_gap_to_the_natural_rate(monkeypatch):
    months = pd.period_range("2024-01", periods=6, freq="M")
    unemployment_rate = pd.DataFrame(
        {"United States": [0.037, 0.039, 0.038, 0.039, 0.040, 0.041], "Germany": 0.03},
        index=months,
    )
    natural_rate = pd.DataFrame(
        {"United States": [0.0440, 0.0438, 0.0436]},
        index=pd.period_range("2023Q4", periods=3, freq="Q"),
    )
    monkeypatch.setattr(
        Economics,
        "_get_monthly_unemployment_rate",
        lambda self, countries: unemployment_rate,
    )
    monkeypatch.setattr(
        fred_model,
        "get_natural_rate_of_unemployment",
        lambda start_date, end_date, api_key: natural_rate,
    )

    gap = Economics(
        start_date="2024-01-01", end_date="2024-06-30", fred_api_key="key"
    ).get_unemployment_rate(gap=True, rounding=6)

    assert list(gap.columns) == ["United States"]
    assert gap.loc["2024-02", "United States"] == pytest.approx(0.039 - 0.0438)
    assert gap.loc["2024-06", "United States"] == pytest.approx(0.041 - 0.0436)

    # Without a FRED API key there is no natural rate.
    assert (
        Economics(start_date="2024-01-01", end_date="2024-06-30", fred_api_key="")
        .get_unemployment_rate(gap=True)
        .empty
    )


def test_get_labour_force_participation_measures(monkeypatch):
    requested = []

    def indicator(code, description):
        requested.append(code)
        return pd.DataFrame(
            {"Japan": [62.1, 62.5]}, index=pd.period_range("2023", periods=2, freq="Y")
        )

    monkeypatch.setattr(world_bank_model, "get_indicator", indicator)
    economics = Economics(start_date="2023-01-01", end_date="2024-12-31")

    participation = economics.get_labour_force_participation(countries="Japan")
    economics.get_labour_force_participation(measure="employment_to_population")

    assert requested == ["SL.TLF.CACT.ZS", "SL.EMP.TOTL.SP.ZS"]
    assert participation.loc["2024", "Japan"] == pytest.approx(0.625)

    with pytest.raises(InvalidArgumentError):
        economics.get_labour_force_participation(measure="unemployment")


class FakeResponse:
    def __init__(self, text):
        self.content = ("﻿" + text).encode("utf-8")


def test_ilo_labour_income_share_names_countries_and_leaves_out_aggregates(
    tmp_path, monkeypatch
):
    set_active_cache(Cache(tmp_path / "cache"))
    # An excerpt of ILOSTAT's LAP_2GDP_NOC_RT_A: a country, a region (X01) and a year without a value.
    text = (
        '"ref_area","source","indicator","time","obs_value","obs_status"\n'
        '"USA","XA:2174","LAP_2GDP_NOC_RT","2024",55.452,"I"\n'
        '"USA","XA:2174","LAP_2GDP_NOC_RT","2023",55.385,"I"\n'
        '"KOR","XA:2180","LAP_2GDP_NOC_RT","2024",,""\n'
        '"X01","XA:2010","LAP_2GDP_NOC_RT","2024",52.4,""\n'
    )
    urls = []

    def fake(url, timeout, extra_headers):
        urls.append(url)
        return FakeResponse(text)

    monkeypatch.setattr(ilo_model, "get_request", fake)
    monkeypatch.setattr(
        world_bank_model,
        "get_economy_names",
        lambda: pd.DataFrame(
            {"Country": ["United States", "South Korea"]}, index=["USA", "KOR"]
        ),
    )

    share = ilo_model.get_labour_income_share()

    assert "LAP_2GDP_NOC_RT_A" in urls[0]
    assert list(share.columns) == ["United States"]
    assert share.loc["2024", "United States"] == pytest.approx(0.55452)
    assert share.index.tolist() == [pd.Period("2023", "Y"), pd.Period("2024", "Y")]


def test_labour_market_tightness_uses_the_job_vacancy_rate_definition():
    # The Eurostat job vacancy rate is vacancies / (occupied posts + vacancies), so vacancies per occupied post is
    # v / (1 - v), and the unemployment rate is unemployed / labour force, so employed per unemployed is
    # (1 - u) / u. At v = 4.5% and u = 4.1% the tightness is 1.10216, not the ratio v / u of 1.09756.
    tightness = get_labour_market_tightness(pd.Series([0.045]), pd.Series([0.041]))
    assert tightness.iloc[0] == pytest.approx(1.102158, rel=1e-6)
