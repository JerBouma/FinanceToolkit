"""Tests of the macro rules calculated from the Economics data: the Sahm rule, the Taylor rule,
the yield curve recession probability, the Excess CAPE Yield, the equity-bond yield gap and the
government debt dynamics."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Economics
from financetoolkit.economics import (
    get_debt_stabilizing_primary_balance,
    get_effective_interest_rate,
    get_equity_bond_yield_gap,
    get_excess_cape_yield,
    get_inertial_taylor_rule,
    get_sahm_rule,
    get_taylor_rule,
    get_yield_curve_recession_probability,
)
from financetoolkit.economics.sources import (
    gmdb_model,
    imf_model,
    oecd_model,
    shiller_model,
    treasury_model,
)
from financetoolkit.utilities.error_model import InvalidArgumentError

# The US unemployment rate (BLS, in percent) from May 2022 to September 2024 and the Sahm rule
# the St. Louis Fed publishes for May to September 2024 (SAHMCURRENT, percentage points).
US_UNEMPLOYMENT_RATE = [
    3.6, 3.6, 3.5, 3.6, 3.5, 3.6, 3.6, 3.5, 3.5, 3.6, 3.5, 3.4, 3.6, 3.6, 3.5, 3.7, 3.7, 3.9,
    3.7, 3.8, 3.7, 3.9, 3.9, 3.9, 3.9, 4.1, 4.2, 4.2, 4.1,
]  # fmt: skip
SAHMCURRENT_2024 = {
    "2024-05": 0.40,
    "2024-06": 0.43,
    "2024-07": 0.50,
    "2024-08": 0.57,
    "2024-09": 0.53,
}


def _months(start: str, values: list[float]) -> pd.Series:
    return pd.Series(
        values, index=pd.period_range(start, periods=len(values), freq="M")
    )


def test_sahm_rule_matches_the_st_louis_fed():
    sahm_rule = get_sahm_rule(_months("2022-05", US_UNEMPLOYMENT_RATE) / 100)

    for month, published in SAHMCURRENT_2024.items():
        assert round(sahm_rule.loc[month, "Sahm Rule"] * 100, 2) == pytest.approx(
            published
        )

    # July 2024 is exactly 0.5 percentage points, which signals despite floating point.
    assert sahm_rule.loc["2024-07", "Recession Signal"] == 1
    assert sahm_rule.loc["2024-06", "Recession Signal"] == 0
    # Fifteen months are needed before the first value.
    assert sahm_rule["Sahm Rule"].first_valid_index() == pd.Period("2023-07", freq="M")


def test_sahm_rule_bridges_a_missing_month_but_not_the_months_after_the_last():
    rates = _months(
        "2020-01",
        [0.04] * 4 + [0.038] * 10 + [0.041, 0.043, np.nan, 0.045, 0.046, np.nan],
    )
    sahm_rule = get_sahm_rule(rates)

    # The missing month averages the two months before it.
    assert sahm_rule.loc["2021-05", "Three-Month Average"] == pytest.approx(0.042)
    assert sahm_rule.loc["2021-06", "Sahm Rule"] == pytest.approx(0.044 - 0.038)
    assert np.isnan(sahm_rule.loc["2021-08", "Three-Month Average"])


def test_taylor_rules_by_hand():
    inflation, gap = pd.Series([0.0295]), pd.Series([0.0014])

    assert get_taylor_rule(inflation, gap).iloc[0] == pytest.approx(
        0.02 + 0.0295 + 0.5 * 0.0095 + 0.5 * 0.0014
    )
    assert get_taylor_rule(inflation, gap, output_gap_weight=1.0).iloc[
        0
    ] == pytest.approx(0.05565)
    assert get_taylor_rule(inflation, gap, neutral_rate=0.005).iloc[0] == pytest.approx(
        0.03995
    )
    assert get_inertial_taylor_rule(
        pd.Series([0.06]), pd.Series([0.02]), smoothing=0.85
    ).iloc[0] == pytest.approx(0.85 * 0.02 + 0.15 * 0.06)


def test_recession_probability_matches_the_new_york_fed_file():
    # Monthly spreads (percentage points) and the probabilities twelve months later from the
    # New York Fed's allmonth.xls (October 2026, December 1959, December 2000).
    spreads = pd.Series([0.981277, 0.0853777049, -0.6967277117]) / 100
    probabilities = get_yield_curve_recession_probability(spreads)

    assert probabilities.iloc[0] == pytest.approx(0.124158, abs=1e-6)
    assert probabilities.iloc[1] == pytest.approx(0.2784863186, abs=1e-8)
    assert probabilities.iloc[2] == pytest.approx(0.4632412219, abs=1e-8)


def test_excess_cape_yield_matches_shillers_column():
    # November 2026 and September 2022 of ie_data.xls: CAPE, CPI, CPI ten years earlier, GS10
    # and Shiller's own Excess CAPE Yield.
    for cape, cpi, cpi_ten_years_ago, gs10, published in (
        (39.37447698728812, 339.40925, 241.353, 4.88, 0.011279647284452365),
        (28.22988465582197, 296.808, 231.407, 3.52, 0.02542655400299916),
    ):
        months = pd.period_range("2000-01", periods=121, freq="M")
        consumer_price_index = pd.Series(np.nan, index=months)
        consumer_price_index.iloc[[0, -1]] = [cpi_ten_years_ago, cpi]
        excess_cape_yield = get_excess_cape_yield(
            pd.Series(cape, index=months),
            consumer_price_index,
            pd.Series(gs10 / 100, index=months),
        )

        assert excess_cape_yield["Excess CAPE Yield"].iloc[-1] == pytest.approx(
            published, abs=1e-12
        )


def test_equity_bond_yield_gap_by_hand():
    gap = get_equity_bond_yield_gap(
        pd.Series([5000.0]), pd.Series([200.0]), pd.Series([0.045])
    )

    assert gap["Earnings Yield"].iloc[0] == pytest.approx(0.04)
    assert gap["Equity-Bond Yield Gap"].iloc[0] == pytest.approx(-0.005)


def test_debt_dynamics_keep_the_debt_ratio_stable():
    # Debt of 100% of GDP, interest of 3% of GDP and nominal growth of 5%.
    effective_interest_rate = get_effective_interest_rate(0.03, 1.0, 0.05)
    primary_balance = get_debt_stabilizing_primary_balance(
        effective_interest_rate, 0.05, 1.0
    )

    assert effective_interest_rate == pytest.approx(0.0315)
    assert primary_balance == pytest.approx((0.0315 - 0.05) / 1.05)
    # At that primary balance next year's debt ratio is this year's.
    assert 1.0 * (
        1 + effective_interest_rate
    ) / 1.05 - primary_balance == pytest.approx(1.0)


def test_get_sahm_rule_per_country(monkeypatch):
    rates = pd.DataFrame(
        {
            "United States": _months("2022-05", US_UNEMPLOYMENT_RATE) / 100,
            "Germany": _months("2022-05", [3.0] * 29) / 100,
        }
    )
    monkeypatch.setattr(
        Economics, "_get_monthly_unemployment_rate", lambda self, countries: rates
    )

    sahm_rule = Economics(start_date="2024-01-01", end_date="2024-09-30").get_sahm_rule(
        rounding=6
    )

    assert sahm_rule.columns.names == ["Country", None]
    assert sahm_rule.loc["2024-08", ("United States", "Sahm Rule")] == pytest.approx(
        0.005667
    )
    assert sahm_rule.loc["2024-08", ("Germany", "Recession Signal")] == 0
    assert sahm_rule.index[0] == pd.Period("2024-01", freq="M")


def test_get_taylor_rule_methods(monkeypatch):
    years = pd.period_range("2022", "2024", freq="Y")
    inflation = pd.DataFrame(
        {"United States": [0.08, 0.04, 0.03], "Germany": [0.087, 0.06, 0.025]},
        index=years,
    )
    output_gap = pd.DataFrame(
        {"United States": [-0.006, -0.002, 0.001], "Germany": [0.01, -0.003, -0.014]},
        index=years,
    )
    days = pd.period_range("2021-01-01", "2024-12-31", freq="D")
    policy_rate = pd.DataFrame(
        {
            "United States": np.repeat(
                [0.001, 0.02, 0.05, 0.052], [365, 365, 365, 366]
            ),
            "Euro Area": 0.01,
        },
        index=days,
    )
    monkeypatch.setattr(gmdb_model, "get_inflation_rate", lambda gmd_dataset: inflation)
    monkeypatch.setattr(
        oecd_model, "get_output_gap", lambda start_date, end_date: output_gap
    )
    monkeypatch.setattr(Economics, "_get_gmdb_dataset", lambda self, **kwargs: None)
    monkeypatch.setattr(
        Economics,
        "_get_daily_central_bank_policy_rate",
        lambda self, start_date, countries=None: policy_rate,
    )
    economics = Economics(start_date="2022-01-01", end_date="2024-12-31")

    original = economics.get_taylor_rule(rounding=6)["United States"]
    assert original.loc["2024", "Taylor Rule Rate"] == pytest.approx(
        0.02 + 0.03 + 0.005 + 0.0005
    )
    assert original.loc["2024", "Policy Rate"] == pytest.approx(0.052)
    assert original.loc["2024", "Policy Rate Gap"] == pytest.approx(0.052 - 0.0555)

    balanced = economics.get_taylor_rule(method="balanced", rounding=6)["United States"]
    assert balanced.loc["2024", "Taylor Rule Rate"] == pytest.approx(0.056)

    inertial = economics.get_taylor_rule(method="inertial", rounding=6)["United States"]
    weight = 0.85**4
    assert inertial.loc["2024", "Taylor Rule Rate"] == pytest.approx(
        weight * 0.05 + (1 - weight) * 0.056, abs=1e-6
    )

    # Germany follows the ECB's rate.
    assert economics.get_taylor_rule(rounding=6).loc[
        "2024", ("Germany", "Policy Rate")
    ] == pytest.approx(0.01)

    with pytest.raises(InvalidArgumentError):
        economics.get_taylor_rule(method="modified")
    with pytest.raises(InvalidArgumentError):
        economics.get_taylor_rule(method="inertial", smoothing=1.5)


def test_get_yield_curve_recession_probability_from_the_treasury_curve(monkeypatch):
    days = pd.period_range("2026-09-01", "2026-10-31", freq="D")
    curve = pd.DataFrame({"3 Mo": 0.04, "10 Yr": 0.05}, index=days)
    monkeypatch.setattr(
        treasury_model, "get_yield_curve", lambda curve_type, start, end: curve
    )

    probability = Economics(
        start_date="2026-09-01", end_date="2026-10-31", fred_api_key=""
    ).get_yield_curve_recession_probability(rounding=6)

    assert list(probability.index.astype(str)) == ["2026-09", "2026-10"]
    assert probability.loc["2026-10", "Term Spread"] == pytest.approx(0.01)
    assert probability.loc["2026-10", "Recession Probability"] == pytest.approx(
        0.121747, abs=1e-6
    )


def test_get_excess_cape_yield_and_yield_gap(monkeypatch):
    months = pd.period_range("2010-01", "2020-12", freq="M")
    data = pd.DataFrame(
        {
            "Price": 3000.0,
            "Earnings": 150.0,
            "Consumer Price Index": 100 * 1.02 ** (np.arange(len(months)) / 12),
            "Long Interest Rate": 0.03,
            "CAPE": 25.0,
        },
        index=months,
    )
    monkeypatch.setattr(shiller_model, "get_stock_market_data", lambda: data)
    economics = Economics(start_date="2020-01-01", end_date="2020-12-31")

    excess_cape_yield = economics.get_excess_cape_yield(rounding=6)
    assert excess_cape_yield.index[0] == pd.Period("2020-01", freq="M")
    assert excess_cape_yield.loc["2020-12", "Excess CAPE Yield"] == pytest.approx(
        0.04 - (0.03 - 0.02)
    )

    gap = economics.get_equity_bond_yield_gap(rounding=6)
    assert gap.loc["2020-12", "Equity-Bond Yield Gap"] == pytest.approx(0.02)


def test_get_government_debt_dynamics(monkeypatch):
    years = pd.period_range("2022", "2024", freq="Y")
    series = {
        "gen_govdebt_GDP": pd.DataFrame({"Italy": [1.40, 1.35, 1.36]}, index=years),
        "gen_govdef_GDP": pd.DataFrame({"Italy": [-0.08, -0.07, -0.03]}, index=years),
    }
    monkeypatch.setattr(
        Economics,
        "_get_gmdb_series",
        lambda self, variable, in_percent=False: series[variable],
    )
    monkeypatch.setattr(Economics, "_get_gmdb_dataset", lambda self, **kwargs: None)
    monkeypatch.setattr(
        gmdb_model,
        "get_nominal_gross_domestic_product",
        lambda gmd_dataset: pd.DataFrame({"Italy": [100.0, 105.0, 107.1]}, index=years),
    )
    monkeypatch.setattr(
        imf_model,
        "get_government_interest",
        lambda period, start, end, denominator=None: pd.DataFrame(
            {"Italy": [0.04, 0.038, 0.039]}, index=years
        ),
    )

    dynamics = Economics(
        start_date="2023-01-01", end_date="2024-12-31"
    ).get_government_debt_dynamics(rounding=8)
    italy = dynamics["Italy"].loc["2024"]

    effective_interest_rate = 0.039 * 1.02 / 1.35
    assert italy["Effective Interest Rate"] == pytest.approx(
        effective_interest_rate, abs=1e-8
    )
    assert italy["Interest-Growth Differential"] == pytest.approx(
        effective_interest_rate - 0.02, abs=1e-8
    )
    assert italy["Primary Balance"] == pytest.approx(0.009)
    assert italy["Debt-Stabilizing Primary Balance"] == pytest.approx(
        (effective_interest_rate - 0.02) / 1.02 * 1.35, abs=1e-8
    )
    assert list(dynamics.index.astype(str)) == ["2023", "2024"]


def test_shillers_data_file_is_attributed_to_shiller():
    from financetoolkit.cache import policy_model
    from financetoolkit.utilities.sources_model import source_of_url

    url = (
        "https://img1.wsimg.com/blobby/go/e5e77e0b/downloads/249997aa/ie_data.xls?ver=1"
    )
    assert source_of_url(url) == policy_model.SHILLER
