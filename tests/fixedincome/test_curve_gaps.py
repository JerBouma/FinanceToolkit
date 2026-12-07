"""Offline tests of the curve and spread methods on curves that do not quote every maturity:
a curve that starts late or ends early, and one whose short end is quoted on some days only.
The central banks' downloads are replaced by simulated curves."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.cache.cache_controller import clear_active_cache
from financetoolkit.economics.sources import boe_model
from financetoolkit.fixedincome.fixedincome_controller import FixedIncome
from financetoolkit.fixedincome.sources import boc_model, bundesbank_model, rba_model
from tests.fixedincome.test_curve_analytics import simulated_curves

START, END = "2024-10-01", "2024-12-31"


def bills_on_wednesdays(curves: pd.DataFrame) -> pd.DataFrame:
    """A Bank of Canada-like curve: bills on Wednesdays only, bonds on every day, and a
    Wednesday holiday with bills and no bonds."""
    curve = curves[["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]].copy()
    wednesdays = curve.index.dayofweek == 2  # noqa: PLR2004
    curve.loc[~wednesdays, ["1M", "3M", "6M", "1Y"]] = np.nan
    curve.loc[pd.Period("2024-12-25", "D"), ["2Y", "5Y", "10Y", "30Y"]] = np.nan
    return curve


@pytest.fixture
def fixedincome(monkeypatch):
    clear_active_cache()
    curves = simulated_curves(start="2024-01-01")
    monkeypatch.setattr(
        boe_model,
        "get_yield_curve",
        lambda start_date, end_date: curves[["5Y", "10Y", "20Y"]],
    )
    monkeypatch.setattr(
        rba_model,
        "get_yield_curve",
        lambda start_date=None: curves[["2Y", "3Y", "5Y", "10Y"]],
    )
    monkeypatch.setattr(
        bundesbank_model,
        "get_yield_curve",
        lambda start_date, end_date: np.log1p(
            curves[["1Y", "2Y", "5Y", "10Y", "20Y", "30Y"]]
        ),
    )
    monkeypatch.setattr(
        boc_model,
        "get_yield_curve",
        lambda start_date, end_date: bills_on_wednesdays(curves),
    )
    yield FixedIncome(start_date=START, end_date=END, rounding=None)
    clear_active_cache()


@pytest.mark.parametrize(
    ("country", "beyond", "within"),
    [
        ("United Kingdom", ["3M", "2Y", "30Y"], ["5Y", "10Y", "20Y"]),
        ("Australia", ["3M", "20Y", "30Y"], ["2Y", "5Y", "10Y"]),
        ("Germany", ["3M"], ["2Y", "10Y", "30Y"]),
    ],
)
def test_a_spread_with_a_maturity_beyond_the_curve_is_empty(
    fixedincome, caplog, country, beyond, within
):
    quoted = fixedincome.get_government_bond_yield_curve(countries=country)[
        country
    ].loc[END]
    long, short = ["10Y", "20Y", "30Y"], ["3M", "2Y", "5Y"]

    with caplog.at_level("WARNING"):
        spreads = fixedincome.get_yield_curve_spread(
            country=country, date=END, long_maturity=long, short_maturity=short
        )

    for long_label in long:
        for short_label in short:
            value = spreads.loc[long_label, short_label]
            if long_label in beyond or short_label in beyond:
                assert np.isnan(value)
            else:
                assert value == pytest.approx(quoted[long_label] - quoted[short_label])
    assert "beyond the maturities the" in caplog.text
    assert all(label in caplog.text for label in beyond)

    butterflies = fixedincome.get_yield_curve_spread(
        country=country,
        date=END,
        short_maturity="2Y",
        middle_maturity="5Y",
        long_maturity="30Y",
    )
    assert butterflies.isna().all().all() == ("2Y" in beyond or "30Y" in beyond)
    assert set(within) <= set(quoted.dropna().index)


@pytest.mark.parametrize("period", ["daily", "weekly"])
def test_the_spread_history_leaves_a_day_without_its_maturities_empty(
    fixedincome, period
):
    history = fixedincome.get_yield_curve_spread(
        country="Canada",
        long_maturity="10Y",
        short_maturity=["3M", "2Y"],
        period=period,
    )
    curve = bills_on_wednesdays(simulated_curves(start="2024-01-01")).loc[START:END]

    if period == "daily":
        bills = curve.index[curve["3M"].notna() & curve["10Y"].notna()]
        # Only days with a bill and a bond have a 10Y-3M; the holiday with bills only has
        # neither spread and is left out.
        assert history["10Y-3M"].dropna().index.equals(bills)
        assert pd.Period("2024-12-25", "D") not in history.index
        assert history["10Y-2Y"].notna().all()
        expected = (curve["10Y"] - curve["2Y"]).dropna()
        assert history["10Y-2Y"].to_numpy() == pytest.approx(expected.to_numpy())
    else:
        # A week takes the last yield of each maturity, so every week with a Wednesday in the
        # range has both spreads; the last week ends before its Wednesday.
        assert history.iloc[:-1].notna().all().all()
        assert np.isnan(history["10Y-3M"].iloc[-1])


def test_every_curve_method_leaves_a_maturity_beyond_the_curve_empty(
    fixedincome, caplog
):
    # The Bundesbank's curve runs from 1 to 30 years: 6 months and 40 years lie beyond it.
    with caplog.at_level("WARNING"):
        forward = fixedincome.get_instantaneous_forward_curve(
            country="Germany", maturities=[0.5, 5, 40], date=END
        )
        par = fixedincome.get_par_yield(
            country="Germany", years_to_maturity=[5, 40], date=END
        )
        forwards = fixedincome.get_forward_rate(
            country="Germany", near_maturity=[0.5, 2], far_maturity=[10, 40], date=END
        )
        zero = fixedincome.get_zero_coupon_curve(
            countries="Germany", maturities=[0.5, 5, 40], interpolation="natural_cubic"
        )["Germany"]
        fitted = fixedincome.get_nelson_siegel_svensson(
            countries="Germany", maturities=["6M", "5Y", "40Y"]
        )["Germany"]
        carry = fixedincome.get_carry_and_roll_down(
            countries="Germany", maturities=[5, 40]
        )

    assert forward.loc[[0.5, 40]].isna().all().all()
    assert forward.loc[5].notna().all()
    assert np.isnan(par.loc[40]) and not np.isnan(par.loc[5])
    assert not np.isnan(forwards.loc[2, 10])
    assert np.isnan(forwards.loc[0.5, 10]) and np.isnan(forwards.loc[2, 40])
    assert zero[["6M", "40Y"]].isna().all().all() and zero["5Y"].notna().all()
    assert fitted[["6M", "40Y"]].isna().all().all() and fitted["5Y"].notna().all()
    assert carry.xs("40Y", axis=1, level="Maturity").isna().all().all()
    assert carry.xs("5Y", axis=1, level="Maturity").notna().any().any()
    assert (
        "40Y lies beyond the maturities the Germany yield curve quotes" in caplog.text
    )


def test_a_curve_whose_short_end_is_quoted_on_some_days_only(fixedincome):
    # On the days without bills the 3-month zero rate is empty, not the 2-year rate.
    zero = fixedincome.get_zero_coupon_curve(
        countries="Canada", maturities=["3M", "5Y"], interpolation="linear_par"
    )["Canada"]
    curve = bills_on_wednesdays(simulated_curves(start="2024-01-01")).loc[START:END]
    with_bills = curve.index[curve["3M"].notna()]

    assert zero["3M"].dropna().index.isin(with_bills).all()
    assert zero["5Y"].notna().any()
