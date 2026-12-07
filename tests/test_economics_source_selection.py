"""Tests that the faster publisher of a figure keeps a country current when the slower one is
silent, and that an indicator with a quarterly of its own receives the one an MCP call gives.
"""

import pandas as pd
import pytest

from financetoolkit.economics.helpers import extend_with_recent
from financetoolkit.economics.sources import (
    bls_model,
    eurostat_model,
    ibge_model,
    oecd_model,
    ons_model,
)
from financetoolkit.utilities.sources_model import collect_sources

MONTHS = pd.period_range("2026-09", "2026-11", freq="M")
BLS = pd.DataFrame({"United States": [0.042, 0.041, 0.04]}, index=MONTHS)


# ── The faster publisher on its own (#906) ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("history", "label"),
    [
        (pd.DataFrame(), "the slower publisher answered nothing"),
        (
            pd.DataFrame({"Germany": [0.063, 0.063]}, index=MONTHS[:2]),
            "the slower publisher has other countries only",
        ),
        (
            pd.DataFrame(
                {"United States": [float("nan")] * 2, "Germany": [0.063, 0.063]},
                index=MONTHS[:2],
            ),
            "the slower publisher has no figure of the country",
        ),
    ],
)
def test_the_faster_publisher_stands_alone_without_a_history(history, label):
    with collect_sources() as sources:
        extended = extend_with_recent(history, BLS, "United States", {"BLS"})

    assert (
        extended["United States"].dropna().to_dict() == BLS["United States"].to_dict()
    ), label
    assert "BLS" in sources
    # Other countries keep their figures.
    if "Germany" in history:
        assert extended["Germany"].dropna().tolist() == [0.063, 0.063]


def test_the_faster_publisher_only_extends_a_history_it_agrees_with():
    history = pd.DataFrame({"United States": [0.042, 0.041]}, index=MONTHS[:2])
    differing = pd.DataFrame({"United States": [0.05, 0.05, 0.05]}, index=MONTHS)

    with collect_sources() as sources:
        unchanged = extend_with_recent(history, differing, "United States", {"BLS"})

    assert unchanged.equals(history)
    assert "BLS" not in sources
    assert (
        extend_with_recent(history, BLS, "United States").loc[
            "2026-11", "United States"
        ]
        == 0.04
    )


@pytest.fixture(name="silent_oecd")
def fixture_silent_oecd(monkeypatch):
    """Every source of the monthly unemployment rate, with the OECD answering nothing (a
    refused or failed request without a cached copy)."""
    eurostat = pd.DataFrame(
        {"United States": [0.042, 0.041], "Germany": [0.063, 0.063]},
        index=MONTHS[:2],
    )
    monkeypatch.setattr(
        oecd_model, "get_unemployment_rate", lambda **arguments: pd.DataFrame()
    )
    monkeypatch.setattr(bls_model, "get_unemployment_rate", lambda: BLS)
    monkeypatch.setattr(
        eurostat_model, "get_unemployment_rate", lambda start, end: eurostat
    )
    monkeypatch.setattr(ons_model, "get_unemployment_rate", pd.DataFrame)
    monkeypatch.setattr(ibge_model, "get_unemployment_rate", pd.DataFrame)


def test_the_us_unemployment_rate_keeps_the_bls_months_when_the_oecd_is_silent(
    silent_oecd,
):
    from financetoolkit import Economics

    rate = Economics(
        start_date="2026-06-01", end_date="2026-11-30"
    ).get_unemployment_rate(countries="United States")

    assert str(rate.index[-1]) == "2026-11"
    assert rate["United States"].iloc[-1] == pytest.approx(0.04)


# ── quarterly reaches an indicator that takes its own (#906) ───────────────────────────────


@pytest.fixture(name="oecd_quarterly")
def fixture_oecd_quarterly(monkeypatch):
    """The OECD readers of the four indicators with a quarterly of their own, recording it."""
    asked: list[tuple[str, object]] = []
    for reader in (
        "get_rent_prices",
        "get_house_prices",
        "get_household_savings_rate",
        "get_household_debt_to_income_ratio",
    ):
        monkeypatch.setattr(
            oecd_model,
            reader,
            lambda quarterly=None, _reader=reader, **arguments: asked.append(
                (_reader, quarterly)
            )
            or pd.DataFrame(),
        )
    return asked


@pytest.mark.parametrize(
    ("indicator", "tool", "reader"),
    [
        ("get_rent_prices", "macroeconomics", "get_rent_prices"),
        ("get_household_savings_rate", "jobs", "get_household_savings_rate"),
        (
            "get_household_debt_to_income_ratio",
            "jobs",
            "get_household_debt_to_income_ratio",
        ),
    ],
)
def test_quarterly_over_mcp_reaches_an_indicator_with_its_own(
    oecd_quarterly, monkeypatch, tmp_path, indicator, tool, reader
):
    from tests.mcp_server.answers import answer_text

    monkeypatch.setenv("FINANCE_TOOLKIT_CACHE_DB", str(tmp_path / "cache.sqlite"))
    request = {
        "indicator": indicator,
        "countries": "Germany",
        "start_date": "2021-01-01",
        "end_date": "2024-12-31",
    }

    for setting in ({}, {"quarterly": False}, {"quarterly": True}):
        answer_text(tool, {**request, **setting})

    asked = [quarterly for name, quarterly in oecd_quarterly if name == reader]
    # Unset keeps the indicator's own default (quarterly), false gives the annual data.
    assert asked[-3:] == [True, False, True]
