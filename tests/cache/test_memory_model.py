"""Tests for the in-memory store of recent answers."""

import pytest

from financetoolkit.cache import memory_model

BASE = "https://financialmodelingprep.com/stable/"


@pytest.mark.parametrize(
    "endpoint",
    [
        "income-statement?symbol=AAPL",
        "balance-sheet-statement?symbol=AAPL&period=annual",
        "historical-price-eod/full?symbol=AAPL",
        "dividends?symbol=AAPL",
        "splits?symbol=AAPL",
        "profile?symbol=AAPL",
    ],
)
def test_the_stable_endpoints_are_kept_for_a_few_minutes(endpoint):
    assert memory_model.is_stable_endpoint(BASE + endpoint + "&apikey=KEY")


@pytest.mark.parametrize(
    "endpoint",
    [
        "dividends-calendar?from=2026-01-01&to=2026-03-01",
        "splits-calendar?from=2026-01-01&to=2026-03-01",
        "quote?symbol=AAPL",
        "earnings-calendar?from=2026-01-01&to=2026-03-01",
    ],
)
def test_the_calendars_and_quotes_are_always_requested_again(endpoint):
    assert not memory_model.is_stable_endpoint(BASE + endpoint + "&apikey=KEY")
