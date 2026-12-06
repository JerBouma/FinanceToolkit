"""Tests for the reasons an MCP tool call without data returns."""

import json

import pandas as pd
import pytest

from financetoolkit import helpers
from financetoolkit.mcp_server.registry import diagnostics_model
from financetoolkit.mcp_server.registry.formatting_model import format_result
from financetoolkit.utilities.logger_model import get_logger
from tests.mcp_server.answers import read_answer


def test_a_missing_key_is_answered_with_how_to_pass_one():
    fmp = diagnostics_model.summarize_reasons(
        [
            "No FinancialModelingPrep API key found. Pass it via the api_key argument.",
            "get_economic_calendar could not be calculated. ValueError: ...",
        ]
    )
    fred = diagnostics_model.summarize_reasons(
        ["No FRED API key found. Register for free."]
    )

    assert fmp == diagnostics_model.FMP_KEY_HINT and "X-FMP-API-Key" in fmp
    assert fred == diagnostics_model.FRED_KEY_HINT and "X-FRED-API-Key" in fred


def test_specific_reasons_come_before_the_generic_message_and_credentials_are_redacted():
    reason = diagnostics_model.summarize_reasons(
        [
            "get_x could not be calculated. ValueError: nothing",
            "OECD API rate limit reached (429 Too Many Requests).",
            "Could not reach BIS (404 for url: https://x.org/data?apikey=SECRET&format=csv).",
            "OECD API rate limit reached (429 Too Many Requests).",
        ]
    )

    assert reason == (
        "OECD API rate limit reached (429 Too Many Requests). | "
        "Could not reach BIS (404 for url: https://x.org/data?apikey=***&format=csv)."
    )
    assert diagnostics_model.summarize_reasons(["get_x could not be calculated."]) == (
        "get_x could not be calculated."
    )
    assert diagnostics_model.summarize_reasons([]) is None


def test_messages_are_captured_per_call_including_worker_threads():
    logger = get_logger()

    def worker(number):
        logger.warning("worker %s could not reach its source", number)
        return number

    with diagnostics_model.capture_call_messages() as messages:
        logger.error("the call itself failed")
        logger.info("informational, not a reason")
        helpers.run_in_parallel(worker, [(1,), (2,)])

    logger.warning("logged after the call, not part of it")

    assert sorted(messages) == [
        "the call itself failed",
        "worker 1 could not reach its source",
        "worker 2 could not reach its source",
    ]


def test_a_response_without_data_carries_the_reason():
    assert read_answer(format_result(pd.DataFrame(), reason="A key is required.")) == {
        "error": "No data available.",
        "reason": "A key is required.",
    }
    assert read_answer(format_result(None)) == {"error": "No data available."}


def test_an_empty_result_is_not_cached(tmp_path, monkeypatch):
    from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider

    provider = ToolkitProvider(
        cache_ttl=3600, database_location=str(tmp_path / "cache.db")
    )
    results = [pd.DataFrame(), pd.DataFrame({"United States": [0.04]})]
    monkeypatch.setattr(
        provider,
        "call_standalone_module_functionality",
        lambda **kwargs: results.pop(0),
    )

    arguments = {
        "module_name": "economics",
        "method_name": "get_x",
        "category": "standalone",
        "countries": ["United States"],
        "start_date": "2026-01-01",
        "end_date": "2026-10-01",
    }

    assert provider.call_method(**arguments).empty
    # The empty answer was not stored, so the second call reaches the source again.
    assert provider.call_method(**arguments).iloc[0, 0] == 0.04


@pytest.mark.parametrize(
    "warning",
    [
        "No currency found for AAA: the currency of their prices is unknown, so they are "
        "not converted to EUR.",
        "No exchange rate to EUR is available up to 2022-01-07 for AAA, so their prices up "
        "to that date are left out and their returns start after it.",
    ],
)
def test_an_answer_without_a_currency_or_exchange_rate_is_not_cached(
    tmp_path, monkeypatch, warning
):
    from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider

    provider = ToolkitProvider(
        cache_ttl=3600, database_location=str(tmp_path / "cache.db")
    )
    results = [pd.DataFrame({"AAA": [0.0]}), pd.DataFrame({"AAA": [-0.2]})]

    def calculate(**kwargs):
        if len(results) > 1:
            get_logger().warning(warning)
        return results.pop(0)

    monkeypatch.setattr(provider, "call_standalone_module_functionality", calculate)

    arguments = {
        "module_name": "economics",
        "method_name": "get_x",
        "category": "standalone",
        "countries": ["United States"],
        "start_date": "2026-01-01",
        "end_date": "2026-10-01",
    }

    with diagnostics_model.capture_call_messages():
        assert provider.call_method(**arguments).iloc[0, 0] == 0.0
        # Once it is found the answer differs, so the first one was not stored.
        assert provider.call_method(**arguments).iloc[0, 0] == -0.2  # noqa: PLR2004
        assert provider.call_method(**arguments).iloc[0, 0] == -0.2  # noqa: PLR2004
    assert not results


def test_the_key_hints_survive_redaction_and_logs_are_redacted():
    import logging

    from financetoolkit.utilities.logger_model import RedactingFilter, redact

    for hint in (diagnostics_model.FMP_KEY_HINT, diagnostics_model.FRED_KEY_HINT):
        assert redact(hint) == hint
        # A key in a URL ends up in proxy logs and browser history, so it isn't advised.
        assert "_api_key=" not in hint

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        (
            "1.2.3.4",
            "POST",
            "/mcp?fmp_api_key=SECRET123&fred_api_key=FREDSECRET",
            "1.1",
            200,
        ),
        None,
    )
    RedactingFilter().filter(record)
    assert "SECRET" not in record.getMessage()
    assert "fmp_api_key=***" in record.getMessage()


def test_a_long_list_is_cut_to_the_response_size():
    answer = read_answer(format_result(list(range(200_000)), max_characters=1_000))

    assert len(json.dumps(answer["data"])) <= 1_000
    assert answer["data"][:3] == [0, 1, 2]
    assert "of 200000 values" in answer["_notes"][-1]


def test_a_ticker_without_the_expiry_is_noted_with_its_dates_not_as_unknown(
    monkeypatch, options_module
):
    import asyncio

    from financetoolkit.mcp_server import mcp_controller
    from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider
    from financetoolkit.options import options_model

    expiry_dates = {"AAPL": ["2026-12-04", "2026-12-18"], "MSFT": ["2026-12-18"]}

    def fake_option_chains(tickers, expiration_date, put_option=False):  # noqa: ARG001
        chain = pd.DataFrame(
            {
                "Bid": [1.0],
                "Ask": [1.1],
                "Change": [0.1],
                "Percent Change": [0.01],
                "Implied Volatility": [0.3],
            },
            index=pd.MultiIndex.from_tuples(
                [(tickers[0], 100.0)], names=["Ticker", "Strike Price"]
            ),
        )
        return chain if expiration_date in expiry_dates[tickers[0]] else pd.DataFrame()

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        return options_module.get_option_chains(
            expiration_date=kwargs.get("expiration_date")
        )

    monkeypatch.setattr(
        options_model, "get_option_expiry_dates", lambda ticker: expiry_dates[ticker]
    )
    monkeypatch.setattr(options_model, "get_option_chains", fake_option_chains)
    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)

    answer = read_answer(
        asyncio.run(
            mcp_controller.mcp.call_tool(
                "options",
                {
                    "indicator": "get_option_chains",
                    "tickers": "AAPL,MSFT",
                    "expiration_date": "2026-12-04",
                },
            )
        )[0].text
    )

    assert {row["Ticker"] for row in answer["data"]} == {"AAPL"}
    assert answer["_notes"] == [
        "No options data is available for MSFT expiring on 2026-12-04, so it is left "
        "out. Its expiration dates are 2026-12-18."
    ]


def test_an_implied_move_from_stale_quotes_is_a_note():
    message = (
        "EZU 2026-12-18: the 65 call has no two-sided quote and is priced at its last trade of "
        "2026-11-09 (open interest 1), so the implied move may not reflect the live market."
    )

    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_a_rolling_transform_emptied_by_a_skipped_period_is_a_note():
    message = (
        "United States has no value for 2025-10, so every 12-period window of 'sma:12' that "
        "includes it is missing."
    )

    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_warnings_that_qualify_an_answer_with_data_become_notes():
    messages = [
        "There are 2 yearly returns between 2024-11-01 and 2026-10-30, too few for a "
        "covariance or correlation. Use a longer date range or a higher frequency period than yearly.",
        "The weights sum to 0.8000 and are scaled to one.",
        "The weights sum to 0.8000: the rest, 0.2000, is held as cash at the risk free rate.",
        "Could not determine the currency of the benchmark ^GSPC, so its prices are left "
        "unconverted and assumed to be in the currency of the transactions.",
        "The assets' prices are in different currencies (EUR, USD) and are not converted: "
        "each return is in its asset's own listing currency.",
        "No currency found for ^GSPC, VOD.L: the currency of their prices is unknown, so "
        "they are not converted to EUR.",
        "The intraday data is in the currency each ticker is listed in, not converted to EUR.",
        "No exchange rate to EUR is available up to 2003-11-28 for SPY, so their prices up to "
        "that date are left out and their returns start after it.",
        "No exchange rate to EUR is available for SPY (USD), so they have no prices in EUR.",
        "No exchange rate to EUR is available between 2000-03-14 and 2002-10-09 for SPY "
        "(EURUSD=X), so there are no prices in EUR. The prices between 2000-03-14 and "
        "2002-10-09 are left out.",
        "Obtaining historical data for 2 ticker(s)",
    ]

    assert diagnostics_model.missing_data_notes(messages) == messages[:-1]


def test_option_inputs_from_less_than_a_year_of_prices_are_a_note():
    message = (
        "There are 120 daily returns of SPY up to 2026-11-27, less than a year, so the "
        "volatility is taken over them and the dividend yield is that of 2026 up to 2026-11-27; set "
        "start_date a year or more before the pricing date for the documented inputs."
    )

    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_the_premium_and_market_values_a_cost_of_capital_rests_on_are_notes():
    messages = [
        "No country equity risk premium is available for the countries MC, so the "
        "historical market risk premium is used for their companies.",
        "The daily prices do not reach back to the end of AAPL's 2021, so the market values of "
        "those periods are left empty: pass an earlier start_date to value them.",
    ]

    assert diagnostics_model.missing_data_notes(messages) == messages
