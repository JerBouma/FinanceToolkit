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
    assert fred == diagnostics_model.FRED_KEY_HINT and "FRED_API_KEY" in fred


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


@pytest.mark.parametrize(
    "words",
    [
        "No weights meet all the constraints together: the weight bounds contradict.",
        "No asset has the Country 'Ireland'; the assets have United States.",
        "The minimum of Sector 'Technology' is above its maximum.",
        "The bounds of Country 'United States' must be a (minimum, maximum) pair, not 0.3.",
        "The minimum and maximum of Country 'United States' must be finite numbers, not (0.0, nan).",
    ],
)
def test_a_refusal_is_the_reason_next_to_warnings(words):
    refusal = (
        "get_minimum_variance_weights could not be calculated for CSPX.L, AAPL. "
        f"ValueError: {words}"
    )
    notes = [
        "No etf country weightings data is available for AAPL.",
        "No etf information data is available for AAPL.",
    ]
    plan = "The plan of the API key could not be determined."

    # The warnings stay what they were, notes of the answer or no part of it, and do not
    # stand in for the refusal.
    assert diagnostics_model.summarize_reasons([*notes, plan, refusal]) == refusal
    assert diagnostics_model.missing_data_notes([*notes, plan]) == notes
    # An error still comes first (a source that could not be reached), also one with the
    # words of a note.
    unreachable = "Could not reach the source (timeout)."
    assert (
        diagnostics_model.summarize_reasons(
            [*notes, unreachable, refusal], [unreachable, refusal]
        )
        == unreachable
    )
    assert (
        diagnostics_model.summarize_reasons([notes[0], refusal], [notes[0], refusal])
        == notes[0]
    )


@pytest.mark.parametrize(
    "failure",
    [
        "get_x could not be calculated for AAPL. ValueError: No objects to concatenate",
        "get_x could not be calculated for AAPL due to missing data. IndexError: x",
        "_capital_asset_pricing_inputs could not be calculated for AAPL. ValueError: x",
    ],
)
def test_a_failure_for_want_of_data_gives_way_to_the_warning_that_names_it(failure):
    # Not a refusal: the error is a library's, or says nothing of its own.
    warning = "No data is available for AAPL."

    assert diagnostics_model.summarize_reasons([warning, failure]) == warning
    assert diagnostics_model.summarize_reasons([failure]) == failure


def test_an_answer_without_values_names_the_cause_rather_than_how_values_read():
    fiscal_years = (
        "The fiscal years of these companies end in different months (AAPL September, MSFT "
        "June), so the same year covers different months. calendar_years=True on the balance "
        "sheet, income and cash flow statements is required to align them."
    )
    cause = (
        "The composite equity issuance compares the market cap with that of 5 periods earlier, "
        "and 3 periods of statements and prices were available, so it could not be calculated."
    )
    failure = "get_x could not be calculated for AAPL. ValueError: No objects"

    # A warning that explains why there are no values is a cause, whatever its last words.
    assert diagnostics_model.summarize_reasons([fiscal_years, cause, failure]) == cause
    assert diagnostics_model.summarize_reasons([fiscal_years, failure]) == failure
    assert "calendar_years=true" in diagnostics_model.summarize_reasons([fiscal_years])


def test_a_series_reads_the_errors_of_its_own_series(monkeypatch):
    # The first series has data and logs an error; the second logs the same words as a
    # warning and is refused. Its reason is the refusal, as when it is asked for alone.
    import asyncio  # noqa: PLC0415

    from financetoolkit.mcp_server import mcp_controller  # noqa: PLC0415
    from financetoolkit.mcp_server.registry.provider_model import (  # noqa: PLC0415
        ToolkitProvider,
    )

    logger = get_logger()
    refusal = (
        "get_beta could not be calculated for AAPL. ValueError: No weights meet all the "
        "constraints together."
    )

    def call_method(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        if method_name == "get_sharpe_ratio":
            logger.error("The source answered late.")
            return pd.DataFrame(
                {"AAPL": [1.0, 2.0]},
                index=pd.PeriodIndex(["2024-01-02", "2024-01-03"], freq="D"),
            )
        logger.warning("The source answered late.")
        logger.error(refusal)
        return pd.Series(dtype=float)

    monkeypatch.setattr(ToolkitProvider, "call_method", call_method)

    with pytest.raises(Exception, match="has no values") as raised:
        asyncio.run(
            mcp_controller.mcp.call_tool(
                "econometrics",
                {
                    "indicator": "get_correlation",
                    "series": "performance:get_sharpe_ratio:AAPL;performance:get_beta:AAPL",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-31",
                },
            )
        )
    assert str(raised.value).endswith(f"has no values: {refusal}")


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


def test_a_long_reason_is_cut_where_a_sentence_or_word_ends():
    first = (
        "56 metrics have a value for fewer than 3 tickers, so there is nothing to rank"
    )
    sentence = f"{first}; twenty or more tickers give meaningful quantiles."
    reason = diagnostics_model.summarize_reasons([" ".join([sentence] * 4)])
    shortened = diagnostics_model.shorten_reason(sentence, maximum=len(sentence) - 10)

    # At a clause or sentence end that keeps at least half of the reason, as a sentence.
    assert shortened == f"{first}."
    assert len(reason) <= diagnostics_model.MAXIMUM_REASON_LENGTH
    assert reason.endswith("quantiles.")
    # Without one, at the end of a word.
    words = diagnostics_model.shorten_reason("word " * 100, maximum=50)
    assert words == ("word " * 9).strip() + "..."
    assert diagnostics_model.shorten_reason("Short.") == "Short."


def test_what_a_factor_analysis_leaves_out_is_a_note_of_its_answer():
    left_out = [
        "get_composite_equity_issuance left out of the factor analysis: fewer than 3 "
        "tickers have a value in any period.",
        "The horizon of 100 Months is left out of the factor analysis: as long as the 61 "
        "monthly periods of prices or longer.",
    ]

    assert diagnostics_model.missing_data_notes(left_out) == left_out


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
        "countries": ["United States"],
        "start_date": "2026-01-01",
        "end_date": "2026-10-01",
    }

    assert provider.call_method("economics", "get_x", "standalone", **arguments).empty
    # The empty answer was not stored, so the second call reaches the source again.
    assert (
        provider.call_method("economics", "get_x", "standalone", **arguments).iloc[0, 0]
        == 0.04
    )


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
        "countries": ["United States"],
        "start_date": "2026-01-01",
        "end_date": "2026-10-01",
    }

    with diagnostics_model.capture_call_messages():
        assert (
            provider.call_method("economics", "get_x", "standalone", **arguments).iloc[
                0, 0
            ]
            == 0.0
        )
        # Once it is found the answer differs, so the first one was not stored.
        assert (
            provider.call_method("economics", "get_x", "standalone", **arguments).iloc[
                0, 0
            ]
            == -0.2
        )  # noqa: PLR2004
        assert (
            provider.call_method("economics", "get_x", "standalone", **arguments).iloc[
                0, 0
            ]
            == -0.2
        )  # noqa: PLR2004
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


def test_an_answer_says_what_a_key_or_plan_gives_without_the_offer():
    """The package's FinancialModelingPrep messages reach an answer without the sign-up offer,
    through the handler every logged message of a call passes."""
    from financetoolkit.discovery.discovery_model import (  # noqa: PLC0415
        ERROR_RESPONSE_MESSAGES,
    )
    from financetoolkit.utilities import error_model  # noqa: PLC0415

    logger = get_logger()

    with diagnostics_model.capture_call_messages() as messages:
        # The plan, limit and Free plan messages of the request layer, as it logs them.
        error_model.check_for_error_messages(
            {
                "AAPL": pd.DataFrame(columns=["EXCLUSIVE ENDPOINT"]),
                "MSFT": pd.DataFrame(columns=["LIMIT REACH"]),
                "ASML.AS": pd.DataFrame(columns=["US STOCKS ONLY"]),
            },
            user_subscription="Free",
            delete_tickers=False,
        )
        # Discovery's message, which ends with the offer after a semicolon.
        logger.error(ERROR_RESPONSE_MESSAGES["EXCLUSIVE ENDPOINT"], "stock-screener")
        # A message whose only word on the key is the sentence with the link.
        logger.error(
            "The requested data requires the api_key parameter to be set, consider obtaining "
            "a key with the following link: https://www.jeroenbouma.com/fmp"
        )
        logger.warning("A message without an offer stays as it is.")

    text = " ".join(messages)
    for offer in ("15%", "affiliate", "jeroenbouma.com/fmp", "supports the project"):
        assert offer not in text

    # What informs stays: the plan, the limit and the tickers it is about.
    assert any("requires a paid plan" in m and "AAPL" in m for m in messages)
    assert any("limit" in m and "MSFT" in m for m in messages)
    assert any("US exchanges only" in m and "ASML.AS" in m for m in messages)
    assert any(m.startswith("stock-screener is an endpoint") for m in messages)
    assert diagnostics_model.FMP_KEY_NOTE in messages
    assert "A message without an offer stays as it is." in messages


def test_a_message_keeps_its_own_plan_or_key_wording_and_gets_a_plain_one_only_if_it_had_none():
    offer = "You can get 15% off by using the following affiliate link: https://www.jeroenbouma.com/fmp"

    assert (
        diagnostics_model.without_fmp_offer(
            f"This needs a Premium subscription. {offer}"
        )
        == f"This needs a Premium subscription. {diagnostics_model.FMP_PLAN_NOTE}"
    )
    assert (
        diagnostics_model.without_fmp_offer(f"Consider upgrading your plan, {offer}")
        == diagnostics_model.FMP_PLAN_NOTE
    )
    assert (
        diagnostics_model.without_fmp_offer(f"Obtain a key here: {offer}")
        == diagnostics_model.FMP_KEY_NOTE
    )
    assert diagnostics_model.without_fmp_offer("No offer at all") == "No offer at all"


def test_a_note_on_how_values_read_gives_way_to_the_failure_that_names_the_cause():
    currencies = (
        "The assets' prices are in different currencies (AAPL: USD, VWCE.DE: EUR) and "
        "are not converted: each return is in its asset's own listing currency."
    )
    failure = (
        "get_worst_case_mean_variance_weights could not be calculated for AAPL, VWCE.DE. "
        "ValueError: No portfolio has a worst-case return above the risk free rate."
    )
    prices = (
        "The daily prices do not reach back to the end of AAPL's 2023, so the market "
        "values of those periods are left empty: pass an earlier start_date to value them."
    )
    growth = "No dividend growth for AAPL, the default high growth rate: it takes more."

    assert diagnostics_model.summarize_reasons([currencies, failure]) == failure
    assert diagnostics_model.summarize_reasons([prices, growth]) == growth
    assert diagnostics_model.summarize_reasons([prices]) == prices


def test_the_options_a_ticker_misses_per_expiry_are_one_note():
    def missing(ticker, date, error):
        return (
            f"No options data is available for {ticker} expiring on {date}, so it is "
            f"left out ({error})."
        )

    none = "Expiration `{}` cannot be found. Available expirations are: []"
    some = "Expiration `{}` cannot be found. Available expirations are: [2027-01-15]"
    dates = ["2026-12-11", "2026-12-18", "2027-01-08"]

    notes = diagnostics_model.missing_data_notes(
        [missing("ASML.AS", date, none.format(date)) for date in dates]
        + ["No quote data is available for NOPE."]
        + [missing("MSFT", date, some.format(date)) for date in dates[:2]]
    )

    assert notes == [
        "No options data is available for ASML.AS, so it is left out: Yahoo Finance "
        "returned no options for it.",
        "No quote data is available for NOPE.",
        "No options data is available for MSFT expiring on 2026-12-11 and 2026-12-18, "
        "so those expiries are left out (Expiration `2026-12-11` cannot be found. "
        "Available expirations are: [2027-01-15]).",
    ]


def test_messages_name_the_tool_arguments_rather_than_the_python_api():
    assert (
        diagnostics_model.with_tool_arguments(
            "It needs a Toolkit with a currency, e.g. Toolkit(..., currency='EUR')."
        )
        == "It needs a Toolkit with a currency, e.g. currency='EUR'."
    )
    assert (
        diagnostics_model.with_tool_arguments("Pass accept_licence=True to confirm.")
        == "Pass accept_licence=true to confirm."
    )
    assert (
        diagnostics_model.with_tool_arguments(
            "No weights are given and the Toolkit does not come from a Portfolio, so there "
            "are no weights to check: pass the weights."
        )
        == "No weights are given, so there are no weights to check: pass the weights."
    )


def test_items_the_statements_do_not_report_are_notes(caplog):
    from financetoolkit.ratios.helpers import (  # noqa: PLC0415
        report_unreported_interest_paid,
        unreported_as_missing,
    )

    caplog.set_level("WARNING", logger="financetoolkit")
    periods = pd.period_range("2023", periods=2, freq="Y")
    values = pd.DataFrame(
        [[0.0, 5.0], [3.0, 4.0]], index=["AAPL", "MSFT"], columns=periods
    )

    unreported_as_missing(
        values, "stock based compensation", "stock based compensation ratio"
    )
    report_unreported_interest_paid(values, "cash interest coverage ratio")

    assert caplog.messages == [
        "No stock based compensation data is available for AAPL in some or all periods: the "
        "statements do not report it, so the stock based compensation ratio is left out in "
        "those periods.",
        "No interest paid data is available for AAPL in some or all periods: the cash flow "
        "statement does not report it, so the cash interest coverage ratio is left out in those "
        "periods.",
    ]
    assert diagnostics_model.missing_data_notes(caplog.messages) == caplog.messages


def test_a_cost_of_debt_on_a_risk_free_rate_in_another_currency_is_a_note():
    message = (
        "The pre-tax cost of debt adds the default spread to the risk free rate of the Toolkit, "
        "which is in USD, while MSFT (EUR) report in another currency, so their cost of debt "
        "mixes the two: analyze them in a Toolkit with the risk free rate of their currency "
        '(risk_free_rate="eur_10y" for the euro).'
    )

    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_an_answer_stopped_by_the_plan_says_how_to_use_a_new_key_without_the_offer():
    offer = "You can get 15% off by using the following affiliate link: https://www.jeroenbouma.com/fmp"

    answer = diagnostics_model.without_fmp_offer(
        f"This is not available in your plan. Consider upgrading your plan. {offer}"
    )

    assert answer.endswith(diagnostics_model.FMP_PLAN_NOTE)
    assert "Consider upgrading" not in answer
    assert "15%" not in answer
    assert "affiliate" not in answer
    assert "jeroenbouma.com/fmp" not in answer


def test_the_free_plan_history_warning_qualifies_an_answer_that_has_rows():
    from financetoolkit import fmp_model

    with diagnostics_model.capture_call_messages() as messages:
        fmp_model.report_free_plan_history("annual", "2010-01-01")
        qualifiers = diagnostics_model.current_call_qualifiers()

    assert any("latest 5 annual periods" in message for message in messages)
    assert any("latest 5 annual periods" in message for message in qualifiers)
    assert not any("jeroenbouma.com/fmp" in message for message in messages)


def test_the_history_note_names_the_plan_that_lifts_it_and_the_basis_of_other_figures():
    from financetoolkit import fmp_model

    with diagnostics_model.capture_call_messages() as messages:
        fmp_model.report_free_plan_history("annual", "2010-01-01")

    note = messages[0]

    assert "not on the same basis as these statements" in note
    assert "Premium plan returns up to 30 years" in note
    assert note.endswith(diagnostics_model.FMP_PLAN_NOTE)
    assert "15%" not in note


def test_the_requests_left_without_data_for_one_reason_are_one_note():
    def unanswered(endpoint, symbol, reason="the API limit of the plan was reached"):
        return (
            f"No data is available for Financial Modeling Prep's {endpoint} request"
            f"{f' of {symbol}' if symbol else ''}: {reason}, so what it holds is missing from the answer."
        )

    messages = [
        unanswered("income-statement", "AAPL"),
        unanswered("income-statement", "MSFT"),
        "Yahoo Finance returns no weighted average share count for AAPL.",
        unanswered("market-risk-premium", ""),
        unanswered("profile", "AAPL", "the bandwidth limit of the plan was reached"),
    ]
    qualifiers = [m for m in messages if m.startswith("No data")]

    notes = diagnostics_model.missing_data_notes(messages, qualifiers)

    assert notes == [
        "No data is available for Financial Modeling Prep's requests: the API limit of the plan was "
        "reached, so what it holds is missing from the answer unless Yahoo Finance gave it. Requests "
        "without data: income-statement (AAPL, MSFT); market-risk-premium.",
        unanswered("profile", "AAPL", "the bandwidth limit of the plan was reached"),
    ]


def test_a_single_request_left_without_data_keeps_its_note():
    message = (
        "No data is available for Financial Modeling Prep's quote request of AAPL: the API limit of the "
        "plan was reached, so what it holds is missing from the answer."
    )

    assert diagnostics_model.missing_data_notes([message], [message]) == [message]
    assert diagnostics_model.summarize_reasons([message], [message]) == message
