"""Offline tests for the keyless government bond yield curve sources."""

import numpy as np
import pandas as pd
import pytest
import requests

from financetoolkit.cache.cache_controller import clear_active_cache
from financetoolkit.economics.sources import (
    ecb_model as economics_ecb_model,
    nyfed_model,
    treasury_model,
)
from financetoolkit.fixedincome.sources import (
    boc_model,
    bundesbank_model,
    fmp_model as fixedincome_fmp_model,
    norgesbank_model,
    riksbank_model,
)
from financetoolkit.utilities.error_model import InvalidArgumentError


@pytest.fixture(autouse=True)
def isolate_from_the_active_cache():
    """Start every test without an active cache, as another test (e.g. a Toolkit) may
    have left one behind in the same worker, which would answer these fetches instead.
    """
    clear_active_cache()
    yield
    clear_active_cache()


class FakeResponse:
    """The parts of a requests.Response the models use."""

    def __init__(self, payload=None, text=""):
        self._payload = payload
        self.text = text
        self.content = text.encode("utf-8") if text else b"x"
        self.headers = {}

    def json(self):
        return self._payload


def test_bundesbank_curve_handles_either_separator(monkeypatch):
    for separator in (",", ";"):
        text = separator.join(["BBK_SEIS_MATURITY", "TIME_PERIOD", "OBS_VALUE"]) + "\n"
        text += separator.join(["R10XX", "2026-10-01", "3.66"]) + "\n"
        text += separator.join(["R02XX", "2026-10-01", "3.21"]) + "\n"
        text += separator.join(["R02XX", "2026-10-03", "."]) + "\n"
        monkeypatch.setattr(
            bundesbank_model,
            "get_request",
            lambda url, timeout, extra_headers, t=text: FakeResponse(text=t),
        )

        curve = bundesbank_model.get_yield_curve("2026-09-28", "2026-10-03")

        # Weekends are listed without a value and dropped; maturities are in order.
        assert list(curve.columns) == ["2Y", "10Y"]
        assert list(curve.index) == [pd.Period("2026-10-01", "D")]
        assert curve.iloc[0].tolist() == [pytest.approx(0.0321), pytest.approx(0.0366)]


def test_bank_of_canada_curve(monkeypatch):
    payload = {
        "observations": [
            {
                "d": "2026-09-30",
                "V80691344": {"v": "2.39"},
                "BD.CDN.10YR.DQ.YLD": {"v": "3.94"},
            },
            {"d": "2026-10-01", "BD.CDN.10YR.DQ.YLD": {"v": "3.96"}},
        ]
    }
    monkeypatch.setattr(
        boc_model, "get_request", lambda url, timeout: FakeResponse(payload)
    )

    curve = boc_model.get_yield_curve("2026-09-28", "2026-10-02")

    assert curve.loc[pd.Period("2026-09-30", "D"), "3M"] == pytest.approx(0.0239)
    assert curve.loc[pd.Period("2026-10-01", "D"), "10Y"] == pytest.approx(0.0396)
    assert pd.isna(curve.loc[pd.Period("2026-10-01", "D"), "3M"])


def test_norges_bank_curve(monkeypatch):
    text = "TENOR;TIME_PERIOD;OBS_VALUE\n10Y;2026-10-01;4.636\n3Y;2026-10-01;4.85\n"
    monkeypatch.setattr(
        norgesbank_model, "get_request", lambda url, timeout: FakeResponse(text=text)
    )

    curve = norgesbank_model.get_yield_curve("2026-09-28", "2026-10-02")

    assert curve.loc[pd.Period("2026-10-01", "D"), "3Y"] == pytest.approx(0.0485)


def test_riksbank_uses_groups_for_a_year_and_series_beyond(monkeypatch):
    urls = []

    def fake(url, timeout, extra_headers):
        urls.append(url)
        if "ByGroup" in url:
            return FakeResponse(
                [{"seriesId": "SEGVB10YC", "date": "2026-10-01", "value": 3.14}]
            )
        return FakeResponse([{"date": "2026-10-01", "value": 3.14}])

    monkeypatch.setattr(riksbank_model, "get_request", fake)

    recent = riksbank_model.get_yield_curve("2026-09-01", "2026-10-02")
    assert len(urls) == 2 and all("ByGroup" in url for url in urls)
    assert recent.loc[pd.Period("2026-10-01", "D"), "10Y"] == pytest.approx(0.0314)

    urls.clear()
    riksbank_model.get_yield_curve("2020-01-01", "2026-10-02")
    assert len(urls) == len(riksbank_model.YIELD_CURVE_SERIES)


def test_riksbank_waits_for_the_rate_limit(monkeypatch):
    attempts = []
    waits = []

    def fake(url, timeout, extra_headers):
        attempts.append(url)
        if len(attempts) == 1:
            response = requests.Response()
            response.status_code = 429
            response.headers["Retry-After"] = "40"
            raise requests.exceptions.HTTPError(response=response)
        return FakeResponse(
            [{"seriesId": "SEGVB10YC", "date": "2026-10-01", "value": 3.14}]
        )

    monkeypatch.setattr(riksbank_model, "get_request", fake)
    monkeypatch.setattr(riksbank_model.time, "sleep", waits.append)

    curve = riksbank_model.get_yield_curve("2026-09-01", "2026-10-02")

    assert waits == [40.0]
    assert not curve.empty


def test_curve_combines_countries_sorted_by_maturity(monkeypatch):
    from financetoolkit import FixedIncome

    days = pd.period_range("2026-09-30", "2026-10-01", freq="D")
    norway = pd.DataFrame({"10Y": [0.046, 0.0464], "3Y": [0.048, 0.0485]}, index=days)
    monkeypatch.setattr(
        norgesbank_model,
        "get_yield_curve",
        lambda start, end: norway,
    )

    fixedincome = FixedIncome(start_date="2026-09-01", end_date="2026-10-02")
    curve = fixedincome.get_government_bond_yield_curve(countries=["Norway", "China"])

    assert list(curve.columns) == [("Norway", "3Y"), ("Norway", "10Y")]
    assert curve.loc[pd.Period("2026-10-01", "D"), ("Norway", "10Y")] == pytest.approx(
        0.0464
    )


def test_treasury_rates_fall_back_without_a_working_key(monkeypatch):
    from financetoolkit import FixedIncome

    days = pd.period_range("2026-10-01", periods=1, freq="D")
    curve = pd.DataFrame(
        {"1 Mo": [0.0417], "1.5 Month": [0.0418], "10 Yr": [0.0528]}, index=days
    )
    monkeypatch.setattr(treasury_model, "get_yield_curve", lambda *args: curve)

    def refused(**kwargs):
        raise ValueError("Your plan does not include this endpoint")

    monkeypatch.setattr(fixedincome_fmp_model, "get_treasury_rates", refused)

    for api_key in ("", "key"):
        rates = FixedIncome(
            start_date="2026-09-01", end_date="2026-10-02", api_key=api_key
        ).get_treasury_rates()

        # FinancialModelingPrep's names, without the maturities it does not publish.
        assert list(rates.columns) == ["1 Month", "10 Year"]
        assert rates.index.name == "Date"
        assert rates.iloc[0, 1] == pytest.approx(0.0528)


def test_convergence_yields_keep_the_euro_series_of_adopters(monkeypatch):
    from financetoolkit.economics.sources import ecb_model

    text = (
        "KEY,REF_AREA,CURRENCY_TRANS,TIME_PERIOD,OBS_VALUE\n"
        "x,HR,HRK,2026-07,9.99\nx,HR,EUR,2026-07,3.58\nx,FR,EUR,2026-07,3.85\nx,PL,PLN,2026-07,5.50\n"
    )
    monkeypatch.setattr(
        ecb_model, "get_request", lambda url, timeout: FakeResponse(text=text)
    )

    yields = ecb_model.get_long_term_convergence_yields("2026-01-01", "2026-09-30")

    assert yields.loc[pd.Period("2026-07", "M")].to_dict() == {
        "France": pytest.approx(0.0385),
        "Croatia": pytest.approx(0.0358),
        "Poland": pytest.approx(0.055),
    }


def test_monthly_curve_includes_other_eu_members(monkeypatch):
    from financetoolkit import FixedIncome

    months = pd.period_range("2026-07", "2026-08", freq="M")
    convergence = pd.DataFrame(
        {"France": [0.0385, 0.04], "Italy": [0.0388, 0.0399]}, index=months
    )
    monkeypatch.setattr(
        economics_ecb_model,
        "get_long_term_convergence_yields",
        lambda start, end: convergence,
    )

    curve = FixedIncome(
        start_date="2026-07-01", end_date="2026-08-31"
    ).get_government_bond_yield_curve(countries=["France"], period="monthly")

    assert list(curve.columns) == [("France", "10Y")]
    assert curve.iloc[-1, 0] == pytest.approx(0.04)


def test_hqm_curve_and_spread_are_monthly_decimals(monkeypatch):
    from financetoolkit.fixedincome.sources import fred_model

    days = pd.PeriodIndex(["2026-07-01", "2026-08-01"], freq="D")

    def fake(series_ids, start, end, api_key):
        values = {"HQMCB10YRP": 5.47, "GS10": 4.68, "HQMCB10YR": 5.58, "HQMCB6MT": 4.13}
        return pd.DataFrame(
            {sid: [values.get(sid, 5.0)] * 2 for sid in series_ids}, index=days
        )

    monkeypatch.setattr(fred_model, "get_fred_data", fake)

    curve = fred_model.get_hqm_corporate_bond_yield_curve(
        "spot", "2026-01-01", "2026-09-30", "key"
    )
    spread = fred_model.get_hqm_corporate_bond_spread("2026-01-01", "2026-09-30", "key")

    assert curve.index.freqstr.startswith("M")
    assert list(curve.columns)[:2] == ["6M", "1Y"] and len(curve.columns) == 17
    assert curve.loc[pd.Period("2026-08", "M"), "10Y"] == pytest.approx(0.0558)
    assert spread.loc[pd.Period("2026-08", "M"), "10Y"] == pytest.approx(0.0079)


def test_moodys_monthly_spreads_include_the_default_spread(monkeypatch):
    from financetoolkit.fixedincome.sources import fred_model

    days = pd.PeriodIndex(["2026-08-01"], freq="D")
    values = {"AAA": 6.03, "BAA": 6.47, "GS10": 4.83}
    monkeypatch.setattr(
        fred_model,
        "get_fred_data",
        lambda series_ids, start, end, api_key: pd.DataFrame(
            {sid: [values[sid]] for sid in series_ids}, index=days
        ),
    )

    spreads = fred_model.get_moodys_corporate_bond_spreads(
        "monthly", "2026-01-01", "2026-09-30", "key"
    )

    assert spreads.iloc[0].to_dict() == {
        "Aaa": pytest.approx(0.012),
        "Baa": pytest.approx(0.0164),
        "Baa - Aaa": pytest.approx(0.0044),
    }


def test_excess_bond_premium_is_parsed_into_decimals(monkeypatch):
    from financetoolkit.economics.sources import frb_model

    text = "date,gz_spread,ebp,est_prob\n6/1/2026,0.8608,-0.2886,0.1153\n7/1/2026,0.8423,-0.3191,0.1080\n"
    monkeypatch.setattr(
        frb_model, "get_request", lambda url, timeout: FakeResponse(text=text)
    )

    premium = frb_model.get_excess_bond_premium()

    assert premium.loc[pd.Period("2026-07", "M")].to_dict() == {
        "GZ Credit Spread": pytest.approx(0.008423),
        "Excess Bond Premium": pytest.approx(-0.003191),
        "Recession Probability": pytest.approx(0.108),
    }


def test_credit_methods_need_a_fred_key_and_valid_arguments():
    from financetoolkit import FixedIncome

    # The Moody's yields are only on FRED; the HQM curve also comes from the Treasury.
    without_key = FixedIncome(fred_api_key="")
    assert without_key.get_moodys_corporate_bond_yields().empty
    with pytest.raises(InvalidArgumentError, match="rate must be one of"):
        without_key.get_hqm_corporate_bond_yield_curve(rate="forward")

    with_key = FixedIncome(fred_api_key="key")
    with pytest.raises(InvalidArgumentError, match="rate must be one of"):
        with_key.get_hqm_corporate_bond_yield_curve(rate="forward")
    with pytest.raises(InvalidArgumentError, match="period must be one of"):
        with_key.get_moodys_corporate_bond_yields(period="hourly")


def test_bundesbank_breakeven_inflation_is_interpolated_to_constant_maturities(
    monkeypatch,
):
    listing = (
        "BBK_SEIS_ISIN;BBK_TITLE_ENG;TIME_PERIOD;OBS_VALUE\n"
        "DE0001030567;Inflationsindex. Bund (26);2026-10-01;0.5\n"
        "DE0001030559;Inflationsindex. Bund (30);2026-10-01;1.0\n"
        "DE0001030583;Inflationsindex. Bund (33);2026-10-01;1.2\n"
        "DE0001102580;Bund (32);2026-10-01;2.9\n"
    )
    real = (
        "BBK_SEIS_ISIN;TIME_PERIOD;OBS_VALUE\n"
        "DE0001030567;2026-10-01;-5.0\n"
        "DE0001030559;2026-10-01;1.0\n"
        "DE0001030583;2026-10-01;1.2\n"
        "DE0001030583;2026-10-03;.\n"
    )
    # A nominal curve linear in the maturity: 2.5% plus 0.1% per year.
    nominal = "BBK_SEIS_MATURITY;TIME_PERIOD;OBS_VALUE\n" + "".join(
        f"R{years:02d}XX;2026-10-01;{2.5 + 0.1 * years}\n" for years in range(1, 11)
    )

    def fake(url, timeout, extra_headers):
        if "BBSIS" in url:
            return FakeResponse(text=nominal)
        return FakeResponse(text=listing if "lastNObservations" in url else real)

    monkeypatch.setattr(bundesbank_model, "get_request", fake)

    bonds = bundesbank_model.get_inflation_linked_bonds()
    breakeven = bundesbank_model.get_breakeven_inflation("2026-09-28", "2026-10-03")
    real_curve = bundesbank_model.get_real_yield_curve("2026-09-28", "2026-10-03")

    # Only the inflation-indexed bonds are listed, maturing on 15 April.
    assert bonds["Maturity"].to_dict() == {
        "DE0001030567": pd.Timestamp("2026-04-15"),
        "DE0001030559": pd.Timestamp("2030-04-15"),
        "DE0001030583": pd.Timestamp("2033-04-15"),
    }

    # The 2026 bond has less than two years left and is left out, so only 5Y lies between
    # the remaining maturities of the other two (3.5 and 6.5 years).
    day = pd.Timestamp("2026-10-01")
    years = [
        (pd.Timestamp(f"{year}-04-15") - day).days / 365.25 for year in (2030, 2033)
    ]
    per_bond = [0.025 + 0.001 * years[0] - 0.010, 0.025 + 0.001 * years[1] - 0.012]
    assert list(breakeven.columns) == ["5Y"]
    assert list(breakeven.index) == [pd.Period("2026-10-01", "D")]
    assert breakeven.iloc[0, 0] == pytest.approx(np.interp(5, years, per_bond))
    assert real_curve.iloc[0, 0] == pytest.approx(np.interp(5, years, [0.010, 0.012]))


def test_bundesbank_survey_inflation_expectations_add_the_yield_back(monkeypatch):
    real = (
        "BBK_SEIS_MATURITY;TIME_PERIOD;OBS_VALUE\n"
        "R05XX;2026-09;1.414\n"
        "R10XX;2026-09;1.486\n"
    )
    outstanding = (
        "BBK_SEIS_MATURITY;TIME_PERIOD;OBS_VALUE\n"
        "R0506;2026-09;3.64\n"
        "R0910;2026-09;3.63\n"
    )
    urls = []

    def fake(url, timeout, extra_headers):
        urls.append(url)
        return FakeResponse(text=real if "BBSEI" in url else outstanding)

    monkeypatch.setattr(bundesbank_model, "get_request", fake)

    expectations = bundesbank_model.get_survey_inflation_expectations(
        "2026-09-01", "2026-09-30"
    )

    # Monthly series are requested by month only.
    assert all("startPeriod=2026-09&endPeriod=2026-09" in url for url in urls)
    assert list(expectations.columns) == ["5Y", "10Y"]
    assert list(expectations.index) == [pd.Period("2026-09", "M")]
    assert expectations.iloc[0].tolist() == [
        pytest.approx(0.02226),
        pytest.approx(0.02144),
    ]


def test_bundesbank_curve_keeps_the_cached_days_for_a_span_without_data(
    monkeypatch, tmp_path
):
    """A Saturday comes back as a header without rows; the cached Friday stays."""
    from financetoolkit.cache import cache_controller  # noqa: PLC0415

    cache_controller.set_active_cache(
        cache_controller.Cache(location=tmp_path / "cache.db")
    )
    friday = "BBK_SEIS_MATURITY,TIME_PERIOD,OBS_VALUE\nR10XX,2026-10-02,3.66\n"
    monkeypatch.setattr(
        bundesbank_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse(text=friday),
    )
    bundesbank_model.get_yield_curve("2026-09-28", "2026-10-02")

    # What the Bundesbank returns for a span without observations.
    header_only = "﻿DATAFLOW\r\n" + "\r\n" * 30
    monkeypatch.setattr(
        bundesbank_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse(text=header_only),
    )

    curve = bundesbank_model.get_yield_curve("2026-09-28", "2026-10-03")

    assert list(curve.index) == [pd.Period("2026-10-02", "D")]
    assert curve.loc[pd.Period("2026-10-02", "D"), "10Y"] == pytest.approx(0.0366)


def test_an_unreadable_span_serves_the_cached_history(tmp_path):
    """A response that cannot be read for the missing part leaves the cache in place."""
    from financetoolkit.cache import cache_controller, policy_model  # noqa: PLC0415
    from financetoolkit.economics.helpers import collect_ranged_data  # noqa: PLC0415

    cache_controller.set_active_cache(
        cache_controller.Cache(location=tmp_path / "cache.db")
    )
    history = pd.DataFrame(
        {"10Y": [0.03, 0.031]},
        index=pd.PeriodIndex(["2026-10-01", "2026-10-02"], freq="D"),
    )

    def unreadable(fetch_start, fetch_end):
        raise ValueError("The response is missing the TIME_PERIOD column(s).")

    arguments = {
        "source": policy_model.BUNDESBANK,
        "dataset": "series",
        "entity": "test_series",
        "start_date": "2026-10-01",
        "description": "test series",
    }
    collect_ranged_data(
        fetch=lambda start, end: history, end_date="2026-10-02", **arguments
    )

    served = collect_ranged_data(fetch=unreadable, end_date="2026-10-05", **arguments)

    assert served["10Y"].tolist() == [0.03, 0.031]

    # Without any cached history the error still surfaces.
    cache_controller.clear_active_cache()
    with pytest.raises(ValueError, match="TIME_PERIOD"):
        collect_ranged_data(fetch=unreadable, end_date="2026-10-05", **arguments)


def test_a_failed_fred_request_does_not_show_the_api_key(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    def refused(url, **kwargs):  # noqa: ARG001
        raise requests.exceptions.ConnectionError(
            "Max retries exceeded with url: /fred/series/observations"
            "?series_id=GS10&api_key=SECRETKEY123&file_type=json"
        )

    monkeypatch.setattr(fred_model, "get_request", refused)

    # An unreachable FRED is reported and answered with no data, as the other sources are.
    assert fred_model._request_series(
        "GS10", "2026-01-01", "2026-02-01", "SECRETKEY123"
    ).empty
    assert "FRED series GS10: FRED could not be reached" in caplog.text
    assert "SECRETKEY123" not in caplog.text


def test_the_term_premium_keeps_the_requested_maturities_at_month_end(monkeypatch):
    from financetoolkit import FixedIncome

    days = pd.period_range("2026-09-29", "2026-10-01", freq="D")
    columns = pd.MultiIndex.from_tuples(
        [
            (component, maturity)
            for component in ("Term Premium", "Expected Short Rate", "Fitted Yield")
            for maturity in ("1Y", "2Y", "10Y")
        ]
    )
    term_premium = pd.DataFrame(
        np.arange(27, dtype=float).reshape(3, 9) / 1000, index=days, columns=columns
    )
    monkeypatch.setattr(nyfed_model, "get_term_premium", lambda: term_premium)

    fixedincome = FixedIncome(start_date="2026-09-01", end_date="2026-10-31")
    monthly = fixedincome.get_term_premium(period="monthly", maturity_years="2,10")

    assert list(monthly.columns.get_level_values(1).unique()) == ["2Y", "10Y"]
    # The last day of September (the 30th) is the month-end value.
    assert monthly.loc[pd.Period("2026-09", "M"), ("Term Premium", "10Y")] == (
        pytest.approx(
            term_premium.loc[pd.Period("2026-09-30", "D"), ("Term Premium", "10Y")]
        )
    )
    assert list(monthly.index) == [pd.Period("2026-09", "M"), pd.Period("2026-10", "M")]


def test_treasury_rates_keep_the_maturities_asked_for(monkeypatch):
    from financetoolkit import FixedIncome

    days = pd.period_range("2026-10-01", periods=1, freq="D")
    curve = pd.DataFrame(
        {
            "1 Mo": [0.0417],
            "6 Mo": [0.042],
            "2 Yr": [0.045],
            "10 Yr": [0.0528],
            "30 Yr": [0.055],
        },
        index=days,
    )
    monkeypatch.setattr(treasury_model, "get_yield_curve", lambda *args: curve)
    fixedincome = FixedIncome(start_date="2026-09-01", end_date="2026-10-02")

    # Labels as the other curve methods take them, or years, in the order asked for.
    assert list(fixedincome.get_treasury_rates(maturities="2Y,10Y,30Y").columns) == [
        "2 Year",
        "10 Year",
        "30 Year",
    ]
    assert list(
        fixedincome.get_treasury_rates(maturities=[10, "6M", 1 / 12]).columns
    ) == [
        "10 Year",
        "6 Month",
        "1 Month",
    ]
    assert len(fixedincome.get_treasury_rates().columns) == 5  # noqa: PLR2004
    # A maturity the curve does not have is an error, not every maturity.
    with pytest.raises(InvalidArgumentError):
        fixedincome.get_treasury_rates(maturities="4Y")


class FredBody:
    """A FRED answer that is not observations: an HTML page, an empty body or a list."""

    def __init__(self, text):
        self.text = text

    def json(self):
        import json

        return json.loads(self.text)


@pytest.mark.parametrize("body", ["<!DOCTYPE html><html></html>", "", "[]"])
def test_a_fred_answer_without_observations_is_reported_as_no_data(
    monkeypatch, caplog, body
):
    from financetoolkit.fixedincome.sources import fred_model

    monkeypatch.setattr(fred_model, "get_request", lambda url, timeout: FredBody(body))

    assert fred_model._request_series(
        "GS10", "2026-01-01", "2026-02-01", "SECRETKEY123"
    ).empty
    assert "No data is returned for the FRED series GS10" in caplog.text


def test_an_unreachable_fred_stops_after_the_first_series(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    requested = []

    def refused(url, **kwargs):  # noqa: ARG001
        requested.append(url)
        raise requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr(fred_model, "get_request", refused)

    spreads = fred_model.get_rating_option_adjusted_spread(
        "2026-01-01", "2026-02-01", "key"
    )

    assert spreads.empty
    assert len(requested) == 1
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "other 6 series are not requested" in errors[0].message


def test_a_missing_ice_bofa_series_keeps_the_others_named(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    def partial(url, **kwargs):  # noqa: ARG001
        if "BAMLC3A0C57YEY" in url:
            raise requests.exceptions.HTTPError("500 Server Error")
        return FredBody('{"observations": [{"date": "2026-01-02", "value": "5.0"}]}')

    monkeypatch.setattr(fred_model, "get_request", partial)

    effective_yield = fred_model.get_maturity_effective_yield(
        "2026-01-01", "2026-02-01", "key"
    )

    assert list(effective_yield.columns) == [
        "1-3 Years",
        "3-5 Years",
        "7-10 Years",
        "10-15 Years",
        "15+ Years",
    ]
    assert effective_yield.iloc[0, 0] == pytest.approx(0.05)
    assert caplog.text.count("BAMLC3A0C57YEY") == 1


class FredRejection:
    """A FRED answer with an error status and FRED's own message in a JSON body."""

    def __init__(self, status_code, message):
        self.status_code = status_code
        self.message = message

    def json(self):
        return {"error_code": self.status_code, "error_message": self.message}


def test_a_rejected_fred_series_does_not_stop_the_others(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    requested = []

    def first_discontinued(url, **kwargs):  # noqa: ARG001
        requested.append(url)
        if "BAMLC1A0C13YEY" in url:
            raise requests.exceptions.HTTPError(
                "400 Client Error: Bad Request for url",
                response=FredRejection(400, "Bad Request.  The series does not exist."),
            )
        return FredBody('{"observations": [{"date": "2026-01-02", "value": "5.0"}]}')

    monkeypatch.setattr(fred_model, "get_request", first_discontinued)

    effective_yield = fred_model.get_maturity_effective_yield(
        "2026-01-01", "2026-02-01", "key"
    )

    # A series FRED rejects is that series' problem: the other five are still asked for.
    assert len(requested) == 6  # noqa: PLR2004
    assert len(effective_yield.columns) == 5  # noqa: PLR2004
    assert "not requested" not in caplog.text
    assert "The series does not exist" in caplog.text
    assert "BAMLC1A0C13YEY" in caplog.text


def test_a_fred_server_error_on_the_first_series_stops_the_others(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    requested = []

    def down(url, **kwargs):  # noqa: ARG001
        requested.append(url)
        raise requests.exceptions.HTTPError(
            "503 Server Error", response=FredRejection(503, "")
        )

    monkeypatch.setattr(fred_model, "get_request", down)

    assert fred_model.get_maturity_effective_yield(
        "2026-01-01", "2026-02-01", "key"
    ).empty
    assert len(requested) == 1
    assert "other 5 series are not requested" in caplog.text


def test_an_invalid_fred_key_reports_freds_own_message(monkeypatch, caplog):
    from financetoolkit.fixedincome.sources import fred_model

    message = (
        "Bad Request.  The value for variable api_key is not registered.  Read "
        "https://fred.stlouisfed.org/docs/api/api_key.html for more information."
    )

    def rejected(url, **kwargs):  # noqa: ARG001
        raise requests.exceptions.HTTPError(
            "400 Client Error: Bad Request for url: https://api.stlouisfed.org/fred/"
            "series/observations?series_id=GS10&api_key=BADKEY123",
            response=FredRejection(400, message),
        )

    monkeypatch.setattr(fred_model, "get_request", rejected)

    assert fred_model.get_fred_data(
        ["GS10", "GS2"], "2026-01-01", "2026-02-01", "BADKEY123"
    ).empty
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    # One line, naming both series once with FRED's explanation rather than the status line.
    assert len(errors) == 1
    assert "GS10, GS2 (FRED answered HTTP 400: Bad Request.  The value" in (
        errors[0].message
    )
    assert "could not be reached" not in caplog.text
    assert "BADKEY123" not in caplog.text


def test_one_rejected_fred_series_is_reported_in_the_singular_without_a_double_period(
    monkeypatch, caplog
):
    from financetoolkit.fixedincome.sources import fred_model

    def second_rejected(url, **kwargs):  # noqa: ARG001
        if "GS2" in url:
            raise requests.exceptions.HTTPError(
                "400 Client Error: Bad Request for url",
                response=FredRejection(400, "Bad Request.  The series does not exist."),
            )
        return FredBody('{"observations": [{"date": "2026-01-02", "value": "5.0"}]}')

    monkeypatch.setattr(fred_model, "get_request", second_rejected)

    with caplog.at_level("ERROR", logger="financetoolkit"):
        data = fred_model.get_fred_data(
            ["GS10", "GS2"], "2026-01-01", "2026-02-01", "key"
        )

    assert list(data.columns) == ["GS10"]
    assert (
        "GS2 (FRED answered HTTP 400: Bad Request.  The series does not exist), so it is left out."
        in caplog.text
    )  # noqa: E501
    assert ".." not in caplog.text

    # FRED's own message on the first series, when FRED is down, ends in one full stop too.
    caplog.clear()

    def down(url, **kwargs):  # noqa: ARG001
        raise requests.exceptions.HTTPError(
            "503 Server Error", response=FredRejection(503, "Service unavailable.")
        )

    monkeypatch.setattr(fred_model, "get_request", down)

    with caplog.at_level("ERROR", logger="financetoolkit"):
        assert fred_model.get_fred_data("GS10", "2026-01-01", "2026-02-01", "key").empty

    assert "FRED answered HTTP 503: Service unavailable." in caplog.text
    assert ".." not in caplog.text


def gsw_file(curve, rows):
    """A Federal Reserve Board yield curve file with its notes above the header row and
    the given days, each a dict of column values (every other column empty)."""
    from financetoolkit.economics.sources import frb_model

    prefix, maturities = frb_model.YIELD_CURVE_MATURITIES[curve]
    columns = [
        *frb_model.SVENSSON_PARAMETERS,
        *(f"{prefix}{maturity:02d}" for maturity in maturities),
    ]
    lines = [
        '"Note: This is not an official Federal Reserve statistical release."',
        "",
        "Series,Compounding Convention,Mnemonic(s)",
        "Zero-coupon yield,Continuously Compounded,SVENYXX",
        "",
        "Date," + ",".join(columns),
    ]
    for day, values in rows.items():
        lines.append(
            day + "," + ",".join(str(values.get(column, "NA")) for column in columns)
        )

    return "\n".join(lines) + "\n"


# The nominal curve the Board fitted on 30 October 2026: its parameters (betas in percent)
# and the zero-coupon yields it publishes (percent, continuously compounded).
GSW_PARAMETERS_2026_10_30 = {
    "BETA0": 2.22044605683804e-14,
    "BETA1": 4.05359444477227,
    "BETA2": 3.9923674492181,
    "BETA3": 16.2458265006107,
    "TAU1": 2.03481610666883,
    "TAU2": 16.3773071919678,
}
GSW_YIELDS_2026_10_30 = {
    1: 4.3905,
    2: 4.5433,
    5: 4.6804,
    10: 4.9324,
    20: 5.4082,
    30: 5.393,
}


def test_the_gsw_curve_is_read_into_decimals_with_its_parameters():
    from financetoolkit.economics.sources import frb_model

    text = gsw_file(
        "nominal",
        {
            "1961-06-14": {
                "BETA0": 3.9176,
                "BETA1": -1.278,
                "BETA2": -1.9494,
                "BETA3": 0,
                "TAU1": 0.3392,
                "TAU2": -999.99,
                "SVENY01": 3.5492,
            },
            "2026-10-30": {
                **GSW_PARAMETERS_2026_10_30,
                **{
                    f"SVENY{years:02d}": value
                    for years, value in GSW_YIELDS_2026_10_30.items()
                },
            },
            # The Board lists the latest days before their fit is in, with every value empty.
            "2026-11-02": {},
        },
    )

    curve = frb_model.parse_gsw_yield_curve(text, "nominal")

    assert list(curve.columns[:2]) == ["1Y", "2Y"]
    assert list(curve.columns[-6:]) == list(frb_model.SVENSSON_PARAMETERS.values())
    assert curve.index.tolist() == [
        pd.Period("1961-06-14", "D"),
        pd.Period("2026-10-30", "D"),
    ]
    first = curve.loc[pd.Period("1961-06-14", "D")]
    assert first["1Y"] == pytest.approx(0.035492)
    assert first["Beta 0"] == pytest.approx(0.039176)
    assert first["Tau 1"] == pytest.approx(0.3392)
    # The unused second decay (a Nelson-Siegel curve) is empty, not -999.99.
    assert np.isnan(first["Tau 2"])


def test_the_gsw_parameters_give_the_published_yields():
    from financetoolkit.fixedincome.curves.curve_model import (
        nelson_siegel_svensson_yield,
    )

    # The Board's own yields are the Svensson curve of its parameters (rounded to four
    # decimals in percent), which checks the units and order of the parameters returned.
    parameters = GSW_PARAMETERS_2026_10_30
    yields = nelson_siegel_svensson_yield(
        np.array(list(GSW_YIELDS_2026_10_30)),
        parameters["BETA0"] / 100,
        parameters["BETA1"] / 100,
        parameters["BETA2"] / 100,
        parameters["BETA3"] / 100,
        parameters["TAU1"],
        parameters["TAU2"],
    )

    assert yields == pytest.approx(
        np.array(list(GSW_YIELDS_2026_10_30.values())) / 100, abs=1e-6
    )


def test_the_federal_reserve_yield_curve_is_annually_compounded(monkeypatch):
    from financetoolkit import FixedIncome
    from financetoolkit.economics.sources import frb_model

    text = gsw_file(
        "nominal",
        {
            "2026-10-29": {"SVENY01": 4.4, "SVENY10": 4.9, "BETA1": 4.0},
            "2026-10-30": {
                **GSW_PARAMETERS_2026_10_30,
                **{
                    f"SVENY{years:02d}": value
                    for years, value in GSW_YIELDS_2026_10_30.items()
                },
            },
        },
    )
    monkeypatch.setattr(
        frb_model,
        "get_gsw_yield_curve",
        lambda curve: frb_model.parse_gsw_yield_curve(text, curve),
    )

    fixedincome = FixedIncome(start_date="2026-10-01", end_date="2026-10-31")
    curve = fixedincome.get_federal_reserve_yield_curve(
        period="monthly", maturity_years="1,10", rounding=8
    )
    parameters = fixedincome.get_federal_reserve_svensson_parameters(rounding=8)

    assert list(curve.columns) == ["1Y", "10Y"]
    # The month takes its last day, converted from continuous to annual compounding.
    assert curve.loc[pd.Period("2026-10", "M"), "10Y"] == pytest.approx(
        np.expm1(0.049324), abs=1e-8
    )
    assert parameters.loc[pd.Period("2026-10-30", "D"), "Tau 2"] == pytest.approx(
        16.37730719, abs=1e-8
    )

    with pytest.raises(InvalidArgumentError, match="nominal"):
        fixedincome.get_federal_reserve_yield_curve(curve="breakeven")


def test_the_kim_wright_term_premium_splits_the_fitted_yield(monkeypatch):
    from financetoolkit import FixedIncome
    from financetoolkit.economics.sources import frb_model

    columns = [
        *(f"THREEFY{years:02d}00.B" for years in frb_model.KIM_WRIGHT_MATURITIES),
        *(f"THREEFYTP{years:02d}00.B" for years in frb_model.KIM_WRIGHT_MATURITIES),
    ]
    published = {
        "THREEFY1000.B": 4.93039989471436,
        "THREEFYTP1000.B": 0.908900022506714,
    }
    text = "\n".join(
        [
            '"Data on the nominal term structure model from Kim and Wright 2005-33 FEDS paper."',
            '"All rates are in percentage points."',
            "Date," + ",".join(columns),
            "2026-10-30,"
            + ",".join(str(published.get(column, 1.0)) for column in columns),
            "2026-11-02," + ",".join("NA" for _ in columns),
        ]
    )

    term_premium = frb_model.parse_kim_wright_term_premium(text)

    assert term_premium.index.tolist() == [pd.Period("2026-10-30", "D")]
    october = term_premium.loc[pd.Period("2026-10-30", "D")]
    assert october[("Term Premium", "10Y")] == pytest.approx(0.009089)
    assert october[("Fitted Yield", "10Y")] == pytest.approx(0.0493040)
    assert october[("Expected Short Rate", "10Y")] == pytest.approx(
        0.0493040 - 0.009089
    )

    monkeypatch.setattr(frb_model, "get_kim_wright_term_premium", lambda: term_premium)
    monkeypatch.setattr(
        nyfed_model, "get_term_premium", lambda: pytest.fail("ACM asked for")
    )

    fixedincome = FixedIncome(start_date="2026-10-01", end_date="2026-10-31")
    monthly = fixedincome.get_term_premium(
        method="kim_wright", period="monthly", maturity_years=[10], rounding=6
    )

    assert monthly.loc[
        pd.Period("2026-10", "M"), ("Term Premium", "10Y")
    ] == pytest.approx(0.009089)
    with pytest.raises(InvalidArgumentError, match="kim_wright"):
        fixedincome.get_term_premium(method="kw")
