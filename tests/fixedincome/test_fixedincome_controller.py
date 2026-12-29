# ruff: noqa

"""Fixed Income Controller Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.utilities.error_model import InvalidArgumentError

from financetoolkit.fixedincome import fixedincome_controller
from financetoolkit.fixedincome.sources import fred_model as fixedincome_fred_model
from financetoolkit.fixedincome.sources import ecb_model as fixedincome_ecb_model
from financetoolkit.fixedincome.helpers import maturity_in_years
from financetoolkit.utilities.error_model import InvalidArgumentError


def test_fixedincome_controller_initialization(recorder):
    fixedincome = fixedincome_controller.FixedIncome(
        start_date="2020-01-01", end_date="2023-12-31", quarterly=True, rounding=4
    )

    recorder.capture(fixedincome._start_date == "2020-01-01")
    recorder.capture(fixedincome._end_date == "2023-12-31")
    recorder.capture(fixedincome._quarterly == True)
    recorder.capture(fixedincome._rounding == 4)


def test_get_government_bond_yield(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live OECD data")
    recorder.capture(fixedincome_module.get_government_bond_yield())
    recorder.capture(fixedincome_module.get_government_bond_yield(short_term=True))
    recorder.capture(fixedincome_module.get_government_bond_yield(growth=True))


def test_get_ice_bofa_option_adjusted_spread(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live FRED data")
    recorder.capture(fixedincome_module.get_ice_bofa_option_adjusted_spread())
    recorder.capture(
        fixedincome_module.get_ice_bofa_option_adjusted_spread(maturity=False)
    )


def test_get_ice_bofa_effective_yield(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live FRED data")
    recorder.capture(fixedincome_module.get_ice_bofa_effective_yield())
    recorder.capture(fixedincome_module.get_ice_bofa_effective_yield(maturity=False))


def test_get_ice_bofa_total_return(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live FRED data")
    recorder.capture(fixedincome_module.get_ice_bofa_total_return())
    recorder.capture(fixedincome_module.get_ice_bofa_total_return(maturity=False))


def test_get_ice_bofa_yield_to_worst(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live FRED data")
    recorder.capture(fixedincome_module.get_ice_bofa_yield_to_worst())
    recorder.capture(fixedincome_module.get_ice_bofa_yield_to_worst(maturity=False))


def test_get_euribor_rates(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live ECB data")
    recorder.capture(fixedincome_module.get_euribor_rates())
    recorder.capture(fixedincome_module.get_euribor_rates(maturities=["1M", "3M"]))


def test_get_european_central_bank_rates(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live ECB data")
    recorder.capture(fixedincome_module.get_european_central_bank_rates())


def test_get_federal_reserve_rates(recorder, fixedincome_module, live_mode):
    if not live_mode:
        pytest.skip("Requires --live flag for live Federal Reserve data")
    recorder.capture(fixedincome_module.get_federal_reserve_rates())
    recorder.capture(fixedincome_module.get_federal_reserve_rates(rate="SOFR"))


def test_ice_bofa_option_adjusted_spread_is_decimal(monkeypatch):
    """FRED quotes the OAS in percent (0.77); it is returned as a decimal (0.0077)."""
    from financetoolkit.fixedincome.sources import fred_model

    def fake_fred_data(series, start_date, end_date, api_key):
        return pd.DataFrame(
            [[0.77] * len(series)], index=pd.to_datetime(["2024-01-02"]), columns=series
        )

    monkeypatch.setattr(fred_model, "get_fred_data", fake_fred_data)

    for oas in (
        fred_model.get_maturity_option_adjusted_spread(
            "2024-01-01", "2024-01-15", "key"
        ),
        fred_model.get_rating_option_adjusted_spread("2024-01-01", "2024-01-15", "key"),
    ):
        assert oas.to_numpy() == pytest.approx(0.0077)


def test_maturity_in_years_reads_days_and_weeks():
    """Day and week labels, which the MCP server accepts, count calendar days of a 365-day year."""
    assert maturity_in_years("1D") == 1 / 365
    assert maturity_in_years("1W") == 7 / 365
    assert maturity_in_years("2w") == 14 / 365
    assert maturity_in_years("36M") == 3.0
    assert maturity_in_years("10Y") == 10.0
    assert maturity_in_years("6M") == 0.5
    with pytest.raises(ValueError):
        maturity_in_years("ten years")


@pytest.fixture
def weekly_mortgage_rates(monkeypatch):
    """The 30-year mortgage rate of three survey dates, read without a FRED API key."""
    from financetoolkit.economics.sources import freddie_mac_model

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    dates = pd.PeriodIndex(["2021-01-07", "2023-10-26", "2026-11-05"], freq="D")
    monkeypatch.setattr(
        freddie_mac_model,
        "get_mortgage_rate_30_year",
        lambda: pd.DataFrame({"United States": [0.0265, 0.0779, 0.0718]}, index=dates),
    )
    return fixedincome_controller.FixedIncome(
        start_date="2021-01-01",
        end_date="2026-11-06",
        rounding=None,
        use_cached_data=False,
    )


def test_get_loan_payment_follows_the_mortgage_rate(weekly_mortgage_rates):
    payments = weekly_mortgage_rates.get_loan_payment()

    assert list(payments.columns) == [
        "Rate",
        "Payment",
        "Total Interest",
        "First Payment Interest",
        "Change",
    ]
    assert payments["Payment"].iloc[0] == pytest.approx(1611.8552, abs=1e-4)
    assert payments["Payment"].iloc[-1] == pytest.approx(2709.7393, abs=1e-4)
    assert payments["Total Interest"].iloc[-1] == pytest.approx(575_506.16, abs=0.01)
    assert payments["First Payment Interest"].iloc[0] == pytest.approx(
        883.3333, abs=1e-4
    )
    # The Change is relative to the payment at the first date, as in get_affordable_loan.
    assert payments["Change"].iloc[0] == 0
    assert payments["Change"].iloc[-1] == pytest.approx(2709.7393 / 1611.8552 - 1)


def test_get_affordable_loan_keeps_the_first_payment(weekly_mortgage_rates):
    affordable = weekly_mortgage_rates.get_affordable_loan()

    assert affordable["Affordable Loan"].iloc[0] == pytest.approx(400_000)
    assert affordable["Affordable Loan"].iloc[-1] == pytest.approx(237_935.09, abs=0.01)
    assert affordable["Change"].iloc[-1] == pytest.approx(237_935.09 / 400_000 - 1)

    # A payment of its own is carried at every rate.
    own = weekly_mortgage_rates.get_affordable_loan(payment=2000)
    assert (own["Payment"] == 2000).all()  # noqa: PLR2004


def test_get_amortization_schedule_reads_the_rate_of_a_date(weekly_mortgage_rates):
    latest = weekly_mortgage_rates.get_amortization_schedule()
    assert latest["Rate"].iloc[0] == 0.0718  # noqa: PLR2004
    assert latest["Interest"].iloc[0] == pytest.approx(2393.3333, abs=1e-4)

    # A date between two surveys reads the last survey before it.
    earlier = weekly_mortgage_rates.get_amortization_schedule(date="2023-11-01")
    assert earlier["Rate"].iloc[0] == 0.0779  # noqa: PLR2004

    # Before the first survey there is no rate, which comes back empty.
    assert weekly_mortgage_rates.get_amortization_schedule(date="2020-12-31").empty


def test_get_pass_through_cash_flows_of_new_mortgages(weekly_mortgage_rates):
    cash_flows = weekly_mortgage_rates.get_pass_through_cash_flows(psa_speed=150)

    assert len(cash_flows) == 360
    assert cash_flows["Mortgage Rate"].iloc[0] == 0.0718
    assert cash_flows["Pass-Through Rate"].iloc[0] == pytest.approx(0.0643)
    assert cash_flows["Interest"].iloc[0] == pytest.approx(1_000_000 * 0.0643 / 12)
    assert cash_flows["Prepayment Rate"].iloc[29] == pytest.approx(0.09)
    assert cash_flows["Principal"].sum() == pytest.approx(1_000_000)

    # Another date, term and prepayment rate.
    own = weekly_mortgage_rates.get_pass_through_cash_flows(
        principal=500, years=15, conditional_prepayment_rate=0.1, date="2023-11-01"
    )
    assert len(own) == 180
    assert own["Mortgage Rate"].iloc[0] == 0.0779
    assert (own["Prepayment Rate"] == 0.1).all()


def test_get_pass_through_measures_by_prepayment_speed(weekly_mortgage_rates):
    at_par = weekly_mortgage_rates.get_pass_through_measures()

    assert list(at_par.index) == [0, 50, 100, 150, 200, 300, 400]
    assert np.allclose(at_par["Price"], 100)
    # Homeowners who repay sooner shorten the investment.
    assert at_par["Weighted Average Life"].is_monotonic_decreasing
    assert at_par["Modified Duration"].is_monotonic_decreasing

    # At a yield below the pass-through rate prepayments take a part of the premium away, and
    # above it a part of the discount.
    premium = weekly_mortgage_rates.get_pass_through_measures(yield_to_maturity=0.055)
    discount = weekly_mortgage_rates.get_pass_through_measures(yield_to_maturity=0.075)
    assert premium["Price"].is_monotonic_decreasing
    assert discount["Price"].is_monotonic_increasing
    assert premium.loc[100, "Price"] == pytest.approx(107.3266, abs=1e-4)

    # The price gives the yield back, for one speed as well.
    single = weekly_mortgage_rates.get_pass_through_measures(
        psa_speeds=100, price=premium.loc[100, "Price"]
    )
    assert single["Yield to Maturity"].tolist() == pytest.approx([0.055])


@pytest.mark.parametrize(
    ("method", "arguments", "message"),
    [
        ("get_pass_through_cash_flows", {"principal": 0}, "must be above 0"),
        ("get_pass_through_cash_flows", {"fees": 0.08}, "fees must be between"),
        ("get_pass_through_cash_flows", {"years": 0.55}, "whole number of months"),
        ("get_pass_through_cash_flows", {"psa_speed": -1}, "at least 0"),
        ("get_pass_through_measures", {"price": 0}, "must be above 0"),
        (
            "get_pass_through_measures",
            {"price": 99, "yield_to_maturity": 0.06},
            "not both",
        ),
    ],
)
def test_pass_through_refuses_impossible_terms(
    weekly_mortgage_rates, method, arguments, message
):
    with pytest.raises(InvalidArgumentError, match=message):
        getattr(weekly_mortgage_rates, method)(**arguments)


def test_european_central_bank_rates_take_the_rate_at_the_end_of_each_period(
    monkeypatch,
):
    from financetoolkit.fixedincome import fixedincome_controller

    days = pd.period_range("2026-08-01", "2026-10-31", freq="D")
    deposit = pd.Series(0.025, index=days)
    deposit[deposit.index >= pd.Period("2026-09-17", "D")] = 0.0225
    monkeypatch.setattr(fixedincome_ecb_model, "get_deposit_facility", lambda: deposit)

    fixedincome = fixedincome_controller.FixedIncome(
        start_date="2026-08-01", end_date="2026-10-31"
    )
    monthly = fixedincome.get_european_central_bank_rates(
        rate="deposit", period="monthly"
    )

    assert list(monthly["Deposit"]) == pytest.approx([0.025, 0.0225, 0.0225])
    assert (
        len(
            fixedincome.get_european_central_bank_rates(
                rate="deposit", period="quarterly"
            )
        )
        == 2
    )

    with pytest.raises(InvalidArgumentError, match="period must be one of"):
        fixedincome.get_european_central_bank_rates(rate="deposit", period="hourly")


def test_moodys_yields_average_the_months_of_complete_years(monkeypatch):
    months = pd.period_range("2024-01", "2025-06", freq="M")
    monkeypatch.setattr(
        fixedincome_fred_model,
        "get_moodys_corporate_bond_yields",
        lambda frequency, start, end, key: pd.DataFrame(
            {"Aaa": [0.05] * 12 + [0.06] * 6, "Baa": [0.06] * 18}, index=months
        ),
    )

    fixedincome = fixedincome_controller.FixedIncome(
        start_date="2024-01-01", end_date="2025-06-30", fred_api_key="key"
    )
    yearly = fixedincome.get_moodys_corporate_bond_yields(period="yearly")

    assert yearly.loc[pd.Period("2024", "Y"), "Aaa"] == pytest.approx(0.05)
    # 2025 is not complete yet.
    assert yearly.loc[pd.Period("2025", "Y")].isna().all()


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("get_loan_payment", {"principal": 0}),
        ("get_loan_payment", {"years": -5}),
        ("get_affordable_loan", {"payment": 0}),
        ("get_affordable_loan", {"payments_per_year": 0}),
        ("get_amortization_schedule", {"years": 0}),
    ],
)
def test_loan_terms_must_be_above_zero(weekly_mortgage_rates, method, arguments):
    with pytest.raises(InvalidArgumentError, match="must be above 0"):
        getattr(weekly_mortgage_rates, method)(**arguments)


def test_unreachable_central_banks_are_reported(monkeypatch, caplog):
    import requests

    from financetoolkit.fixedincome import helpers as fixedincome_helpers
    from financetoolkit.fixedincome.sources import fed_model

    def unreachable(url, **kwargs):  # noqa: ARG001
        raise requests.exceptions.ConnectionError("Failed to resolve the host")

    monkeypatch.setattr(fixedincome_helpers, "get_request", unreachable)
    monkeypatch.setattr(fed_model, "get_request", unreachable)
    fixedincome = fixedincome_controller.FixedIncome(
        start_date="2024-01-01", end_date="2024-12-31", use_cached_data=False
    )

    with caplog.at_level("ERROR"):
        assert fixedincome.get_european_central_bank_rates().empty
        assert fixedincome.get_euribor_rates().empty
        assert fixedincome.get_federal_reserve_rates().empty
    assert "Could not reach the European Central Bank" in caplog.text
    assert "Could not reach the Federal Reserve Bank of New York" in caplog.text


@pytest.mark.parametrize(
    "method",
    [
        "get_loan_payment",
        "get_affordable_loan",
        "get_amortization_schedule",
        "get_pass_through_cash_flows",
        "get_pass_through_measures",
    ],
)
def test_an_unreachable_mortgage_rate_source_is_not_reported_twice(
    monkeypatch, caplog, method
):
    from financetoolkit.economics.sources import freddie_mac_model

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    # The source logs that it could not be reached and answers with no data.
    monkeypatch.setattr(
        freddie_mac_model, "get_mortgage_rate_30_year", lambda: pd.DataFrame()
    )
    fixedincome = fixedincome_controller.FixedIncome(
        start_date="2021-01-01", end_date="2026-11-06", use_cached_data=False
    )

    assert getattr(fixedincome, method)().empty
    assert "is missing" not in caplog.text
    assert "could not be calculated" not in caplog.text
