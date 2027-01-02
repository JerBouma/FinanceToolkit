"""Mortgage Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.fixedincome.bonds import bond_model
from financetoolkit.fixedincome.loans import loan_model, mortgage_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# The worked example of SIFMA's Standard Formulas (page SF-50): a new Ginnie Mae I 9% pass-through
# on 9.5% mortgages, 150 PSA, with a delay of 14 days.
SIFMA_EXAMPLE = {"mortgage_rate": 0.095, "pass_through_rate": 0.09, "psa_speed": 150}


def test_psa_prepayment_rate_rises_until_month_30():
    assert mortgage_model.get_psa_prepayment_rate(1) == pytest.approx(0.002)
    assert mortgage_model.get_psa_prepayment_rate(30) == pytest.approx(0.06)
    assert mortgage_model.get_psa_prepayment_rate(200, 150) == pytest.approx(0.09)
    # No more than the whole pool can be repaid, however high the speed.
    assert mortgage_model.get_psa_prepayment_rate(30, 2_000) == 1

    months = pd.Series([1, 17, 31], index=["a", "b", "c"])
    rates = mortgage_model.get_psa_prepayment_rate(months, 150)
    assert list(rates.index) == ["a", "b", "c"]
    assert list(rates) == pytest.approx([0.003, 0.051, 0.09])


def test_single_monthly_mortality_compounds_to_the_annual_rate():
    # SIFMA's Standard Formulas, section B: a CPR of 5.1% is an SMM of 0.435270%.
    assert mortgage_model.get_single_monthly_mortality(0.051) == pytest.approx(
        0.00435270, abs=1e-8
    )
    assert mortgage_model.get_single_monthly_mortality(1.0) == 1

    rates = pd.Series([0.0, 0.06, 0.5])
    monthly = mortgage_model.get_single_monthly_mortality(rates)
    assert list(1 - (1 - monthly) ** 12) == pytest.approx(list(rates))


def test_pass_through_cash_flows_match_the_standard_formulas():
    cash_flows = mortgage_model.get_pass_through_cash_flows(1, **SIFMA_EXAMPLE)

    # The first month, in parts of the principal.
    first = cash_flows.iloc[0]
    assert first["Scheduled Principal"] == pytest.approx(0.00049188, abs=1e-8)
    assert first["Prepayment"] == pytest.approx(0.00025022, abs=1e-8)
    assert first["Interest"] == pytest.approx(0.0075)
    assert first["Cash Flow"] == pytest.approx(0.00824210, abs=1e-8)

    # The cash flows of months 1, 2, 3 and 360 per 100 of principal.
    assert list(100 * cash_flows["Cash Flow"].iloc[[0, 1, 2, -1]]) == pytest.approx(
        [0.8242, 0.8491, 0.8738, 0.0562], abs=5e-5
    )


def test_pass_through_cash_flows_follow_from_month_to_month():
    # A pool of 27 months old: the PSA model reaches its highest rate in the third month.
    cash_flows = mortgage_model.get_pass_through_cash_flows(
        250_000, 0.07, 0.0625, remaining_months=300, loan_age=27, psa_speed=200
    )
    assert list(cash_flows["Prepayment Rate"].iloc[:4]) == pytest.approx(
        [0.112, 0.116, 0.12, 0.12]
    )

    balance = 250_000.0
    for month, row in cash_flows.iterrows():
        payment = loan_model.get_loan_payment(balance, 0.07, (301 - month) / 12)
        scheduled = payment - balance * 0.07 / 12
        mortality = mortgage_model.get_single_monthly_mortality(row["Prepayment Rate"])
        assert row["Outstanding"] == pytest.approx(balance)
        assert row["Interest"] == pytest.approx(balance * 0.0625 / 12)
        assert row["Scheduled Principal"] == pytest.approx(scheduled)
        assert row["Prepayment"] == pytest.approx(mortality * (balance - scheduled))
        balance -= row["Principal"]

    assert balance == pytest.approx(0, abs=1e-6)
    assert cash_flows["Principal"].sum() == pytest.approx(250_000)


def test_pass_through_without_prepayments_is_the_amortization_schedule():
    schedule = loan_model.get_amortization_schedule(400_000, 0.0718, 30)
    cash_flows = mortgage_model.get_pass_through_cash_flows(
        400_000, 0.0718, 0.0718, psa_speed=0
    )
    assert np.allclose(cash_flows["Cash Flow"], schedule["Payment"])
    assert np.allclose(cash_flows["Interest"], schedule["Interest"])
    assert np.allclose(
        cash_flows["Outstanding"].iloc[1:], schedule["Balance"].iloc[:-1]
    )

    # Loans without interest are repaid in equal parts.
    flat = mortgage_model.get_pass_through_cash_flows(1_200, 0.0, 0.0, 12, psa_speed=0)
    assert np.allclose(flat["Cash Flow"], 100)


def test_pass_through_with_prepayment_rates_of_its_own():
    one_rate = mortgage_model.get_pass_through_cash_flows(
        100, 0.06, 0.055, 120, conditional_prepayment_rate=0.08
    )
    assert (one_rate["Prepayment Rate"] == 0.08).all()

    # After a month in which every loan is repaid nothing is left.
    rates = np.zeros(120)
    rates[11] = 1
    called = mortgage_model.get_pass_through_cash_flows(
        100, 0.06, 0.055, 120, conditional_prepayment_rate=rates
    )
    assert called["Principal"].iloc[:12].sum() == pytest.approx(100)
    assert (called["Cash Flow"].iloc[12:] == 0).all()


def test_pass_through_measures_match_the_standard_formulas():
    cash_flows = mortgage_model.get_pass_through_cash_flows(1, **SIFMA_EXAMPLE)
    measures = mortgage_model.get_pass_through_measures(
        cash_flows, price=100, payment_delay=14
    )

    assert measures["Yield to Maturity"] == pytest.approx(0.0910675, abs=5e-8)
    assert measures["Mortgage Yield"] == pytest.approx(0.0893863, abs=5e-8)
    assert measures["Weighted Average Life"] == pytest.approx(9.77844, abs=5e-6)
    assert measures["Macaulay's Duration"] == pytest.approx(5.73147, abs=5e-6)
    assert measures["Modified Duration"] == pytest.approx(5.48186, abs=5e-6)
    assert measures["Convexity"] == pytest.approx(54.4326, abs=5e-5)

    # Seven days later the buyer pays the seller 0.175 of interest on top of the price.
    settled = mortgage_model.get_pass_through_measures(
        cash_flows, price=100, payment_delay=14, accrued_days=7
    )
    assert settled["Dirty Price"] == pytest.approx(100.1750)
    assert settled["Yield to Maturity"] == pytest.approx(0.0910644, abs=5e-8)

    # The yield gives the price back.
    priced = mortgage_model.get_pass_through_measures(
        cash_flows,
        yield_to_maturity=settled["Yield to Maturity"],
        payment_delay=14,
        accrued_days=7,
    )
    assert list(priced) == pytest.approx(list(settled))


def test_pass_through_measures_match_an_amortizing_bond():
    # Without prepayments, fees and a delay a pool is a bond that repays like a mortgage.
    cash_flows = mortgage_model.get_pass_through_cash_flows(
        100, 0.06, 0.06, 180, psa_speed=0
    )
    measures = mortgage_model.get_pass_through_measures(
        cash_flows, price=97, payment_delay=0
    )
    bond = bond_model.get_amortizing_bond_measures(100, 0.06, 15, 12, bond_price=97)

    assert measures["Mortgage Yield"] == pytest.approx(bond["Yield to Maturity"])
    assert measures["Macaulay's Duration"] == pytest.approx(bond["Macaulay's Duration"])
    assert measures["Weighted Average Life"] == pytest.approx(
        bond["Weighted Average Life"]
    )


@pytest.mark.parametrize("price", [60, 85, 100, 115, 140])
@pytest.mark.parametrize("psa_speed", [0, 165, 900])
def test_pass_through_yield_is_solved_at_every_price(price, psa_speed):
    cash_flows = mortgage_model.get_pass_through_cash_flows(
        100, 0.065, 0.06, psa_speed=psa_speed
    )
    solved = mortgage_model.get_pass_through_measures(cash_flows, price=price)

    assert solved["Price"] == pytest.approx(price)


def test_pass_through_refuses_impossible_inputs():
    cash_flows = mortgage_model.get_pass_through_cash_flows(100, 0.06, 0.055)

    for arguments in (
        {"principal": 0},
        {"pass_through_rate": 0.07},
        {"remaining_months": 0},
        {"remaining_months": 10.5},
        {"loan_age": -1},
        {"psa_speed": -50},
        {"conditional_prepayment_rate": 6},
        {"conditional_prepayment_rate": [0.06, 0.06]},
    ):
        with pytest.raises(InvalidArgumentError):
            mortgage_model.get_pass_through_cash_flows(
                **{
                    "principal": 100,
                    "mortgage_rate": 0.06,
                    "pass_through_rate": 0.055,
                    **arguments,
                }
            )
    for arguments in (
        {},
        {"price": 100, "yield_to_maturity": 0.05},
        {"price": 100, "payment_delay": -1},
        {"price": 100, "accrued_days": 30},
    ):
        with pytest.raises(InvalidArgumentError):
            mortgage_model.get_pass_through_measures(cash_flows, **arguments)
    with pytest.raises(InvalidArgumentError, match="at least 1"):
        mortgage_model.get_psa_prepayment_rate(0)


@pytest.mark.parametrize("rate", [1e-14, 1e-10, 1e-6])
def test_payments_at_a_rate_close_to_zero_are_those_of_a_rate_of_zero(rate):
    # At so small a rate the interest is about rate * balance, so everything lies within a few
    # thousand times the rate of the values without interest; rounding noise is far larger.
    annuity = bond_model.get_amortizing_cash_flows(100, rate, 30, 12, "annuity")
    without = bond_model.get_amortizing_cash_flows(100, 0.0, 30, 12, "annuity")
    np.testing.assert_allclose(annuity, without, atol=1e4 * rate + 1e-10)

    pool = mortgage_model.get_pass_through_cash_flows(100, rate, 0.0)
    without = mortgage_model.get_pass_through_cash_flows(100, 0.0, 0.0)
    np.testing.assert_allclose(pool, without, atol=1e4 * rate + 1e-10)
