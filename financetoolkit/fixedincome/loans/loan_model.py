"""Loan Model Module"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.helpers import get_annuity_factor
from financetoolkit.utilities.error_model import InvalidArgumentError


def _check_loan_terms(
    amount_name: str,
    amount: float,
    rate: float | pd.Series,
    years: float,
    payments_per_year: int,
) -> None:
    """Refuse terms that have no annuity, as the loans controller does: an amount, a term or a
    number of payments of zero or below, or a rate of -100% a period or below, at which a
    balance cannot grow back. Without this a term of zero gives a payment of -inf and a
    negative term a negative payment. A missing value stays missing."""
    for name, value in (
        (amount_name, amount),
        ("years", years),
        ("payments_per_year", payments_per_year),
    ):
        if np.any(np.asarray(value) <= 0):
            raise InvalidArgumentError(
                f"{name} must be above 0, not {value!r}. Please pass a positive {name}."
            )
    if np.any(np.asarray(rate, dtype=float) <= -payments_per_year):
        raise InvalidArgumentError(
            f"rate must be above {-payments_per_year} (above -100% a payment), not {rate!r}."
        )


def get_loan_payment(
    principal: float,
    rate: float | pd.Series,
    years: float,
    payments_per_year: int = 12,
) -> float | pd.Series:
    """
    Calculates the fixed payment that repays a loan in equal instalments (an annuity, the
    payment of a fixed-rate mortgage).

    The formula is as follows:

    - Payment = L * r / (1 - (1 + r)^(-n)) if r != 0
    - Payment = L / n if r = 0

    Where L is the principal, r = annual rate / payments per year the rate per payment and
    n = years * payments per year the number of payments. The annual rate is a nominal rate
    compounded at the payment frequency, the way US mortgages are quoted (a 7.18% rate is
    0.5983% a month).

    Args:
        principal (float): The amount borrowed.
        rate (float | pd.Series): The nominal annual rate as a decimal (0.0718 for 7.18%), or a
            series of rates, which gives the payment a new loan would have at each of them.
        years (float): The term of the loan in years.
        payments_per_year (int, optional): The number of payments per year. Defaults to 12.

    Returns:
        float | pd.Series: The payment per period, a series when rate is one.
    """
    _check_loan_terms("principal", principal, rate, years, payments_per_year)
    periodic_rate = np.asarray(rate, dtype=float) / payments_per_year
    number_of_payments = years * payments_per_year

    payment = principal / get_annuity_factor(periodic_rate, number_of_payments)

    if isinstance(rate, pd.Series):
        return pd.Series(payment, index=rate.index, name=rate.name)

    return float(payment)


def get_affordable_loan(
    payment: float,
    rate: float | pd.Series,
    years: float,
    payments_per_year: int = 12,
) -> float | pd.Series:
    """
    Calculates the loan a fixed payment carries: the principal that the payment repays in
    equal instalments, the inverse of `get_loan_payment`.

    The formula is as follows:

    - Loan = P * (1 - (1 + r)^(-n)) / r if r != 0
    - Loan = P * n if r = 0

    Where P is the payment, r = annual rate / payments per year the rate per payment and
    n = years * payments per year the number of payments, with the annual rate a nominal rate
    compounded at the payment frequency.

    Args:
        payment (float): The payment per period.
        rate (float | pd.Series): The nominal annual rate as a decimal, or a series of rates,
            which gives the loan the payment carries at each of them.
        years (float): The term of the loan in years.
        payments_per_year (int, optional): The number of payments per year. Defaults to 12.

    Returns:
        float | pd.Series: The principal, a series when rate is one.
    """
    _check_loan_terms("payment", payment, rate, years, payments_per_year)
    periodic_rate = np.asarray(rate, dtype=float) / payments_per_year
    number_of_payments = years * payments_per_year

    loan = payment * get_annuity_factor(periodic_rate, number_of_payments)

    if isinstance(rate, pd.Series):
        return pd.Series(loan, index=rate.index, name=rate.name)

    return float(loan)


def get_amortization_schedule(
    principal: float,
    rate: float,
    years: float,
    payments_per_year: int = 12,
) -> pd.DataFrame:
    """
    Calculates the amortization schedule of a fixed-rate loan repaid in equal payments: per
    payment the part that is interest, the part that repays principal and the balance left.

    The formula is as follows:

    - Interest(k) = Balance(k - 1) * r
    - Principal(k) = Payment - Interest(k)
    - Balance(k) = Balance(k - 1) - Principal(k)

    Where L is the principal, the balance before the first payment, r = annual rate / payments
    per year and Payment the annuity payment of `get_loan_payment`. The balance after the last payment is zero.

    Args:
        principal (float): The amount borrowed.
        rate (float): The nominal annual rate as a decimal (0.0718 for 7.18%).
        years (float): The term of the loan in years.
        payments_per_year (int, optional): The number of payments per year. Defaults to 12.

    Returns:
        pd.DataFrame: Per payment (1 to n) the Payment, Interest, Principal and Balance.

    Raises:
        ValueError: If the term is not a whole number of payments, as the schedule has a
            row per payment.
    """
    _check_loan_terms("principal", principal, rate, years, payments_per_year)
    number_of_payments = int(round(years * payments_per_year))
    if not np.isclose(years * payments_per_year, number_of_payments):
        raise InvalidArgumentError(
            f"The term of {years} years is {years * payments_per_year:g} payments at "
            f"{payments_per_year} payments a year; an amortization schedule needs a whole "
            "number of payments."
        )
    periodic_rate = rate / payments_per_year
    payment = get_loan_payment(principal, rate, years, payments_per_year)

    # Discount the remaining payments instead of subtracting two growing amounts.
    periods = np.arange(number_of_payments + 1)
    balance = payment * get_annuity_factor(periodic_rate, number_of_payments - periods)
    balance[0] = principal

    interest = balance[:-1] * periodic_rate

    return pd.DataFrame(
        {
            "Payment": payment,
            "Interest": interest,
            "Principal": payment - interest,
            "Balance": balance[1:],
        },
        index=pd.Index(periods[1:], name="Payment Number"),
    )
