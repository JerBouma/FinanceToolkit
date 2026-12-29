"""Mortgage Model Module"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.fixedincome.bonds.bond_model import (
    RESIDUAL_PRICE_TOLERANCE,
    solve_with_secant_method,
)
from financetoolkit.utilities.error_model import InvalidArgumentError

MONTHS_PER_YEAR = 12

# The standard prepayment model of the Bond Market Association: at 100 PSA the prepayment rate
# rises by 0.2% a year every month until month 30 and stays at 6% from then on.
PSA_MONTHLY_STEP = 0.002
PSA_RAMP_MONTHS = 30


def get_psa_prepayment_rate(
    month: float | np.ndarray | pd.Series, psa_speed: float = 100
) -> float | np.ndarray | pd.Series:
    """
    Calculate the conditional prepayment rate (CPR) of a mortgage in a month of its life
    under the standard prepayment model of the Bond Market Association, the PSA model: the
    share of the loans, at an annual rate, that is repaid before it is due.

    New mortgages are rarely repaid early, as the borrowers just moved or refinanced. At a
    speed of 100 the rate therefore starts at 0.2% a year in the first month, rises by 0.2%
    every month and stays at 6% from month 30. Other speeds are a multiple of it: 200 PSA is
    twice the rate of 100 PSA in every month.

    The formula is as follows:

    - CPR = min(Speed / 100 * 0.002 * min(Month, 30), 1)

    Where Month is the month of the life of the loan, 1 for the month after its origination.

    Referenced against:
    - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, section B:
      https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

    Args:
        month (float | np.ndarray | pd.Series): The month of the life of the loan, at least 1.
        psa_speed (float, optional): The speed in percent of the model, at least 0. Defaults
            to 100.

    Returns:
        float | np.ndarray | pd.Series: The conditional prepayment rate as a decimal, a series
        or array when month is one.

    Raises:
        InvalidArgumentError: If the month is below 1 or the speed below 0.
    """
    if not np.all(np.asarray(month, dtype=float) >= 1):
        raise InvalidArgumentError(
            f"month must be at least 1, the month after the origination, not {month!r}."
        )
    if not psa_speed >= 0:
        raise InvalidArgumentError(
            f"psa_speed must be at least 0, not {psa_speed!r}. It is a percentage of the "
            "PSA model: 100 for the model itself, 150 for one and a half times its rates."
        )

    rate = np.minimum(
        psa_speed / 100 * PSA_MONTHLY_STEP * np.minimum(month, PSA_RAMP_MONTHS), 1.0
    )

    return rate if isinstance(rate, pd.Series | np.ndarray) else float(rate)


def get_single_monthly_mortality(
    conditional_prepayment_rate: float | np.ndarray | pd.Series,
) -> float | np.ndarray | pd.Series:
    """
    Calculate the single monthly mortality (SMM) of a conditional prepayment rate (CPR): the
    share of a mortgage pool that is repaid early in one month when that annual share is
    repaid early in a year.

    The formula is as follows:

    - SMM = 1 - (1 - CPR)^(1 / 12)

    A 6% CPR is a 0.5143% SMM. That is above 6% / 12, as every month the prepayments are a
    share of a smaller balance.

    Referenced against:
    - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, section B:
      https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

    Args:
        conditional_prepayment_rate (float | np.ndarray | pd.Series): The annual prepayment
            rate as a decimal, from 0 to 1.

    Returns:
        float | np.ndarray | pd.Series: The monthly prepayment rate as a decimal, a series or
        array when the annual rate is one.

    Raises:
        InvalidArgumentError: If a rate is not between 0 and 1.
    """
    rates = np.asarray(conditional_prepayment_rate, dtype=float)
    if not np.all((rates >= 0) & (rates <= 1)):
        raise InvalidArgumentError(
            "conditional_prepayment_rate must be a decimal between 0 and 1 (0.06 for a 6% "
            f"CPR), not {conditional_prepayment_rate!r}."
        )

    return 1 - (1 - conditional_prepayment_rate) ** (1 / MONTHS_PER_YEAR)


def get_pass_through_cash_flows(
    principal: float,
    mortgage_rate: float,
    pass_through_rate: float,
    remaining_months: int = 360,
    loan_age: int = 0,
    psa_speed: float = 100,
    conditional_prepayment_rate: float | np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    """
    Calculate the monthly cash flows of a mortgage pass-through security: the interest, the
    scheduled principal and the prepayments that the owners of a pool of fixed-rate mortgages
    receive.

    The homeowners pay the mortgage rate and can repay their loan at any time. The investors
    receive the interest at the lower pass-through rate, since the servicer and the guarantor
    of the loans keep the difference, and all the principal: what the payments repay and
    what is repaid early.

    The formula is as follows:

    - Payment_k = Outstanding_k * r / (1 - (1 + r)^(-(n - k + 1)))
    - Interest_k = Outstanding_k * Pass Through Rate / 12
    - Scheduled Principal_k = Payment_k - Outstanding_k * r
    - Prepayment_k = SMM_k * (Outstanding_k - Scheduled Principal_k)
    - Principal_k = Scheduled Principal_k + Prepayment_k
    - Outstanding_{k+1} = Outstanding_k - Principal_k

    Where r = mortgage rate / 12, n is the number of remaining months and $$SMM_k$$ the monthly
    prepayment rate of `get_single_monthly_mortality`, by default of the PSA model
    (`get_psa_prepayment_rate`) with the loans in month `loan_age` + k of their life. Without
    prepayments and fees the schedule is that of `get_amortization_schedule`.

    For more information, see Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies."
    Pearson, 9th edition.

    Referenced against:
    - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, section B:
      https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

    Args:
        principal (float): The principal of the pool outstanding today.
        mortgage_rate (float): The average rate of the mortgages, the gross coupon, as a
            decimal.
        pass_through_rate (float): The rate that the investors receive, the net coupon, as a
            decimal, at most the mortgage rate.
        remaining_months (int, optional): The number of monthly payments left. Defaults to 360.
        loan_age (int, optional): The number of months since the mortgages were originated,
            which places them in the PSA model. Defaults to 0.
        psa_speed (float, optional): The speed of the prepayments in percent of the PSA model.
            Defaults to 100.
        conditional_prepayment_rate (float | np.ndarray | pd.Series | None, optional): The annual
            prepayment rate as a decimal instead of the PSA model, one for every month or one
            per remaining month. Defaults to None.

    Returns:
        pd.DataFrame: By month (1 to remaining_months) the Outstanding principal at its start,
        the Prepayment Rate (the CPR) of the month, the Interest and Scheduled Principal, the
        Prepayment, the total Principal and the Cash Flow of the investors.

    Raises:
        InvalidArgumentError: If the principal or the remaining months are not above zero, the
            loan age is negative, the pass-through rate is not between zero and the mortgage
            rate, or the prepayment rates are not one per month.
    """
    if not principal > 0:
        raise InvalidArgumentError(f"principal must be above 0, not {principal!r}.")
    if remaining_months != int(remaining_months) or remaining_months < 1:
        raise InvalidArgumentError(
            f"remaining_months must be a whole number of at least 1, not {remaining_months!r}."
        )
    if loan_age != int(loan_age) or loan_age < 0:
        raise InvalidArgumentError(
            f"loan_age must be a whole number of at least 0, not {loan_age!r}."
        )
    if not 0 <= pass_through_rate <= mortgage_rate:
        raise InvalidArgumentError(
            f"The pass-through rate must be between 0 and the mortgage rate of "
            f"{mortgage_rate}, not {pass_through_rate}."
        )

    months = np.arange(1, int(remaining_months) + 1)
    if conditional_prepayment_rate is None:
        prepayment_rate = np.asarray(
            get_psa_prepayment_rate(int(loan_age) + months, psa_speed)
        )
    else:
        prepayment_rate = np.asarray(conditional_prepayment_rate, dtype=float)
        if prepayment_rate.ndim and prepayment_rate.shape != months.shape:
            raise InvalidArgumentError(
                f"conditional_prepayment_rate must be one rate or one for each of the "
                f"{months.size} months, not {prepayment_rate.size}."
            )
        prepayment_rate = np.broadcast_to(prepayment_rate, months.shape)
    mortality = np.asarray(get_single_monthly_mortality(prepayment_rate))

    # The payment is an annuity over the months that are left, so the share of the balance it
    # repays depends on their number alone, however much was repaid early before.
    periods_left = (months.size - months + 1).astype(float)
    rate = mortgage_rate / MONTHS_PER_YEAR
    repaid_share = (
        rate / (1 - (1 + rate) ** -periods_left) - rate if rate else 1 / periods_left
    )
    share_left = np.cumprod((1 - repaid_share) * (1 - mortality))

    outstanding = principal * np.concatenate([[1.0], share_left[:-1]])
    interest = outstanding * pass_through_rate / MONTHS_PER_YEAR
    scheduled_principal = outstanding * repaid_share
    prepayment = (outstanding - scheduled_principal) * mortality

    return pd.DataFrame(
        {
            "Outstanding": outstanding,
            "Prepayment Rate": prepayment_rate,
            "Interest": interest,
            "Scheduled Principal": scheduled_principal,
            "Prepayment": prepayment,
            "Principal": scheduled_principal + prepayment,
            "Cash Flow": interest + scheduled_principal + prepayment,
        },
        index=pd.Index(months, name="Month"),
    )


def get_pass_through_measures(
    cash_flows: pd.DataFrame,
    price: float | None = None,
    yield_to_maturity: float | None = None,
    payment_delay: int = 24,
    accrued_days: int = 0,
) -> pd.Series:
    """
    Calculate the price, yield, weighted average life, durations and convexity of a mortgage
    pass-through security from its cash flows, those of `get_pass_through_cash_flows`: what
    it is worth and how long the investment lasts when the mortgages are repaid at the speed
    the cash flows assume.

    Given the price it solves the yield, given the yield it returns the price. The payment of
    a month reaches the investors only after a delay, as the servicer collects and passes on
    the money first, which lowers the yield at a given price.

    The formula is as follows:

    - t_k = (30 * k + Delay - Accrued Days) / 360
    - Dirty Price = 100 * sum(CF_k / (1 + y / 2)^(2 * t_k)) / Outstanding_1
    - Price = Dirty Price - 100 * Interest_1 / Outstanding_1 * Accrued Days / 30
    - Mortgage Yield = 12 * ((1 + y / 2)^(1 / 6) - 1)
    - Weighted Average Life = sum(t_k * Principal_k) / sum(Principal_k)
    - Macaulay Duration = sum(t_k * CF_k / (1 + y / 2)^(2 * t_k)) / sum(CF_k / (1 + y / 2)^(2 * t_k))
    - Modified Duration = Macaulay Duration / (1 + y / 2)

    Where $$CF_k$$ is the cash flow of month k, $$t_k$$ the time in years until it is paid, with
    months of 30 days, and y the bond-equivalent yield, which is compounded twice a year as
    the yields of US Treasuries, so the two can be compared. The mortgage yield is the same
    yield compounded monthly.

    The durations and the convexity keep the prepayments as they are in the cash flows. In
    practice homeowners refinance when rates fall, so the price rises less than they say. To
    include that, compare the price at a lower yield with a higher speed.

    Referenced against:
    - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, sections E and G:
      https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

    Args:
        cash_flows (pd.DataFrame): The monthly Outstanding, Interest, Principal and Cash Flow.
        price (float | None, optional): The clean price in percent of the outstanding principal,
            as pass-throughs are quoted. Defaults to None, calculated from the yield.
        yield_to_maturity (float | None, optional): The bond-equivalent yield as a decimal.
            Defaults to None, solved from the price.
        payment_delay (int, optional): The days between the end of a month and its payment.
            Defaults to 24, that of Fannie Mae and the uniform mortgage-backed securities (a
            stated delay of 55 days, which counts the month as well). It is 14 for Ginnie Mae
            I and 19 for Ginnie Mae II.
        accrued_days (int, optional): The days of the first month that have passed at
            settlement, from 0 to 29, of which the seller receives the interest. Defaults to 0.

    Returns:
        pd.Series: The Price (clean), Accrued Interest and Dirty Price in percent of the
        outstanding principal, the Yield to Maturity (bond-equivalent) and Mortgage Yield, and
        the Weighted Average Life, Macaulay's Duration, Modified Duration (in years) and
        Convexity.

    Raises:
        InvalidArgumentError: If neither or both of price and yield_to_maturity are given, or
            the payment delay or the accrued days are out of range.
    """
    if (price is None) == (yield_to_maturity is None):
        raise InvalidArgumentError("Give either the price or the yield_to_maturity.")
    if not payment_delay >= 0:
        raise InvalidArgumentError(
            f"payment_delay must be at least 0 days, not {payment_delay!r}."
        )
    if not 0 <= accrued_days < 30:  # noqa: PLR2004
        raise InvalidArgumentError(
            f"accrued_days must be between 0 and 29, not {accrued_days!r}."
        )

    outstanding = float(cash_flows["Outstanding"].iloc[0])
    amounts = 100 * cash_flows["Cash Flow"].to_numpy(dtype=float) / outstanding
    principal = cash_flows["Principal"].to_numpy(dtype=float)
    years = (30 * np.arange(1, amounts.size + 1) + payment_delay - accrued_days) / 360
    accrued_interest = (
        100 * float(cash_flows["Interest"].iloc[0]) / outstanding * accrued_days / 30
    )

    def dirty_price(rate: float) -> float:
        return float((amounts * (1 + rate / 2) ** (-2 * years)).sum())

    if yield_to_maturity is None:
        target = float(price) + accrued_interest
        yield_to_maturity = solve_with_secant_method(
            lambda rate: dirty_price(rate) - target,
            0.05,
            1e-10,
            100,
            residual_tolerance=RESIDUAL_PRICE_TOLERANCE * max(abs(target), 1),
        )

    discounted = amounts * (1 + yield_to_maturity / 2) ** (-2 * years)
    full_price = float(discounted.sum())
    macaulays_duration = float((years * discounted).sum() / full_price)

    return pd.Series(
        {
            "Price": full_price - accrued_interest,
            "Accrued Interest": accrued_interest,
            "Dirty Price": full_price,
            "Yield to Maturity": yield_to_maturity,
            "Mortgage Yield": MONTHS_PER_YEAR
            * ((1 + yield_to_maturity / 2) ** (1 / 6) - 1),
            "Weighted Average Life": float((years * principal).sum() / principal.sum()),
            "Macaulay's Duration": macaulays_duration,
            "Modified Duration": macaulays_duration / (1 + yield_to_maturity / 2),
            "Convexity": float(
                (2 * years * (2 * years + 1) * discounted).sum()
                / (4 * (1 + yield_to_maturity / 2) ** 2 * full_price)
            ),
        }
    )
