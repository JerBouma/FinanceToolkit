"""Loans Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.economics.sources import (
    fred_model as economics_fred_model,
    freddie_mac_model,
)
from financetoolkit.fixedincome.loans import loan_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import InvalidArgumentError, handle_errors
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class LoansFixedIncome:
    """
    Loans: the loan payment, the affordable loan and the amortization schedule.
    """

    def _get_mortgage_rates(self) -> pd.Series:
        """
        The weekly 30-year fixed mortgage rate of Freddie Mac's Primary Mortgage Market Survey
        between the start and end date, as a decimal, from FRED when a FRED API key is set and
        from Freddie Mac otherwise (the same figures, see `Economics.get_mortgage_rate_30_year`)
        -- shared by the loan calculations, which take it as the rate of a new loan. Empty when
        the source could not be reached, which the source reports, so the callers return no
        data without a second message.
        """
        mortgage_rates = (
            economics_fred_model.get_mortgage_rate_30_year(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else freddie_mac_model.get_mortgage_rate_30_year()
        )
        if mortgage_rates.empty:
            return pd.Series(dtype=float, name="Rate")

        rates = (
            mortgage_rates["United States"]
            .loc[self._start_date : self._end_date]
            .dropna()
            .rename("Rate")
        )

        if rates.empty:
            raise ValueError(
                f"There is no 30-year mortgage rate between {self._start_date} and "
                f"{self._end_date}."
            )

        return rates

    @staticmethod
    def _check_loan_terms(**terms: float | None) -> None:
        """
        Refuse a loan term that is not above zero (a principal, term, number of payments or
        payment of zero or below has no annuity), naming it. A term of None is left out.

        Raises:
            InvalidArgumentError: If a term is not above zero.
        """
        for name, value in terms.items():
            if value is not None and not value > 0:
                raise InvalidArgumentError(
                    f"{name} must be above 0, not {value!r}. Please pass a positive {name}."
                )

    @handle_errors
    def get_loan_payment(
        self,
        principal: float = 400_000,
        years: float = 30,
        payments_per_year: int = 12,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the monthly payment of a new 30-year fixed-rate mortgage at every weekly US
        mortgage rate: what the same loan costs a buyer at each date, with the total interest
        over its life, the interest in its first payment and how the payment compares with the
        one at the start date.

        The loan payment is the monthly payment of a fixed-rate mortgage, an annuity: it is repaid in equal payments
        that cover the interest on the balance and repay part of the loan. The payment depends on the mortgage rate, so
        the same house at the same price costs a buyer more each month when rates rise. Following the payment of a new
        30-year mortgage through the weekly US mortgage rates shows this through the rate cycle, with the total interest
        over the life of the loan, the interest in the first payment and how the payment compares with the one at the
        start date. A 400,000 US dollar loan costs 1,611.86 a month at the 2.65% of January 2021 and 2,709.74 at 7.18%,
        68.1% more.

        The formula for the loan payment is as follows:

        - Payment = L * r / (1 - (1 + r)^(-n)) if r != 0
        - Payment = L / n if r = 0
        - Total Interest = Payment * n - L
        - First Payment Interest = L * r
        - Change = Payment / Payment_0 - 1

        Where L is the principal, the amount borrowed, r the rate per payment (the rate divided by the payments per
        year), n the number of payments (the years times the payments per year) and $$Payment_0$$ the Payment on the
        first date, the base of the Change.

        Read the payment as the monthly cost of the loan at that rate, with the principal held fixed, so the change
        column isolates what a rate move alone does to the cost. The total interest is what the buyer pays beyond the
        amount borrowed, and the first payment's interest shows how little of an early payment repays principal on a
        long loan. A zero rate gives the principal divided by the number of payments.

        Also known as: mortgage payment, monthly payment, annuity payment, mortgage calculator,
        loan calculator, cost of a mortgage.

        For more information, see the following book:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            principal (float, optional): The amount borrowed, above 0. Defaults to 400,000.
            years (float, optional): The term of the loan in years, above 0. The rate stays the 30-year
                fixed mortgage rate for another term. Defaults to 30.
            payments_per_year (int, optional): The number of payments per year, at least 1. Defaults to 12.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per survey date the Rate (a decimal), the Payment, the Total Interest
            over the life of the loan and the First Payment Interest, in the currency of the
            principal, and the Change of the Payment since the first date (a decimal), as the
            Change of the affordable loan. The change between two other dates follows from
            narrowing start_date to the first of them.

        Notes:
        - The rate is that of `Economics.get_mortgage_rate_30_year`, from FRED when a FRED API key is set and from
          Freddie Mac otherwise.
        - For a rate of your own, use `loan_model.get_loan_payment`, which takes a number or a series of rates.
        - Related measures: the affordable loan, the amortization schedule.
        - The mortgage rates are the weekly averages of the 30-year fixed rate in Freddie Mac's Primary Mortgage Market
          Survey. US mortgage rates are quoted as a nominal annual rate compounded monthly, so the rate per payment is
          the annual rate divided by twelve (7.18% is 0.5983% a month).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2021-01-01', end_date='2026-11-06')

        fixedincome.get_loan_payment().iloc[[0, -1]]
        ```

        Which returns:

        | Date       |   Rate |   Payment |   Total Interest |   First Payment Interest |   Change |
        |:-----------|-------:|----------:|-----------------:|-------------------------:|---------:|
        | 2021-01-07 | 0.0265 |   1611.86 |           180268 |                  883.333 |   0      |
        | 2026-11-05 | 0.0718 |   2709.74 |           575506 |                 2393.33  |   0.6811 |
        """
        self._check_loan_terms(
            principal=principal, years=years, payments_per_year=payments_per_year
        )
        rates = self._get_mortgage_rates()
        if rates.empty:
            return pd.DataFrame()
        payment = loan_model.get_loan_payment(
            principal, rates, years, payments_per_year
        )

        loan_payment = pd.DataFrame(
            {
                "Rate": rates,
                "Payment": payment,
                "Total Interest": payment * years * payments_per_year - principal,
                "First Payment Interest": principal * rates / payments_per_year,
                "Change": payment / payment.iloc[0] - 1,
            }
        )

        return apply_rounding(
            loan_payment, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_affordable_loan(
        self,
        payment: float | None = None,
        principal: float = 400_000,
        years: float = 30,
        payments_per_year: int = 12,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the loan a fixed monthly payment carries at every weekly US mortgage rate:
        the 30-year fixed-rate mortgage the payment repays, and how that loan compares with the
        one it carried at the start date.

        The affordable loan is the amount a fixed monthly payment can repay. A fixed-rate mortgage is an
        annuity, repaid in equal payments, so the same monthly budget repays a smaller loan when rates
        rise: it measures how much house a buyer can afford as rates move. The 1,611.86 a month of a
        400,000 US dollar loan at 2.65% carries 237,935 at 7.18%.

        The mortgage rates are the weekly averages of the 30-year fixed rate in Freddie Mac's Primary
        Mortgage Market Survey. US mortgage rates are quoted as a nominal annual rate compounded monthly,
        so the rate per payment is the annual rate divided by twelve.

        The formula for the affordable loan is as follows:

        - Affordable Loan = P * (1 - (1 + r)^(-n)) / r if r != 0
        - Affordable Loan = P * n if r = 0
        - Change = Affordable Loan / Affordable Loan_0 - 1

        Where P is the payment per period, r the rate per payment (the rate divided by the payments per year), n the
        number of payments (the years times the payments per year) and $$Affordable Loan_0$$ the Affordable Loan on the
        first date, the base of the Change.

        The affordable loan is the principal a fixed monthly payment supports at each rate: a fall in it is the
        borrowing power that higher rates take away from the same budget. The change against the start date shows that
        loss in proportion. The figure is for a 30-year loan by default at the stated rate, so a shorter term gives a
        different amount for the same payment.

        Also known as: affordability, how much can I borrow, mortgage affordability, borrowing
        capacity, loan amount from payment.

        For more information, see the following book:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            payment (float | None, optional): The payment per period, above 0. Defaults to None, the
                payment of a loan of principal at the first rate between the start and end date.
            principal (float, optional): The loan, above 0, whose payment at the first rate is used when
                no payment is given. Defaults to 400,000.
            years (float, optional): The term of the loan in years, above 0. The rate stays the 30-year
                fixed mortgage rate for another term. Defaults to 30.
            payments_per_year (int, optional): The number of payments per year, at least 1. Defaults to 12.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per survey date the Rate (a decimal), the Payment, the Affordable Loan
            and its Change since the first date (a decimal).

        Notes:
        - By default the payment is the one a 400,000 US dollar loan had at the first rate of the range.
        - The rate comes from FRED when a FRED API key is set and from Freddie Mac otherwise.
        - For a rate of your own, use `loan_model.get_affordable_loan`.
        - Related measures: the loan payment.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2021-01-01', end_date='2026-11-06')

        fixedincome.get_affordable_loan().iloc[[0, -1]]
        ```

        Which returns:

        | Date       |   Rate |   Payment |   Affordable Loan |   Change |
        |:-----------|-------:|----------:|------------------:|---------:|
        | 2021-01-07 | 0.0265 | 1611.8552 |       400000.0000 |   0.0000 |
        | 2026-11-05 | 0.0718 | 1611.8552 |       237935.0883 |  -0.4052 |
        """
        self._check_loan_terms(
            payment=payment,
            principal=principal,
            years=years,
            payments_per_year=payments_per_year,
        )
        rates = self._get_mortgage_rates()
        if rates.empty:
            return pd.DataFrame()

        if payment is None:
            payment = loan_model.get_loan_payment(
                principal, float(rates.iloc[0]), years, payments_per_year
            )

        affordable_loan = loan_model.get_affordable_loan(
            payment, rates, years, payments_per_year
        )

        affordable = pd.DataFrame(
            {
                "Rate": rates,
                "Payment": payment,
                "Affordable Loan": affordable_loan,
                "Change": affordable_loan / affordable_loan.iloc[0] - 1,
            }
        )

        return apply_rounding(
            affordable, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_amortization_schedule(
        self,
        principal: float = 400_000,
        years: float = 30,
        payments_per_year: int = 12,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the amortization schedule of a new 30-year fixed-rate mortgage at the US
        mortgage rate of a date: per monthly payment the part that is interest, the part that
        repays the loan and the balance left.

        An amortization schedule splits each payment of a loan into the part that is interest and the part that repays
        the loan, with the balance left after it. It answers how a mortgage is paid off over time: how much of each
        payment goes to the lender as interest, how fast the debt falls and what is still owed at any point, for example
        when selling or refinancing.

        The formula for the amortization schedule is as follows:

        - Payment = L * r / (1 - (1 + r)^(-n))
        - Interest(k) = Balance(k - 1) * r
        - Principal(k) = Payment - Interest(k)
        - Balance(k) = Balance(k - 1) - Principal(k)

        Where L is the principal, the balance before the first payment, r = Rate / payments per year the rate per payment, n the number of payments and
        Payment the annuity payment of the loan, the same every period. Early payments are mostly interest, the more so
        the higher the rate: the first payment of a 400,000 US dollar loan at 7.18% is 2,393.33 of interest and 316.41
        of repayment. As the balance falls, the interest part shrinks and the repayment part grows, so half the loan is
        repaid well after half the term.

        The schedule shows how sensitive the cost of a home is to the rate: at a higher rate the same payment repays
        less of the loan in the early years, and the total interest over the term can exceed the principal. Compare
        schedules at the rates of different dates to see how the rate environment changes the cost of the same house,
        and the loan payment and affordable loan of the same module for the payment and the loan size a payment can
        carry.

        For more information, see the following sources:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.
        - Freddie Mac, About the Primary Mortgage Market Survey: https://www.freddiemac.com/pmms/about-pmms

        Also known as: amortization table, mortgage schedule, repayment schedule, interest and
        principal per payment, remaining balance.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            principal (float, optional): The amount borrowed, above 0. Defaults to 400,000.
            years (float, optional): The term of the loan in years, above 0. The rate stays the 30-year
                fixed mortgage rate for another term. Defaults to 30.
            payments_per_year (int, optional): The number of payments per year, at least 1. Defaults to 12.
            date (str | None, optional): The date of the rate (YYYY-MM-DD). Defaults to None, the
                latest rate up to the end date.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per payment number (1 to years * payments per year) the Rate (a
            decimal), the Payment, the Interest, the Principal repaid and the Balance after it.

        Notes:
        - The payment is calculated as in the loan payment.
        - The rate comes from FRED when a FRED API key is set and from Freddie Mac otherwise.
        - For a rate of your own, use `loan_model.get_amortization_schedule`.
        - The mortgage rate is the weekly average 30-year fixed rate of Freddie Mac's Primary Mortgage Market Survey on
          the date (the last survey on or before it). Freddie Mac calculates it from the rates of the thousands of loan
          applications that lenders submit to it each week, for conventional, conforming, fully amortizing home purchase
          loans on a single-family home, for a borrower with good credit and a 20% down payment. US mortgage rates are
          quoted as a nominal annual rate compounded monthly.
        - The survey rate is an average for borrowers with good credit and a 20% down payment; a borrower with a lower
          score, a smaller down payment or a larger (jumbo) loan pays more, and points paid up front to lower the rate
          are not part of it. The payment here is principal and interest only: property taxes, home insurance and
          mortgage insurance that most borrowers pay with it are left out. The schedule assumes the loan runs its full
          term with no extra payments, while many mortgages are repaid early through a sale or a refinancing, which this
          schedule does not model.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-01-01', end_date='2026-11-06')

        fixedincome.get_amortization_schedule().iloc[[0, 1, 2, 119, 239, 359]]
        ```

        Which returns:

        |   Payment Number |   Rate |   Payment |   Interest |   Principal |     Balance |
        |-----------------:|-------:|----------:|-----------:|------------:|------------:|
        |                1 | 0.0718 | 2709.7393 |  2393.3333 |    316.4060 | 399683.5940 |
        |                2 | 0.0718 | 2709.7393 |  2391.4402 |    318.2992 | 399365.2948 |
        |                3 | 0.0718 | 2709.7393 |  2389.5357 |    320.2036 | 399045.0912 |
        |              120 | 0.0718 | 2709.7393 |  2066.2399 |    643.4995 | 344689.0688 |
        |              240 | 0.0718 | 2709.7393 |  1393.1739 |   1316.5655 | 231525.8632 |
        |              360 | 0.0718 | 2709.7393 |    16.1168 |   2693.6225 |      0.0000 |
        """
        self._check_loan_terms(
            principal=principal, years=years, payments_per_year=payments_per_year
        )
        rates = self._get_mortgage_rates()
        if rates.empty:
            return pd.DataFrame()
        if date is not None:
            rates = rates.loc[:date]
            if rates.empty:
                raise ValueError(
                    f"There is no 30-year mortgage rate on or before {date} after the "
                    f"start date {self._start_date}."
                )
        rate = float(rates.iloc[-1])

        schedule = loan_model.get_amortization_schedule(
            principal, rate, years, payments_per_year
        )
        schedule.insert(0, "Rate", rate)

        return apply_rounding(
            schedule, rounding if rounding is not None else self._rounding
        )
