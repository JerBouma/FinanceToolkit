"""Loans Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.economics.sources import (
    fred_model as economics_fred_model,
    freddie_mac_model,
)
from financetoolkit.fixedincome.loans import loan_model, mortgage_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import InvalidArgumentError, handle_errors
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class LoansFixedIncome:
    """
    Loans: the loan payment, the affordable loan, the amortization schedule and the
    pass-through securities of mortgages with their prepayments.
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

    def _get_mortgage_rate(self, date: str | None) -> float | None:
        """
        The 30-year fixed mortgage rate of the last survey on or before the date, or of the latest
        survey up to the end date without one, as a decimal. None when the source could not be
        reached, see `_get_mortgage_rates`.
        """
        rates = self._get_mortgage_rates()
        if rates.empty:
            return None
        if date is not None:
            rates = rates.loc[:date]
            if rates.empty:
                raise ValueError(
                    f"There is no 30-year mortgage rate on or before {date} after the "
                    f"start date {self._start_date}."
                )

        return float(rates.iloc[-1])

    @staticmethod
    def _get_pass_through_terms(rate: float, fees: float, years: float) -> dict:
        """
        The terms of the pass-through of a new pool of mortgages at the rate: the mortgage rate, the
        pass-through rate that is left after the fees and the number of monthly payments.

        Raises:
            InvalidArgumentError: If the fees are not between zero and the mortgage rate, or the
                term is not a whole number of months.
        """
        if not 0 <= fees <= rate:
            raise InvalidArgumentError(
                f"fees must be between 0 and the mortgage rate of {rate}, not {fees!r}."
            )
        months = round(years * mortgage_model.MONTHS_PER_YEAR, 6)
        if months < 1 or months % 1:
            raise InvalidArgumentError(
                f"years must be a whole number of months above 0, not {years!r}."
            )

        return {
            "mortgage_rate": rate,
            "pass_through_rate": rate - fees,
            "remaining_months": int(months),
        }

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
          schedule does not model. See the pass-through cash flows of the same module for loans that are repaid early.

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
        rate = self._get_mortgage_rate(date)
        if rate is None:
            return pd.DataFrame()

        schedule = loan_model.get_amortization_schedule(
            principal, rate, years, payments_per_year
        )
        schedule.insert(0, "Rate", rate)

        return apply_rounding(
            schedule, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_pass_through_cash_flows(
        self,
        principal: float = 1_000_000,
        years: float = 30,
        psa_speed: float = 100,
        conditional_prepayment_rate: float | None = None,
        fees: float = 0.0075,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the monthly cash flows of a mortgage pass-through security on new 30-year
        fixed-rate mortgages at the US mortgage rate of a date: the interest, the scheduled
        principal and the prepayments that the investors in a pool of mortgages receive.

        A mortgage pass-through is the basic mortgage-backed security (MBS). It passes the monthly payments of a pool of
        mortgages on to the investors who own it, after the fees of the servicer that collects them and of the agency
        that guarantees them. It differs from other bonds in two ways: every payment repays a part of the principal, and
        homeowners can repay the whole loan at any time, which they do when they move or when a new loan is cheaper. So
        nobody knows in advance when the principal comes back. Investors describe this with a prepayment speed.

        The usual scale is the PSA model, the standard prepayment model of the Bond Market Association. At 100 PSA the
        prepayments run at 0.2% of the pool a year in the first month, rise by 0.2% every month as the loans age and
        stay at 6% a year from month 30. At 200 PSA they are twice as high in every month.

        The formula for the pass-through cash flows is as follows:

        - CPR_k = min(Speed / 100 * 0.002 * min(k, 30), 1)
        - SMM_k = 1 - (1 - CPR_k)^(1 / 12)
        - Payment_k = Outstanding_k * r / (1 - (1 + r)^(-(n - k + 1)))
        - Interest_k = Outstanding_k * Pass Through Rate / 12
        - Scheduled Principal_k = Payment_k - Outstanding_k * r
        - Prepayment_k = SMM_k * (Outstanding_k - Scheduled Principal_k)
        - Outstanding_{k+1} = Outstanding_k - Scheduled Principal_k - Prepayment_k

        Where k is the month, n the number of months, r the mortgage rate / 12, $$CPR_k$$ the conditional prepayment
        rate, an annual rate, and $$SMM_k$$ the single monthly mortality, the share of the pool that is repaid early in
        the month. The pass-through rate is the mortgage rate minus the fees.

        Compare the prepayments with the scheduled principal: in the early years most of the principal comes from
        prepayments, even at a moderate speed, so the speed decides how long the investment lasts. A higher speed moves
        principal to the front and lowers all later interest, which hurts an investor who paid more than par. From 100 PSA
        on the cash flow grows until month 30, as the prepayments do, and then falls with the balance.

        Also known as: mortgage-backed security, MBS, agency MBS, mortgage pool, prepayments, PSA speed, CPR, SMM,
        single monthly mortality, conditional prepayment rate.

        For more information, see the following book:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

        Referenced against:
        - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, section B:
          https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            principal (float, optional): The principal of the pool, above 0. Defaults to 1,000,000.
            years (float, optional): The term of the mortgages in years, a whole number of months. The rate
                stays the 30-year fixed mortgage rate for another term. Defaults to 30.
            psa_speed (float, optional): The speed of the prepayments in percent of the PSA model, at least
                0 (0 for no prepayments). Defaults to 100.
            conditional_prepayment_rate (float | None, optional): One annual prepayment rate for all months
                as a decimal, from 0 to 1, instead of the PSA model. Defaults to None.
            fees (float, optional): The part of the mortgage rate that the servicer and the guarantor keep,
                as a decimal. Defaults to 0.0075.
            date (str | None, optional): The date of the rate (YYYY-MM-DD). Defaults to None, the
                latest rate up to the end date.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per Month (1 to years * 12) the Mortgage Rate and Pass-Through Rate, the
            Outstanding principal at the start of the month, the Prepayment Rate (the CPR, a decimal),
            the Interest and Scheduled Principal, the Prepayment, the total Principal and the Cash Flow.

        Notes:
        - The rate comes from FRED when a FRED API key is set and from Freddie Mac otherwise, as for the
          amortization schedule.
        - The default fees are the minimum servicing fee of Fannie Mae, 0.25%
          (https://servicing-guide.fanniemae.com/svc/f-2-08/servicing-fees-mbs-mortgage-loans), and the ongoing
          guarantee fee, which was 0.49% on average for the loans that Fannie Mae and Freddie Mac acquired in 2024
          (https://www.fhfa.gov/reports/single-family-guarantee-fees/2024).
        - Defaults of homeowners come back as prepayments, as the agency guarantees the principal.
        - For a pool of your own, with another rate, older loans or a prepayment rate per month, use
          `mortgage_model.get_pass_through_cash_flows`.
        - Related measures: the pass-through measures, the amortization schedule.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-01-01', end_date='2026-11-06')

        fixedincome.get_pass_through_cash_flows(
            psa_speed=150,
            show_columns=["Outstanding", "Prepayment Rate", "Interest", "Scheduled Principal", "Prepayment", "Cash Flow"],
        ).iloc[[0, 1, 29, 119, 239, 359]]
        ```

        Which returns:

        |   Month |   Outstanding |   Prepayment Rate |   Interest |   Scheduled Principal |   Prepayment |   Cash Flow |
        |--------:|--------------:|------------------:|-----------:|----------------------:|-------------:|------------:|
        |       1 |         1e+06 |             0.003 |  5358.33   |               791.015 |      250.146 |    6399.49  |
        |       2 |    998959     |             0.006 |  5352.75   |               795.549 |      500.459 |    6648.76  |
        |      30 |    871627     |             0.09  |  4670.47   |               840.678 |     6816.88  |   12328     |
        |     120 |    380452     |             0.09  |  2038.59   |               708.942 |     2972.79  |    5720.32  |
        |     240 |     99893.8   |             0.09  |   535.264  |               564.832 |      777.589 |    1877.68  |
        |     360 |       450.015 |             0.09  |     2.4113 |               450.015 |        0     |     452.426 |
        """
        self._check_loan_terms(principal=principal, years=years)
        rate = self._get_mortgage_rate(date)
        if rate is None:
            return pd.DataFrame()
        terms = self._get_pass_through_terms(rate, fees, years)

        cash_flows = mortgage_model.get_pass_through_cash_flows(
            principal,
            psa_speed=psa_speed,
            conditional_prepayment_rate=conditional_prepayment_rate,
            **terms,
        )
        cash_flows.insert(0, "Mortgage Rate", terms["mortgage_rate"])
        cash_flows.insert(1, "Pass-Through Rate", terms["pass_through_rate"])

        return apply_rounding(
            cash_flows, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_pass_through_measures(
        self,
        psa_speeds: float | list[float] | None = None,
        price: float | None = None,
        yield_to_maturity: float | None = None,
        years: float = 30,
        fees: float = 0.0075,
        payment_delay: int = 24,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the price, yield, weighted average life, durations and convexity of a mortgage
        pass-through security at several prepayment speeds: how much the value and the length of
        the investment depend on when homeowners repay the mortgages, for new 30-year fixed-rate
        mortgages at the US mortgage rate of a date.

        A mortgage pass-through (the basic mortgage-backed security) has no fixed maturity, as homeowners repay their
        loans early when they move or refinance. The weighted average life is therefore used in its place: the average
        time until a dollar of principal is paid back. It is long when few homeowners prepay and short when many do.
        The same holds for the duration, the percentage the price falls when the yield rises by one percentage point.

        Every row assumes another speed of the PSA model: at 100 PSA the prepayments rise to 6% of the pool a year in
        the first 30 months and stay there, at 200 PSA they are twice as high.

        The formula for the pass-through measures is as follows:

        - t_k = (30 * k + Delay) / 360
        - Price = 100 * sum(CF_k / (1 + y / 2)^(2 * t_k)) / Outstanding_1
        - Mortgage Yield = 12 * ((1 + y / 2)^(1 / 6) - 1)
        - Weighted Average Life = sum(t_k * Principal_k) / sum(Principal_k)
        - Macaulay Duration = sum(t_k * CF_k / (1 + y / 2)^(2 * t_k)) / sum(CF_k / (1 + y / 2)^(2 * t_k))
        - Modified Duration = Macaulay Duration / (1 + y / 2)

        Where $$CF_k$$ is the cash flow of month k (see the pass-through cash flows), $$t_k$$ the time in years until the
        investors receive it, Delay the days the payment takes to reach them and y the yield, a bond-equivalent yield
        that is compounded twice a year like that of US Treasuries.

        Read the table from the top down as rates that fall and homeowners that refinance: the average life and the
        duration shrink, so the investor gets the principal back when it can only be invested at lower rates
        (contraction risk). When rates rise the opposite happens and the money is locked in for longer (extension risk).
        Give a yield below the pass-through rate to see the first effect in the price: the premium over par gets smaller
        with every step in speed, because the high interest is received for a shorter time. This is why the price of a
        pass-through rises less when yields fall than it drops when they rise, its negative convexity.

        Also known as: mortgage-backed security, MBS, agency MBS, average life, WAL, prepayment risk, contraction risk,
        extension risk, cash flow yield, PSA speed.

        For more information, see the following book:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

        Referenced against:
        - SIFMA, Standard Formulas for the Analysis of Mortgage-Backed Securities, sections E and G:
          https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            psa_speeds (float | list[float] | None, optional): The prepayment speeds in percent of the PSA
                model, each at least 0. Defaults to None, which is 0, 50, 100, 150, 200, 300 and 400.
            price (float | None, optional): The price in percent of the principal, for which the yield is
                calculated. Defaults to None, which is 100 (par) when no yield is given.
            yield_to_maturity (float | None, optional): The bond-equivalent yield as a decimal, for which
                the price is calculated instead. Defaults to None.
            years (float, optional): The term of the mortgages in years, a whole number of months. The rate
                stays the 30-year fixed mortgage rate for another term. Defaults to 30.
            fees (float, optional): The part of the mortgage rate that the servicer and the guarantor keep,
                as a decimal. Defaults to 0.0075.
            payment_delay (int, optional): The days between the end of a month and its payment. Defaults to
                24, that of the uniform mortgage-backed securities of Fannie Mae and Freddie Mac.
            date (str | None, optional): The date of the rate (YYYY-MM-DD). Defaults to None, the
                latest rate up to the end date.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per PSA Speed the Mortgage Rate and Pass-Through Rate, the Price in percent of the
            principal, the Yield to Maturity (bond-equivalent) and Mortgage Yield (compounded monthly) as
            decimals, the Weighted Average Life, Macaulay's Duration and Modified Duration in years and the
            Convexity.

        Notes:
        - The rate comes from FRED when a FRED API key is set and from Freddie Mac otherwise, and the default fees are
          explained at the pass-through cash flows.
        - The durations and the convexity of a row hold its speed fixed. For the effect of rates on the speed, compare
          the price at a lower yield and a higher speed with the price at a higher yield and a lower speed.
        - The payment delay lowers the yield at par slightly below the bond equivalent of the pass-through rate, the
          more so the faster the pool is repaid. The stated delay of the uniform mortgage-backed securities is 55 days,
          which counts the month in which the interest accrues as well.
        - The price is at the start of a month, without accrued interest. For a settlement within the month, a pool with
          older loans or a rate of its own, use `mortgage_model.get_pass_through_measures`.
        - Related measures: the pass-through cash flows, the duration, the callable bond price.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-01-01', end_date='2026-11-06')

        fixedincome.get_pass_through_measures(
            yield_to_maturity=0.055,
            show_columns=["Price", "Yield to Maturity", "Weighted Average Life", "Modified Duration", "Convexity"],
        )
        ```

        Which returns:

        |   PSA Speed |   Price |   Yield to Maturity |   Weighted Average Life |   Modified Duration |   Convexity |
        |------------:|--------:|--------------------:|------------------------:|--------------------:|------------:|
        |           0 | 111.062 |               0.055 |                 20.1052 |             11.0841 |    191.906  |
        |          50 | 108.875 |               0.055 |                 15.0624 |              9.051  |    135.863  |
        |         100 | 107.327 |               0.055 |                 11.7307 |              7.579  |     98.7059 |
        |         150 | 106.2   |               0.055 |                  9.4656 |              6.4929 |     73.7137 |
        |         200 | 105.358 |               0.055 |                  7.8784 |              5.6742 |     56.5784 |
        |         300 | 104.204 |               0.055 |                  5.8781 |              4.5462 |     35.949  |
        |         400 | 103.462 |               0.055 |                  4.7125 |              3.8195 |     24.8598 |
        """
        if price is not None and yield_to_maturity is not None:
            raise InvalidArgumentError(
                "Give either the price or the yield_to_maturity, not both."
            )
        if price is None and yield_to_maturity is None:
            price = 100
        self._check_loan_terms(price=price, years=years)
        if psa_speeds is None:
            psa_speeds = [0, 50, 100, 150, 200, 300, 400]
        elif not isinstance(psa_speeds, list | tuple):
            psa_speeds = [psa_speeds]

        rate = self._get_mortgage_rate(date)
        if rate is None:
            return pd.DataFrame()
        terms = self._get_pass_through_terms(rate, fees, years)

        measures = pd.DataFrame(
            {
                speed: mortgage_model.get_pass_through_measures(
                    mortgage_model.get_pass_through_cash_flows(
                        100, psa_speed=speed, **terms
                    ),
                    price=price,
                    yield_to_maturity=yield_to_maturity,
                    payment_delay=payment_delay,
                )
                for speed in psa_speeds
            }
        ).T.drop(columns=["Accrued Interest", "Dirty Price"])
        measures.index.name = "PSA Speed"
        measures.insert(0, "Mortgage Rate", terms["mortgage_rate"])
        measures.insert(1, "Pass-Through Rate", terms["pass_through_rate"])

        return apply_rounding(
            measures, rounding if rounding is not None else self._rounding
        )
