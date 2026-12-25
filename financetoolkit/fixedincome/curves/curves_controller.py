"""Yield Curves Module"""

__docformat__ = "google"

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

from financetoolkit import helpers
from financetoolkit.economics.helpers import (
    buffered_start_date,
    resample_to_period,
    validate_period,
)
from financetoolkit.economics.sources import (
    boe_model,
    ecb_model as economics_ecb_model,
    frb_model,
    nyfed_model,
    oecd_model,
    treasury_model,
)
from financetoolkit.fixedincome import helpers as fixedincome_helpers
from financetoolkit.fixedincome.bonds import bond_model
from financetoolkit.fixedincome.curves import (
    curve_model,
    interpolation_model,
    smith_wilson_model,
    yieldcurve_model,
)
from financetoolkit.fixedincome.helpers import maturity_key, parse_maturities
from financetoolkit.fixedincome.sources import eiopa_model, fmp_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding, finalize_dataset
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = logger_model.get_logger()


def _maturity_in_months(label: str) -> float:
    """
    Converts a maturity label such as "3M" or "10Y" into months, for sorting a curve.

    Args:
        label (str): The maturity label.

    Returns:
        float: The maturity in months.
    """
    return float(label[:-1]) * (12 if label.endswith("Y") else 1)


# The Euro Area and German curves are estimated as zero-coupon curves; the others are par
# yields of coupon bonds, paying twice a year except in Sweden and Norway.
ZERO_COUPON_CURVES = ("Euro Area", "Germany")

COUPON_FREQUENCIES = {"Sweden": 1, "Norway": 1}

# How the countries quote their bill yields (up to a year), see curve_model.bill_yields_to_annual:
# the US Treasury's bond-equivalent yields (simple interest up to half a year), simple interest
# on ACT/365 for Government of Canada bills and on ACT/360 for Swedish statsskuldväxlar (the
# Swedish money market calculation principles of April 2001). The other countries' yields are
# compounded with the coupon frequency.
BILL_CONVENTIONS = {
    "United States": "bond-equivalent",
    "Canada": "act/365",
    "Sweden": "act/360",
}

# The share of the dates a maturity must cover to be part of a principal component analysis.
CURVE_COVERAGE = 0.9


@filter_shown_columns
@track_sources
class CurvesFixedIncome:
    """
    Yield curves: government bond yields and curves, Treasury rates, forward rates, par yields, spreads, breakeven inflation, zero-coupon curves, Nelson-Siegel-Svensson fits, carry and roll-down, principal components, the term premium, the Bank of England curves and the EIOPA risk-free rates.
    """

    def _latest_zero_curve(
        self, country: str, date: str | None = None, coupon_grid: bool = True
    ) -> pd.Series:
        """
        The zero-coupon curve of a country on a day, see `_zero_curve`.

        Args:
            country (str): The country, see the zero coupon curve.
            date (str | None): The day (YYYY-MM-DD), or the last day before it with a curve.
                Defaults to None, the end date.
            coupon_grid (bool): Whether to return the zero rate of every coupon date, or only
                those of the quoted maturities (the points key rate durations shock).
                Defaults to True.

        Returns:
            pd.Series: The annually compounded zero-coupon rates by maturity in years.
        """
        return self._zero_curve(
            self._latest_yield_curve(country, date), country, coupon_grid
        )

    @staticmethod
    def _zero_curve(
        par_curve: pd.Series, country: str, coupon_grid: bool = True
    ) -> pd.Series:
        """
        The zero-coupon curve of one day of a country's yield curve, bootstrapped from its
        par yields as the zero coupon curve does, with the zero rate of every coupon date
        rather than only those of the quoted maturities. Interpolating between the quoted
        maturities alone would misprice par bonds at long maturities (a 20-year par bond at
        about 99.95), as the bootstrap interpolates the par yields, not the zero rates.

        Args:
            par_curve (pd.Series): The yields as decimals by maturity label.
            country (str): The country, which sets the coupon frequency and the quote
                convention of the bills.
            coupon_grid (bool): Whether to return the zero rate of every coupon date, or only
                those of the quoted maturities (the points key rate durations shock).
                Defaults to True.

        Returns:
            pd.Series: The annually compounded zero-coupon rates by maturity in years.
        """
        par_curve = par_curve.dropna()

        if country in ZERO_COUPON_CURVES:
            zero_curve = CurvesFixedIncome._to_zero_coupon(
                par_curve.to_frame().T, country
            ).iloc[0]
            return pd.Series(
                zero_curve.to_numpy(dtype=float),
                index=[maturity_key(label) for label in zero_curve.index],
            )

        maturities = np.array(
            [curve_model.maturity_in_years(label) for label in par_curve.index]
        )
        if par_curve.empty or maturities.min() > 1:
            raise ValueError(
                f"The {country} yield curve has no maturity of a year or less to bootstrap "
                "zero-coupon rates from."
            )
        bootstrap = curve_model.bootstrap_zero_rates(
            maturities,
            par_curve.to_numpy(dtype=float),
            COUPON_FREQUENCIES.get(country, 2),
            BILL_CONVENTIONS.get(country),
            return_grid=coupon_grid,
        )
        if not coupon_grid:
            return pd.Series(
                bootstrap, index=[maturity_key(label) for label in par_curve.index]
            )

        years, zero_rates = bootstrap
        return pd.Series(zero_rates, index=years)

    @staticmethod
    def _curve_nodes(
        par_curve: pd.Series, country: str, interpolation: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The maturities and continuously compounded zero rates of one day of a country's
        yield curve, bootstrapped with an interpolation, see
        `interpolation_model.bootstrap_zero_curve`. The Euro Area and German curves are
        zero-coupon curves already, published continuously compounded.

        Args:
            par_curve (pd.Series): The yields as decimals by maturity label.
            country (str): The country, which sets the coupon frequency and the quote
                convention of the bills.
            interpolation (str): One of interpolation_model.INTERPOLATIONS.

        Returns:
            tuple[np.ndarray, np.ndarray]: The maturities in years and their zero rates.
        """
        par_curve = par_curve.dropna()
        maturities = np.array(
            [curve_model.maturity_in_years(label) for label in par_curve.index]
        )
        if country in ZERO_COUPON_CURVES:
            return maturities, par_curve.to_numpy(dtype=float)
        if par_curve.empty or maturities.min() > 1:
            raise ValueError(
                f"The {country} yield curve has no maturity of a year or less to bootstrap "
                "zero-coupon rates from."
            )
        return interpolation_model.bootstrap_zero_curve(
            maturities,
            par_curve.to_numpy(dtype=float),
            COUPON_FREQUENCIES.get(country, 2),
            BILL_CONVENTIONS.get(country),
            interpolation,
        )

    @handle_errors
    def get_forward_rate(
        self,
        near_maturity: float | str | list | None = None,
        far_maturity: float | str | list | None = None,
        country: str = "United States",
        date: str | None = None,
        interpolation: str = "linear_par",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the implied forward rates between pairs of maturities of a country's
        zero-coupon (spot) yield curve on a day: the interest rate, implied by that day's curve,
        for a loan that starts at a future date.

        A forward rate is the interest rate, implied by today's zero-coupon curve, for a loan that starts at a future
        date and ends at a later one. Borrowing for the long maturity, or for the near maturity and then again at the
        forward rate, must cost the same. The forward rate follows from this no-arbitrage pricing rather than being a
        forecast of future rates, and it contains a term premium. It answers what rate can be locked in today for a
        future period, the rate behind forward rate agreements, rate futures and the pricing of floating-rate cash
        flows.

        The formula for the forward rate is as follows:

        - Forward Rate = ((1 + r_2)^t_2 / (1 + r_1)^t_1)^(1 / (t_2 - t_1)) - 1

        Where $$r_1$$ is the zero-coupon rate at the near maturity $$t_1$$ and $$r_2$$ the zero-coupon rate at the far
        maturity $$t_2$$, in years, both read from the country's curve on the date with the chosen interpolation. The
        zero-coupon curve is bootstrapped from the country's government bond par yields and annually compounded, so the
        forward rate is annually compounded as well, as a decimal. The table holds every pair of a near maturity (rows, 1
        to 5 years by default) and a later far maturity (columns, 5 to 10 years by default).

        When the curve rises, the forward rates lie above the spot rates, and when it falls, below them: a 5-year rate 5
        years ahead well above today's 5-year rate means the curve prices in higher rates or a sizeable term premium.
        Forwards far ahead, such as the 5-year rate 5 years ahead, look past the near-term path of policy and so are
        read as a gauge of long-run rate and inflation expectations. Fama (1984) finds that forward rates do carry
        information about future spot rates, but that they also contain term premiums that vary over time, so a forward
        rate is a biased forecast.

        Forward rates amplify the shape of the curve and its errors: small kinks in the zero-coupon rates become large
        swings in the forwards between them, so the interpolation matters, and a linear interpolation of zero rates
        gives forwards that jump at every node. Par yields are available for few maturities in some countries, so long
        forwards rest on few points. The forwards of government curves include the convenience of government bonds and
        differ from those of swap curves. The instantaneous forward curve, the par yield, the zero-coupon curve and the
        term premium of the same module, and the forward rate agreement of the swaps module, build on the same curves.

        For more information, see the following sources:

        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 4.
        - Fama, E.F. (1984). "The Information in the Term Structure." Journal of Financial Economics, 13(4), 509-528.
          https://doi.org/10.1016/0304-405X(84)90013-8

        Also known as: implied forward rate, forward-forward rate.

        Referenced against:
        - QuantLib, YieldTermStructure.forwardRate: https://www.quantlib.org/reference/class_quant_lib_1_1_yield_term_structure.html

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - European Central Bank, Euro area yield curve, spot rates of all central government bonds
          (YC/B.U2.EUR.4F.G_N_C.SV_C_YM, SR_3M to SR_30Y):
          https://data.ecb.europa.eu/data/datasets/YC
        - Deutsche Bundesbank, Term structure of interest rates on listed Federal securities
          (BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604, R01XX to R30XX):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - Bank of England, 5, 10 and 20 year nominal par yields (IUDSNPY, IUDMNPY, IUDLNPY):
          https://www.bankofengland.co.uk/boeapps/database/
        - Japan Ministry of Finance, Interest Rate of Japanese Government Bonds (jgbcme):
          https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/
        - Bank of Canada, Treasury bill and benchmark bond yields (V80691342 to V80691346, BD.CDN.2YR.DQ.YLD to
          BD.CDN.LONG.DQ.YLD):
          https://www.bankofcanada.ca/rates/interest-rates/canadian-bonds/
        - Sveriges Riksbank, Swedish treasury bills and government bonds (SETB1MBENCHC to SETB12MBENCH, SEGVB2YC to
          SEGVB10YC):
          https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/
        - Norges Bank, Generic government bond yields (GOVT_GENERIC_RATES):
          https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B..GBON.
        - Reserve Bank of Australia, Capital Market Yields - Government Bonds (F2, FCMYGBAG2D to FCMYGBAG10D):
          https://www.rba.gov.au/statistics/tables/csv/f2-data.csv

        Args:
            near_maturity (float | str | list | None, optional): The nearer maturity (or
                maturities), in years or as labels such as '6M'. Defaults to None, 1 to 5 years.
            far_maturity (float | str | list | None, optional): The further maturity (or
                maturities), in years or as labels such as '10Y'. Defaults to None, 5 to 10 years.
                A forward rate with a maturity beyond the shortest or longest the curve quotes that
                day is NaN, with a warning.
            country (str, optional): The country, see the zero coupon curve. Defaults to
                "United States".
            date (str | None, optional): The day of the curve (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.
            interpolation (str, optional): How the zero-coupon curve is read between its maturities, see
                the zero coupon curve. Options are: "linear_par" (linear annually compounded zero rates on every
                coupon date), "linear_zero" (linear zero rates), "log_linear" (linear log discount factors),
                "natural_cubic" (a natural cubic spline), "monotone_cubic" (a monotone cubic spline), "monotone_convex"
                (Hagan and West's monotone convex method). Defaults to "linear_par".
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The forward rate (decimal, annually compounded) for each combination
            of near (rows) and far maturity (columns). Combinations where the far maturity is
            not greater than the near maturity are NaN.

        Notes:
        - The curve is the zero coupon curve. By default (linear par interpolation) it holds
          the zero rate of every coupon date the bootstrap solves for, not only those of the quoted maturities, and is
          linear between them; another interpolation bootstraps the curve with that interpolation.
        - For a curve of your own, use `yieldcurve_model.get_forward_rate`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_forward_rate(
            near_maturity=[1, 2, 5], far_maturity=[5, 10, 30], date="2026-11-05"
        )
        ```

        Which returns:

        |   Near Maturity |        5 |     10 |     30 |
        |----------------:|---------:|-------:|-------:|
        |               1 |   0.0473 | 0.0501 | 0.0548 |
        |               2 |   0.0474 | 0.0505 | 0.0551 |
        |               5 |          | 0.0524 | 0.056  |
        """
        par_curve = self._latest_yield_curve(country, date)
        maturities, zero_rates = self._curve_nodes(par_curve, country, interpolation)
        near = parse_maturities(near_maturity, range(1, 6))
        far = parse_maturities(far_maturity, range(5, 11))
        if not any(far_years > near_years for near_years in near for far_years in far):
            raise InvalidArgumentError(
                f"A forward rate runs from the near to a later far maturity, while far_maturity "
                f"({', '.join(f'{years:g}' for years in far)}) is nowhere above near_maturity "
                f"({', '.join(f'{years:g}' for years in near)}). Please pass a far_maturity above "
                "the near_maturity."
            )

        def zero_rate(maturity: float) -> float:
            discount = interpolation_model.get_discount_factors(
                maturities, zero_rates, maturity, interpolation
            )[0]
            return float(discount ** (-1 / maturity) - 1) if maturity > 0 else 0.0

        forward_rates = pd.DataFrame(
            {
                far_years: {
                    near_years: (
                        yieldcurve_model.get_forward_rate(
                            near_rate=zero_rate(near_years),
                            far_rate=zero_rate(far_years),
                            near_maturity=near_years,
                            far_maturity=far_years,
                        )
                        if far_years > near_years
                        else np.nan
                    )
                    for near_years in near
                }
                for far_years in far
            }
        )
        on_curve = dict(
            zip(
                near + far,
                fixedincome_helpers.maturities_on_curve(par_curve, near + far, country),
                strict=True,
            )
        )
        forward_rates = forward_rates.where(
            np.outer(
                [on_curve[years] for years in forward_rates.index],
                [on_curve[years] for years in forward_rates.columns],
            )
        )
        forward_rates.index.name = "Near Maturity"
        forward_rates.columns.name = "Far Maturity"

        return apply_rounding(
            forward_rates, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_par_yield(
        self,
        years_to_maturity: float | str | list | None = None,
        country: str = "United States",
        date: str | None = None,
        interpolation: str = "linear_par",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the par yields of any maturity from a country's zero-coupon (spot) yield
        curve on a day: the coupon rate a newly issued bond of each maturity needs so that,
        discounted with the spot curve, its price equals par.

        A par yield is the coupon rate a newly issued bond of a given maturity needs so that,
        discounted with the zero-coupon (spot) curve, its price equals par. The government bond
        yield curve quotes par yields at its own maturities only. From the zero-coupon rates of every
        coupon date the bootstrap solves for follows the par yield of any maturity in between (such as
        4 or 15 years): a maturity on a coupon date reprices the par yield the bootstrap assumed there,
        and a maturity between coupon dates is interpolated on the zero-coupon rates.

        The formula for the par yield is as follows, over the remaining coupons $$i = 1$$ to n:

        - DF(t) = 1 / (1 + Spot Rate(t / Frequency) / Frequency)^t
        - Par Yield = Frequency * (1 - DF(t_n)) / (sum(i=1..n, DF(t_i)) - a)

        Where DF(t) is the discount factor of a cash flow after t coupon periods, Spot Rate(τ) is the zero-coupon rate
        at τ years, restated from annual compounding to the country's coupon frequency (twice a year, once for Sweden
        and Norway) and interpolated linearly between the bills and the coupon dates of the bootstrap (or read with
        another interpolation), a is the elapsed fraction of the current coupon period (0 on a coupon date) and
        $$t_i = i - a$$ is the time of the i-th coupon in periods.

        The par yield is a nominal annual coupon rate paid at the coupon frequency, like the government bond yield
        curve.

        Read the par yield as a coupon rate, not as a return on the bond: on an upward sloping spot curve it lies below
        the spot rate of the same maturity, because it averages the lower rates that come before, and above it on a
        falling curve. A par yield between two quoted maturities is interpolated from the bootstrap, so compare it with
        the quoted neighbours before reading it as a traded rate.

        Also known as: par rate, par coupon rate.

        For more information, see the following books:

        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 4.

        Referenced against:
        - QuantLib, Bond.cleanPrice: https://www.quantlib.org/reference/class_quant_lib_1_1_bond.html
        - QuantLib, BondFunctions.atmRate: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - European Central Bank, Euro area yield curve, spot rates of all central government bonds
          (YC/B.U2.EUR.4F.G_N_C.SV_C_YM, SR_3M to SR_30Y):
          https://data.ecb.europa.eu/data/datasets/YC
        - Deutsche Bundesbank, Term structure of interest rates on listed Federal securities
          (BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604, R01XX to R30XX):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - Bank of England, 5, 10 and 20 year nominal par yields (IUDSNPY, IUDMNPY, IUDLNPY):
          https://www.bankofengland.co.uk/boeapps/database/
        - Japan Ministry of Finance, Interest Rate of Japanese Government Bonds (jgbcme):
          https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/
        - Bank of Canada, Treasury bill and benchmark bond yields (V80691342 to V80691346, BD.CDN.2YR.DQ.YLD to
          BD.CDN.LONG.DQ.YLD):
          https://www.bankofcanada.ca/rates/interest-rates/canadian-bonds/
        - Sveriges Riksbank, Swedish treasury bills and government bonds (SETB1MBENCHC to SETB12MBENCH, SEGVB2YC to
          SEGVB10YC):
          https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/
        - Norges Bank, Generic government bond yields (GOVT_GENERIC_RATES):
          https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B..GBON.
        - Reserve Bank of Australia, Capital Market Yields - Government Bonds (F2, FCMYGBAG2D to FCMYGBAG10D):
          https://www.rba.gov.au/statistics/tables/csv/f2-data.csv

        Args:
            years_to_maturity (float | str | list | None, optional): The maturities, in years
                or as labels such as '15Y'. Defaults to None, 1 to 30 years. A maturity beyond
                the shortest or longest the curve quotes that day is NaN, with a warning.
            country (str, optional): The country, see the zero coupon curve. Defaults to
                "United States".
            date (str | None, optional): The day of the curve (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.
            interpolation (str, optional): How the zero-coupon curve is read between its maturities, see
                the zero coupon curve. Options are: "linear_par" (linear annually compounded zero rates on every
                coupon date), "linear_zero" (linear zero rates), "log_linear" (linear log discount factors),
                "natural_cubic" (a natural cubic spline), "monotone_cubic" (a monotone cubic spline), "monotone_convex"
                (Hagan and West's monotone convex method). Defaults to "linear_par".
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The par yield (decimal) by maturity in years.

        Notes:
        - The zero-coupon curve is calculated as in the zero coupon curve. With an interpolation other than linear par the
          zero-coupon curve is bootstrapped with that interpolation, so every quoted par yield reprices exactly and
          the maturities in between follow the interpolation.
        - For a curve of your own, use `yieldcurve_model.get_par_yield`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_par_yield(years_to_maturity=[1, 4, 8, 15, 25], date="2026-11-05")
        ```

        Which returns:

        |   Years to Maturity |   Par Yield |
        |--------------------:|------------:|
        |                   1 |      0.0428 |
        |                   4 |      0.0456 |
        |                   8 |      0.0475 |
        |                  15 |      0.0505 |
        |                  25 |      0.0526 |
        """
        frequency = COUPON_FREQUENCIES.get(country, 2)
        par_curve = self._latest_yield_curve(country, date)
        maturities, zero_rates = self._curve_nodes(par_curve, country, interpolation)

        par_yields = pd.Series(
            {
                years: yieldcurve_model.get_par_yield(
                    spot_rates=interpolation_model.get_coupon_spot_rates(
                        maturities, zero_rates, years, frequency, interpolation
                    ),
                    years_to_maturity=years,
                    frequency=frequency,
                )
                for years in parse_maturities(years_to_maturity, range(1, 31))
            },
            name="Par Yield",
            dtype=float,
        )
        par_yields = par_yields.where(
            fixedincome_helpers.maturities_on_curve(
                par_curve, list(par_yields.index), country
            )
        )
        par_yields.index.name = "Years to Maturity"

        return apply_rounding(
            par_yields, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_instantaneous_forward_curve(
        self,
        maturities: float | str | list | None = None,
        country: str = "United States",
        date: str | None = None,
        interpolation: str = "monotone_convex",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the instantaneous forward curve of a country's zero-coupon curve on a day:
        at every maturity t, the rate the curve implies for borrowing over an infinitesimal
        period starting at t.

        The instantaneous forward rate is, at every maturity t, the rate the zero-coupon curve implies
        for borrowing over an infinitesimal period starting at t. Where a zero rate averages the
        forward rates up to its maturity, the instantaneous forward shows each part of the curve on its
        own, and it is the curve the Heath-Jarrow-Morton and Hull-White models start from.

        The formula for the instantaneous forward rate is as follows:

        - f(t) = -P_d(t) / P(t)
        - f(t) = r(t) + t * r_d(t)
        - r(t) = Integral(0, t, f(s)) / t

        Where $$P_d(t)$$ and $$r_d(t)$$ are the derivatives of $$P(t)$$ and $$r(t)$$ in t, Integral(0, t, $$f(s)$$) the
        integral of $$f(s)$$ over s from 0 to t, $$P(t)$$ is the discount factor and $$r(t)$$ the continuously compounded
        zero rate of maturity t, read from the zero-coupon curve (bootstrapped from the par yields) with the
        interpolation. The instantaneous forward rate is continuously compounded, as it is defined.

        As the forward rate is the slope of r(t) t, it shows every kink of the interpolation: it jumps at every
        maturity of the linear zero and linear par interpolations and is flat between those of the log-linear one.
        Hagan and West's (2006) monotone convex method gives a continuous forward curve that keeps the discrete
        forwards between the maturities and does not oscillate.

        For more information, see the following papers:

        - Hagan, P.S. and West, G. (2006). "Interpolation Methods for Curve Construction."
          Applied Mathematical Finance, 13(2), 89-129.
        - Hagan, P.S. and West, G. (2008). "Methods for Constructing a Yield Curve." Wilmott
          Magazine, May, 70-81.
        - Heath, D., Jarrow, R. and Morton, A. (1992). "Bond Pricing and the Term Structure of
          Interest Rates: A New Methodology for Contingent Claims Valuation." Econometrica, 60(1),
          77-105.
        - Hull, J. and White, A. (1990). "Pricing Interest-Rate-Derivative Securities." The
          Review of Financial Studies, 3(4), 573-592.

        Referenced against:
        - QuantLib, ZeroCurve (linear_zero): https://www.quantlib.org/reference/class_quant_lib_1_1_interpolated_zero_curve.html
        - QuantLib, DiscountCurve (log_linear): https://www.quantlib.org/reference/class_quant_lib_1_1_interpolated_discount_curve.html
        - QuantLib, NaturalCubicZeroCurve (natural_cubic): https://www.quantlib.org/reference/class_quant_lib_1_1_interpolated_zero_curve.html
        - QuantLib, MonotonicCubicZeroCurve (monotone_cubic): https://www.quantlib.org/reference/class_quant_lib_1_1_interpolated_zero_curve.html
        - QuantLib, PiecewiseYieldCurve with ConvexMonotone (monotone_convex): https://www.quantlib.org/reference/class_quant_lib_1_1_convex_monotone.html

        Also known as: instantaneous forward rate curve, short forward curve.

        Args:
            maturities (float | str | list | None, optional): The maturities, in years or as
                labels such as '6M' (a list or a comma-separated string). Defaults to None,
                3 and 6 months and 1 to 30 years. A maturity beyond the shortest or longest
                the curve quotes that day is NaN, with a warning.
            country (str, optional): The country, see the zero coupon curve. Defaults to
                "United States".
            date (str | None, optional): The day of the curve (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.
            interpolation (str, optional): How the zero-coupon curve is read between its maturities, see
                the zero coupon curve. Options are: "linear_par" (linear annually compounded zero rates on every
                coupon date), "linear_zero" (linear zero rates), "log_linear" (linear log discount factors),
                "natural_cubic" (a natural cubic spline), "monotone_cubic" (a monotone cubic spline), "monotone_convex"
                (Hagan and West's monotone convex method). Defaults to "monotone_convex".
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Instantaneous Forward Rate (continuously compounded) and the Zero
            Rate (annually compounded, as the zero coupon curve) by maturity in years.

        Notes:
        - The zero-coupon curve is calculated as in the zero coupon curve.
        - The default interpolation is the monotone convex method, for its continuous forward curve (the other curve
          methods default to linear par, the curve of the zero coupon curve).
        - At a maturity of the curve itself the forward is that of the interval that starts there; beyond the last
          maturity the zero rate, and so the forward, is held at the last zero rate.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_instantaneous_forward_curve(maturities=[0.5, 1, 2, 5, 10, 20, 30], date="2026-11-05")
        ```

        Which returns:

        |   Maturity |   Instantaneous Forward Rate |   Zero Rate |
        |-----------:|-----------------------------:|------------:|
        |        0.5 |                       0.0421 |      0.0423 |
        |        1   |                       0.0441 |      0.0433 |
        |        2   |                       0.0461 |      0.0451 |
        |        5   |                       0.048  |      0.0465 |
        |       10   |                       0.0536 |      0.0494 |
        |       20   |                       0.0549 |      0.0552 |
        |       30   |                       0.0485 |      0.0541 |
        """
        par_curve = self._latest_yield_curve(country, date)
        nodes = self._curve_nodes(par_curve, country, interpolation)
        years = np.array(
            parse_maturities(maturities, [0.25, 0.5, *range(1, 31)]), dtype=float
        )

        forwards = interpolation_model.get_instantaneous_forward_rates(
            *nodes, years, interpolation
        )
        discount = interpolation_model.get_discount_factors(
            *nodes, years, interpolation
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            annual = np.where(years > 0, discount ** (-1 / years) - 1, np.nan)

        curve = pd.DataFrame(
            {"Instantaneous Forward Rate": forwards, "Zero Rate": annual},
            index=pd.Index([maturity_key(value) for value in years], name="Maturity"),
        )
        curve.loc[
            ~fixedincome_helpers.maturities_on_curve(par_curve, list(years), country)
        ] = np.nan

        return apply_rounding(
            curve, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_smith_wilson_curve(
        self,
        maturities: float | str | list | None = None,
        country: str = "United States",
        date: str | None = None,
        ultimate_forward_rate: float = 0.033,
        convergence_speed: float | None = None,
        last_liquid_point: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Extend a country's government bond yield curve to any maturity with the
        Smith-Wilson method (Smith and Wilson, 2001): the risk-free curve that prices every
        bill and par bond of the curve exactly and, beyond its last liquid point, converges
        to an ultimate forward rate (UFR), as EIOPA builds the Solvency II risk-free rate
        term structures.

        The Smith-Wilson method (Smith and Wilson, 2001) extends a yield curve to any maturity. It
        builds the risk-free curve that prices every bill and par bond of the curve exactly and,
        beyond its last liquid point, converges to an ultimate forward rate (UFR). EIOPA builds the
        Solvency II risk-free rate term structures this way, since the liabilities insurers and
        pension funds discount with such a curve can run beyond the maturities of a liquid market.

        The formula for the Smith-Wilson curve is as follows:

        - P(t) = exp(-omega * t) + sum(j=1..N, zeta_j * W(t, u_j))
        - W(t, u) = exp(-omega * (t + u)) * (alpha * min(t, u) - 0.5 * exp(-alpha * max(t, u)) *
          (exp(alpha * min(t, u)) - exp(-alpha * min(t, u))))
        - zeta = C' * (C * W * C')^(-1) * (m - C * mu)
        - omega = ln(1 + UFR)

        Where $$zeta$$ is the vector of the N coefficients $$zeta_j$$, W the matrix of $$W(u_j, u_k)$$, $$mu$$ the vector
        of the discount factors $$exp(-omega * u_j)$$ at the ultimate forward rate, $$C'$$ the transpose of C, $$alpha$$
        the convergence speed, $$u_j$$ are the cash flow times of the instruments, C their cash flows and m their prices.
        The instruments are the curve's quotes of the day up to the last liquid point: the bills (a year or less) as
        zero-coupon bonds whose price follows from their yield in the country's quote convention, and the longer
        maturities as par bonds paying their par yield in coupons twice a year (once for Sweden and Norway) at a price of
        par. The Euro Area and German curves are zero-coupon curves, so every maturity is a zero-coupon bond.

        The convergence speed α, EIOPA's alpha, sets how fast the forward rate converges to the UFR. EIOPA sets it
        as the smallest alpha of at least 0.05 for which the instantaneous forward rate at the convergence point lies
        within a basis point of ω, with the convergence point at the later of 60 years and the last liquid point plus
        40 years.

        The zero rates are annually compounded, as EIOPA publishes them, and the instantaneous forward rate is
        continuously compounded, so it converges to $$ln(1 + UFR)$$.

        Read the rates beyond the last liquid point as a convention set by the ultimate forward rate, not as market
        prices: past that point the curve drifts towards the UFR, so a long-maturity rate mostly reflects the assumed
        UFR and the speed of convergence. Inside the liquid maturities the curve reprices the quoted instruments
        exactly, so a gap to a quote there points to the inputs rather than to the method.

        For more information, see the following sources:

        - Smith, A. and Wilson, T. (2001). "Fitting Yield Curves with Long Term Constraints."
          Research Notes, Bacon and Woodrow.
        - EIOPA (2022). "Technical Documentation of the Methodology to Derive EIOPA's Risk-Free
          Interest Rate Term Structures." EIOPA-BoS-22/409.

        Referenced against:
        - rateslib, SmithWilsonCurve: https://rateslib.com/py/en/3.0.x/api/rateslib.curves.SmithWilsonCurve.html

        Also known as: Smith-Wilson extrapolation, Smith-Wilson method.

        Args:
            maturities (float | str | list | None, optional): The maturities, in years or as
                labels such as '50Y' (a list or a comma-separated string). Defaults to None,
                1, 2, 3, 5, 7, 10, 20, 30, 40, 50, 60, 80, 100 and 150 years.
            country (str, optional): The country, see the zero coupon curve. Defaults to
                "United States".
            date (str | None, optional): The day of the curve (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.
            ultimate_forward_rate (float, optional): The UFR, annually compounded (decimal);
                EIOPA publishes it every year per currency. Defaults to 0.033.
            convergence_speed (float | None, optional): The speed α of convergence to the UFR,
                EIOPA's alpha, above 0. Defaults to None, EIOPA's convergence criterion.
            last_liquid_point (float | None, optional): The longest maturity, in years, whose
                quote the curve keeps. Defaults to None, the longest maturity of the curve.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Zero Rate (annually compounded), the Discount Factor and the
            Instantaneous Forward Rate (continuously compounded) by maturity in years, and the
            Alpha of the curve.

        Notes:
        - By default alpha is set as EIOPA does (`smith_wilson_model.get_smith_wilson_alpha`). The zero rates are
          annually compounded as the zero coupon curve returns them.
        - EIOPA's October 2026 euro curve, its Smith-Wilson coefficients, $$alpha$$ (0.068369) and rates are reproduced
          from the same par swaps.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_smith_wilson_curve(date="2026-11-05")
        ```

        Which returns:

        |   Maturity |   Zero Rate |   Discount Factor |   Instantaneous Forward Rate |   Alpha |
        |-----------:|------------:|------------------:|-----------------------------:|--------:|
        |          1 |      0.0433 |            0.9585 |                       0.0444 |  0.1202 |
        |          2 |      0.0451 |            0.9155 |                       0.0466 |  0.1202 |
        |          3 |      0.0459 |            0.8741 |                       0.0459 |  0.1202 |
        |          5 |      0.0465 |            0.7966 |                       0.0479 |  0.1202 |
        |          7 |      0.0478 |            0.7213 |                       0.0506 |  0.1202 |
        |         10 |      0.0494 |            0.6172 |                       0.0543 |  0.1202 |
        |         20 |      0.0553 |            0.3407 |                       0.0579 |  0.1202 |
        |         30 |      0.0541 |            0.2061 |                       0.0436 |  0.1202 |
        |         40 |      0.0505 |            0.1393 |                       0.036  |  0.1202 |
        |         50 |      0.0474 |            0.0986 |                       0.0336 |  0.1202 |
        |         60 |      0.0451 |            0.0708 |                       0.0328 |  0.1202 |
        |         80 |      0.0421 |            0.0369 |                       0.0325 |  0.1202 |
        |        100 |      0.0403 |            0.0193 |                       0.0325 |  0.1202 |
        |        150 |      0.0379 |            0.0038 |                       0.0325 |  0.1202 |
        """
        par_curve = self._latest_yield_curve(country, date).dropna()
        quoted = np.array(
            [curve_model.maturity_in_years(label) for label in par_curve.index]
        )
        yields = par_curve.to_numpy(dtype=float)
        liquid = quoted <= (
            quoted.max()
            if last_liquid_point is None
            else float(last_liquid_point) + 1e-9
        )
        if not liquid.any():
            raise ValueError(
                f"The {country} yield curve quotes no maturity up to the last liquid point."
            )
        quoted, yields = quoted[liquid], yields[liquid]
        frequency = COUPON_FREQUENCIES.get(country, 2)

        if country in ZERO_COUPON_CURVES:
            instruments = [
                (np.array([years]), np.array([1.0]), np.exp(-rate * years))
                for years, rate in zip(quoted, yields, strict=True)
            ]
        else:
            bills = curve_model.bill_yields_to_annual(
                quoted, yields, frequency, BILL_CONVENTIONS.get(country)
            )
            instruments = []
            for years, par_yield, bill in zip(quoted, yields, bills, strict=True):
                if years <= 1 + 1e-9:
                    instruments.append(
                        (np.array([years]), np.array([1.0]), (1 + bill) ** -years)
                    )
                    continue
                times = bond_model.get_cash_flow_periods(years, frequency) / frequency
                flows = np.full(len(times), par_yield / frequency)
                flows[-1] += 1
                accrued = bond_model.get_accrued_fraction(years, frequency)
                instruments.append((times, flows, 1 + par_yield / frequency * accrued))

        cash_flow_times = np.unique(
            np.round(np.concatenate([times for times, _, _ in instruments]), 10)
        )
        cash_flows = np.zeros((len(instruments), len(cash_flow_times)))
        for row, (times, flows, _) in enumerate(instruments):
            cash_flows[row, np.searchsorted(cash_flow_times, np.round(times, 10))] = (
                flows
            )
        prices = np.array([price for _, _, price in instruments])

        if convergence_speed is None:
            convergence_speed = smith_wilson_model.get_smith_wilson_alpha(
                cash_flow_times,
                cash_flows,
                prices,
                ultimate_forward_rate,
                max(float(quoted.max()) + 40, 60.0),
            )
        years = np.array(
            parse_maturities(
                maturities, [1, 2, 3, 5, 7, 10, 20, 30, 40, 50, 60, 80, 100, 150]
            ),
            dtype=float,
        )
        curve = smith_wilson_model.get_smith_wilson_curve(
            cash_flow_times,
            cash_flows,
            prices,
            years,
            ultimate_forward_rate,
            convergence_speed,
        )
        curve.index = pd.Index(
            [maturity_key(value) for value in years], name="Maturity"
        )
        curve["Alpha"] = convergence_speed

        return apply_rounding(
            curve, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    @transform_result
    def get_yield_curve_spread(
        self,
        long_maturity: float | str | list | None = None,
        short_maturity: float | str | list | None = None,
        country: str = "United States",
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        middle_maturity: float | str | list | None = None,
        period: str | None = None,
        transform: str | list[str] | None = None,
    ):
        """
        Calculate the spreads between pairs of maturities of a country's government bond yield
        curve on a day: the slope of the curve, e.g. the 10-year minus 2-year and 10-year minus
        3-month Treasury spreads.

        A yield curve spread is the difference between the yields of a long and a short maturity of the
        government bond yield curve, a measure of its slope, such as the 10-year minus 2-year and
        10-year minus 3-month Treasury spreads. A positive spread indicates a "normal"
        upward-sloping curve, while a negative spread ("inversion") has historically been used as a
        leading indicator of an economic slowdown (Estrella and Hardouvelis, 1991).

        The formula for the yield curve spread is as follows:

        - Yield Curve Spread = Long-Term Yield - Short-Term Yield

        Where both yields are the par yields of the government bond yield curve, as the Treasury and
        FRED (T10Y2Y, T10Y3M) calculate the spreads, interpolated linearly for a maturity the curve
        does not quote. A maturity shorter than the shortest or longer than the longest the curve
        quotes that day has no yield, so its spreads are empty (with a warning) rather than taken
        from the nearest quoted maturity: the United Kingdom's curve starts at 5 years and has no
        2-year yield, and the Bank of Canada quotes its bills only on Wednesdays, so its daily
        "10Y-3M" is empty on the other days, while the weekly and monthly history take the last
        yield of each maturity in the week or month. They keep the source's quote convention: for
        the United States bond-equivalent yields, compounded twice a year beyond a year and simple
        interest for the bill maturities up to half a year, so a spread against a bill yield mixes
        the two conventions, as the published spreads do.

        A butterfly measures the curvature of the curve instead: twice how far the yield of a middle
        maturity (the body) lies above the average yield of a short and a long maturity (the wings),
        with the wings weighted equally as butterflies are quoted (2s5s10s). That average is the
        straight line through the wings only when the body lies midway between them, which 5 years
        does not in 2s5s10s:

        - Butterfly = 2 * Middle Yield - Short Yield - Long Yield

        A positive butterfly means the body yields more than the wings on average.

        Also known as: 10Y-2Y spread, 2s10s, 2y-10y spread, butterfly spread, fly, 2s5s10s.

        For more information, see the following sources:

        - Estrella, A. and Hardouvelis, G.A. (1991). "The Term Structure as a Predictor of Real Economic Activity." The
          Journal of Finance, 46(2), 555-576.
        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - European Central Bank, Euro area yield curve, spot rates of all central government bonds
          (YC/B.U2.EUR.4F.G_N_C.SV_C_YM, SR_3M to SR_30Y):
          https://data.ecb.europa.eu/data/datasets/YC
        - Deutsche Bundesbank, Term structure of interest rates on listed Federal securities
          (BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604, R01XX to R30XX):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - Bank of England, 5, 10 and 20 year nominal par yields (IUDSNPY, IUDMNPY, IUDLNPY):
          https://www.bankofengland.co.uk/boeapps/database/
        - Japan Ministry of Finance, Interest Rate of Japanese Government Bonds (jgbcme):
          https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/
        - Bank of Canada, Treasury bill and benchmark bond yields (V80691342 to V80691346, BD.CDN.2YR.DQ.YLD to
          BD.CDN.LONG.DQ.YLD):
          https://www.bankofcanada.ca/rates/interest-rates/canadian-bonds/
        - Sveriges Riksbank, Swedish treasury bills and government bonds (SETB1MBENCHC to SETB12MBENCH, SEGVB2YC to
          SEGVB10YC):
          https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/
        - Norges Bank, Generic government bond yields (GOVT_GENERIC_RATES):
          https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B..GBON.
        - Reserve Bank of Australia, Capital Market Yields - Government Bonds (F2, FCMYGBAG2D to FCMYGBAG10D):
          https://www.rba.gov.au/statistics/tables/csv/f2-data.csv

        Args:
            long_maturity (float | str | list | None, optional): The longer maturity (or
                maturities), in years or as labels such as '10Y'. Defaults to None, 5, 10 and
                30 years, or 10 years for a butterfly.
            short_maturity (float | str | list | None, optional): The shorter maturity (or
                maturities), in years or as labels such as '3M'. Defaults to None, 3 months
                and 2 years, or 2 years for a butterfly.
            country (str, optional): The country, see the government bond yield curve.
                Defaults to "United States".
            date (str | None, optional): The day of the curve (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.
            period (str | None, optional): The frequency of the history of the spreads: "daily",
                "weekly" or "monthly" (the curve at the end of each week or month). Defaults to
                None, which gives the spreads of the curve on `date` only.
            transform (str | list[str] | None, optional): Time series steps applied to the history
                in order, such as "sma:20", "diff" or "zscore:252"; only with `period`. Defaults to
                None.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            middle_maturity (float | str | list | None, optional): The middle maturity (or
                maturities) of a butterfly, in years or as labels such as '5Y'. Defaults to
                None, which calculates spreads.

        Returns:
            pd.DataFrame: The spread (decimal) for each combination of long (rows) and short
            maturity (columns), or with `middle_maturity` the butterfly (decimal) for each
            middle maturity (rows) and pair of wings (columns, short/long), NaN where the middle
            maturity does not lie between the wings.

        Notes:
        - The yields come from the government bond yield curve.
        - With period the spreads come per date between the start and end date instead, a column per pair
          ("10Y-2Y"), for the history of the slope; for yields of your own, use
          `yieldcurve_model.get_yield_curve_spread`.
        - With `middle_maturity` the butterflies are calculated instead of the spreads.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_yield_curve_spread(date="2026-11-05")
        ```

        Which returns:

        | Long Maturity   |     3M |     2Y |
        |:----------------|-------:|-------:|
        | 5Y              | 0.0042 | 0.0013 |
        | 10Y             | 0.0067 | 0.0038 |
        | 30Y             | 0.0108 | 0.0079 |
        """
        if period is not None:
            return self._yield_curve_spread_history(
                country,
                period,
                long_maturity,
                short_maturity,
                middle_maturity,
                rounding,
            )

        par_curve = self._latest_yield_curve(country, date)
        if middle_maturity is not None:
            requested = parse_maturities(short_maturity, [2]) + parse_maturities(
                middle_maturity, []
            )
            requested += parse_maturities(long_maturity, [10])
        else:
            requested = parse_maturities(long_maturity, [5, 10, 30])
            requested += parse_maturities(short_maturity, [0.25, 2])
        # The curve of the day as a history of one date, so it is read as the history is.
        curve = par_curve.to_frame().T.rename(columns=maturity_key)
        yields = fixedincome_helpers.leave_out_beyond_curve(
            yieldcurve_model.get_interpolated_yields(curve, sorted(set(requested))),
            sorted(set(requested)),
            curve,
            country,
        ).iloc[0]

        def par_yield(maturity: float) -> float:
            return float(yields[maturity])

        label = fixedincome_helpers.maturity_label
        if middle_maturity is not None:
            middles = parse_maturities(middle_maturity, [])
            wings = [
                (short_years, long_years)
                for short_years in parse_maturities(short_maturity, [2])
                for long_years in parse_maturities(long_maturity, [10])
            ]
            butterflies = pd.DataFrame(
                {
                    f"{label(short_years)}/{label(long_years)}": {
                        label(middle_years): (
                            yieldcurve_model.get_yield_curve_butterfly(
                                short_yield=par_yield(short_years),
                                middle_yield=par_yield(middle_years),
                                long_yield=par_yield(long_years),
                            )
                            if short_years < middle_years < long_years
                            else np.nan
                        )
                        for middle_years in middles
                    }
                    for short_years, long_years in wings
                }
            )
            butterflies.index.name = "Middle Maturity"
            butterflies.columns.name = "Wings"

            return apply_rounding(
                butterflies, rounding if rounding is not None else self._rounding
            )

        long = parse_maturities(long_maturity, [5, 10, 30])
        short = parse_maturities(short_maturity, [0.25, 2])
        spreads = pd.DataFrame(
            {
                fixedincome_helpers.maturity_label(short_years): {
                    fixedincome_helpers.maturity_label(
                        long_years
                    ): yieldcurve_model.get_yield_curve_spread(
                        long_yield=par_yield(long_years),
                        short_yield=par_yield(short_years),
                    )
                    for long_years in long
                }
                for short_years in short
            }
        )
        spreads.index.name = "Long Maturity"
        spreads.columns.name = "Short Maturity"

        return apply_rounding(
            spreads, rounding if rounding is not None else self._rounding
        )

    def _yield_curve_spread_history(
        self,
        country: str,
        period: str,
        long_maturity: float | str | list | None,
        short_maturity: float | str | list | None,
        middle_maturity: float | str | list | None,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        The yield curve spreads (or butterflies) of the yield curve spread per date, from the
        par yields of every date interpolated as on a single day.

        Args:
            country (str): The country, see the government bond yield curve.
            period (str): "daily", "weekly" or "monthly".
            long_maturity (float | str | list | None): The longer maturities.
            short_maturity (float | str | list | None): The shorter maturities.
            middle_maturity (float | str | list | None): The bodies of butterflies, or None.
            rounding (int | None): The number of decimals to round to.

        Returns:
            pd.DataFrame: The spreads by date (rows) and pair (columns), such as "10Y-2Y", or
            the butterflies by date and "short/middle/long".
        """
        curve = self._yield_curves(country, period)[country]
        curve = curve.rename(columns=maturity_key)
        label = fixedincome_helpers.maturity_label

        if middle_maturity is not None:
            triples = [
                (short_years, middle_years, long_years)
                for short_years in parse_maturities(short_maturity, [2])
                for middle_years in parse_maturities(middle_maturity, [])
                for long_years in parse_maturities(long_maturity, [10])
                if short_years < middle_years < long_years
            ]
            if not triples:
                raise InvalidArgumentError(
                    "A butterfly needs a middle maturity between the short and the long one, "
                    "such as short_maturity='2Y', middle_maturity='5Y', long_maturity='10Y'."
                )
            requested = sorted({years for triple in triples for years in triple})
            yields = fixedincome_helpers.leave_out_beyond_curve(
                yieldcurve_model.get_interpolated_yields(curve, requested),
                requested,
                curve,
                country,
            )
            history = pd.DataFrame(
                {
                    f"{label(short_years)}/{label(middle_years)}/{label(long_years)}": (
                        yieldcurve_model.get_yield_curve_butterfly(
                            short_yield=yields[short_years],
                            middle_yield=yields[middle_years],
                            long_yield=yields[long_years],
                        )
                    )
                    for short_years, middle_years, long_years in triples
                }
            )
        else:
            pairs = [
                (long_years, short_years)
                for long_years in parse_maturities(long_maturity, [5, 10, 30])
                for short_years in parse_maturities(short_maturity, [0.25, 2])
                if long_years > short_years
            ]
            requested = sorted({years for pair in pairs for years in pair})
            yields = fixedincome_helpers.leave_out_beyond_curve(
                yieldcurve_model.get_interpolated_yields(curve, requested),
                requested,
                curve,
                country,
            )
            history = pd.DataFrame(
                {
                    f"{label(long_years)}-{label(short_years)}": (
                        yieldcurve_model.get_yield_curve_spread(
                            long_yield=yields[long_years],
                            short_yield=yields[short_years],
                        )
                    )
                    for long_years, short_years in pairs
                }
            )

        return apply_rounding(
            history.dropna(how="all"),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_breakeven_inflation_rate(
        self,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the breakeven inflation rates of the US Treasury curve on a day: the nominal
        par yield minus the real (TIPS) par yield of the 5, 7, 10, 20 and 30-year maturities.

        The breakeven inflation rate is the rate of inflation that would make an investor indifferent
        between holding a nominal Treasury and a TIPS of the same maturity: the inflation compensation
        the market prices in, here for the 5, 7, 10, 20 and 30-year maturities
        of the US Treasury curve.

        The formula for the breakeven inflation rate is as follows:

        - Breakeven Inflation Rate = Nominal Yield - Real Yield

        Where both yields are the Treasury's par yield curve rates (nominal and real), quoted as
        bond-equivalent yields compounded twice a year, and the breakeven rate is their simple
        difference, as FRED publishes it as T5YIE and T10YIE, not $$(1 + Nominal) / (1 + Real) - 1$$.

        The breakeven rate is not the market's expected inflation alone: Gürkaynak, Sack and
        Wright (2010) show it also contains an inflation risk premium, which raises it, and a liquidity premium on
        inflation-linked bonds, which lowers it, so it rises and falls in market stress for
        reasons other than inflation expectations. The comparison is with CPI-U, the index TIPS
        pay on.

        Also known as: TIPS breakeven spread, inflation breakeven.

        For more information, see the following papers:

        - Gürkaynak, R.S., Sack, B. and Wright, J.H. (2010). "The TIPS Yield Curve and Inflation Compensation." American
          Economic Journal: Macroeconomics, 2(1), 70-92.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - U.S. Department of the Treasury, Daily Treasury Par Real Yield Curve Rates (par-real-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve

        Args:
            date (str | None, optional): The day (YYYY-MM-DD), or the last business day
                before it. Defaults to None, the end date.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Nominal Yield, Real Yield and Breakeven Inflation Rate (decimals)
            by maturity, with the date of the yields.

        Notes:
        - The daily history, with the 5-year, 5-year forward rate, is the inflation expectations in the Economics
          module; for yields of your own, use `yieldcurve_model.get_breakeven_inflation_rate`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_breakeven_inflation_rate(date="2026-11-05")
        ```

        Which returns:

        | Maturity   |   Nominal Yield |   Real Yield |   Breakeven Inflation Rate | Date       |
        |:-----------|----------------:|-------------:|---------------------------:|:-----------|
        | 5 Year     |          0.0459 |       0.0233 |                     0.0226 | 2026-11-05 |
        | 7 Year     |          0.047  |       0.0246 |                     0.0224 | 2026-11-05 |
        | 10 Year    |          0.0484 |       0.026  |                     0.0224 | 2026-11-05 |
        | 20 Year    |          0.0527 |       0.029  |                     0.0237 | 2026-11-05 |
        | 30 Year    |          0.0525 |       0.0305 |                     0.022  | 2026-11-05 |
        """
        end_date = date or self._end_date
        start_date = (
            datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=21)
        ).strftime("%Y-%m-%d")
        # The Treasury serves whole months, so the days after the date are cut off here.
        nominal = treasury_model.get_yield_curve("nominal", start_date, end_date).loc[
            : pd.Period(end_date, "D")
        ]
        real = treasury_model.get_yield_curve("real", start_date, end_date).loc[
            : pd.Period(end_date, "D")
        ]
        if nominal.empty or real.empty:
            raise ValueError(
                f"The Treasury has no nominal and real yield curve in the weeks before {end_date}."
            )
        day = nominal.index.intersection(real.index).max()

        rates = pd.DataFrame(
            {
                "Nominal Yield": {
                    maturity: nominal.loc[day].get(columns["nominal"], np.nan)
                    for maturity, columns in treasury_model.MATURITIES.items()
                },
                "Real Yield": {
                    maturity: real.loc[day].get(columns["real"], np.nan)
                    for maturity, columns in treasury_model.MATURITIES.items()
                },
            }
        )
        rates["Breakeven Inflation Rate"] = (
            yieldcurve_model.get_breakeven_inflation_rate(
                nominal_yield=rates["Nominal Yield"], real_yield=rates["Real Yield"]
            )
        )
        rates["Date"] = str(pd.Period(day, "D"))
        rates.index.name = "Maturity"

        return apply_rounding(
            rates, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_government_bond_yield(
        self,
        short_term: bool = False,
        period: str | None = None,
        growth: bool = False,
        lag: int = 1,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the government bond yield for a variety of countries over time from the OECD: what governments pay to
        borrow, by default the long-term (10-year) government bond yield or else the short-term (3-month) rate.

        Government bond yields are what governments pay to borrow. The OECD publishes them monthly for around forty
        countries, as a long-term rate, the yield of government bonds maturing in ten years, and a short-term rate,
        the 3-month money market rate.

        The long-term (10-year) government bond yield is the yield of government bonds with ten years to maturity, as
        priced in the market rather than the coupon at which they were issued. It is the bond yield as each market
        quotes it, compounded with the coupon frequency of the country's bonds. It holds the expected path of
        short-term rates over the decade, a term premium for lending that long and, for some governments, a premium
        for credit risk, and it sets the cost of long-term borrowing in the country.

        Read the 10-year yield as the market price of long borrowing: a rise means investors ask more to hold ten-year
        debt, which can come from higher expected short rates, a larger term premium or more credit risk, and this
        series does not separate them. Compare it with the 3-month rate of the same country, since a long rate above
        the short rate is the usual upward slope and a short rate above the long one is the inversion that the yield
        curve spread flags.

        The short-term (3-month) interest rate is the three-month interbank offered rate, such as EURIBOR for the euro
        area, a simple interest rate; where a country has no such rate, the OECD uses a three-month money market or
        Treasury bill rate. It follows the central bank's policy rate and the market's expectation of it.

        Read the 3-month rate as the cost of short money, which follows the policy rate and the market's expectation of
        it, so a move here mostly reflects a central bank decision or a change in the expected decisions, while the
        10-year yield moves for longer reasons. The rate is simple and not compounded, so it is not on the same basis
        as a bond yield compounded at its coupon frequency; put the two on one basis before subtracting one from the
        other.

        For more information, see the following sources:

        - OECD, Long-term interest rates: https://data.oecd.org/interest/long-term-interest-rates.htm
        - OECD, Short-term interest rates: https://data.oecd.org/interest/short-term-interest-rates.htm

        Also known as: treasury yield, bond yield by maturity.

        Data source:
        - OECD, Long-term interest rates (DSD_STES@DF_FINMARK, IRLT):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES
        - OECD, Short-term interest rates, 3-month interbank rate (DSD_STES@DF_FINMARK, IR3TIB):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            short_term (bool, optional): Whether to return the short-term interest rate. Defaults to False.
                This means that the long-term interest rate will be returned.
            period (str | None, optional): The frequency of the data. Options are: "monthly", "quarterly",
                "yearly", None (the monthly data, or the quarterly data when the class was created
                with quarterly data). Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the long-term (10-year) government bond yield, or the
                short-term (3-month) interest rate.

        Notes:
        - Both rates are generally averages of daily rates, measured as a percentage.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2023-05-01', end_date='2023-12-31')

        long_term_interest_rate = fixedincome.get_government_bond_yield(short_term=False, period='monthly')

        long_term_interest_rate.loc[:, ['Japan', 'United States', 'Germany']]
        ```

        Which returns:

        |         |   Japan |   United States |   Germany |
        |:--------|--------:|----------------:|----------:|
        | 2023-05 |  0.0043 |          0.0357 |    0.0234 |
        | 2023-06 |  0.004  |          0.0375 |    0.0238 |
        | 2023-07 |  0.0059 |          0.039  |    0.0246 |
        | 2023-08 |  0.0064 |          0.0417 |    0.0255 |
        | 2023-09 |  0.0076 |          0.0438 |    0.0266 |
        | 2023-10 |  0.0095 |          0.048  |    0.0282 |
        | 2023-11 |  0.0066 |          0.045  |    0.026  |
        | 2023-12 |  0.0062 |          0.0402 |    0.021  |
        """
        period = (
            period
            if period is not None
            else "quarterly" if self._quarterly else "monthly"
        )

        if short_term:
            government_bond_yield = oecd_model.get_short_term_interest_rate(
                period=period,
            )
        else:
            government_bond_yield = oecd_model.get_long_term_interest_rate(
                period=period,
            )

        return finalize_dataset(
            dataset=government_bond_yield,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_government_bond_yield_curve(
        self,
        countries: list[str] | str | None = None,
        period: str = "daily",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the government bond yield curve of a variety of countries: the yield of
        every maturity a country's government borrows at, from treasury bills to bonds of 30
        years and more.

        The government bond yield curve is the yield of every maturity a country's government borrows at,
        from treasury bills to bonds of 30 years and more. It is the basis for discounting cash flows and
        pricing bonds, and its slope, measured by the yield curve spread, shows whether short rates lie above or
        below long rates.

        Every curve comes from the official source:

        - United States: the U.S. Department of the Treasury's par yield curve, 1 month to
          30 years, from 1990.
        - Euro Area: the yield curve the European Central Bank estimates from the bonds of
          all euro area central governments, 3 months to 30 years, from 2004, as zero-coupon
          (spot) rates of a Svensson model, continuously compounded.
        - Germany: the term structure the Deutsche Bundesbank estimates from listed federal
          securities, 1 to 30 years, as zero-coupon (spot) rates of a Svensson model,
          continuously compounded.
        - United Kingdom: the Bank of England's nominal par yields of gilts, 5, 10 and 20
          years.
        - Japan: the Ministry of Finance's Japanese government bond yields, 1 to 40 years,
          from 1974.
        - Canada: the Bank of Canada's treasury bill yields (1 month to 1 year, weekly) and
          benchmark bond yields (2 to 30 years).
        - Sweden: the Riksbank's treasury bill and government bond yields, 1 month to 10
          years.
        - Norway: Norges Bank's generic government bond yields, 3 to 10 years.
        - Australia: the Reserve Bank of Australia's government bond yields interpolated to
          2, 3, 5 and 10 years, from 2013.

        With monthly data, every other European Union member, such as France, Italy, Spain, the
        Netherlands and Poland, is included with its 10-year yield, the long-term interest rate for
        convergence purposes the ECB publishes monthly.

        Each curve keeps the form its source publishes: the Euro Area and Germany curves are continuously
        compounded zero-coupon rates, while the other countries publish par or benchmark bond yields, which
        compound with the coupon frequency of their bonds. The two are not interchangeable: a continuously
        compounded zero rate r equals an annually compounded zero rate of $$exp(r) - 1$$, and a par yield is the
        coupon rate at which a bond prices at par, which differs from the zero rate of the same maturity
        whenever the curve is not flat.

        Read the curve by its slope between two maturities of one country, and compare levels across countries only
        after they are on one compounding basis. The slope shows whether the market expects short rates to rise or fall
        and how much it charges for a longer loan, and a curve whose short end lies above its long end is inverted. The
        Euro Area and German curves are zero rates, so their maturities are read directly, while a par or benchmark
        curve at one maturity is a coupon rate that the reader has to convert before comparing it with a zero rate.

        Also known as: yield curve, term structure of interest rates, sovereign curve, Treasury curve, Bund
        curve, JGB curve.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - European Central Bank, Euro area yield curve, spot rates of all central government bonds
          (YC/B.U2.EUR.4F.G_N_C.SV_C_YM, SR_3M to SR_30Y):
          https://data.ecb.europa.eu/data/datasets/YC
        - Deutsche Bundesbank, Term structure of interest rates on listed Federal securities
          (BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604, R01XX to R30XX):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - Bank of England, 5, 10 and 20 year nominal par yields (IUDSNPY, IUDMNPY, IUDLNPY):
          https://www.bankofengland.co.uk/boeapps/database/
        - Japan Ministry of Finance, Interest Rate of Japanese Government Bonds (jgbcme):
          https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/
        - Bank of Canada, Treasury bill and benchmark bond yields (V80691342 to V80691346, BD.CDN.2YR.DQ.YLD to
          BD.CDN.LONG.DQ.YLD):
          https://www.bankofcanada.ca/rates/interest-rates/canadian-bonds/
        - Sveriges Riksbank, Swedish treasury bills and government bonds (SETB1MBENCHC to SETB12MBENCH, SEGVB2YC to
          SEGVB10YC):
          https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/
        - Norges Bank, Generic government bond yields (GOVT_GENERIC_RATES):
          https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B..GBON.
        - Reserve Bank of Australia, Capital Market Yields - Government Bonds (F2, FCMYGBAG2D to FCMYGBAG10D):
          https://www.rba.gov.au/statistics/tables/csv/f2-data.csv
        - European Central Bank, Long-term interest rate for convergence purposes (IRS/M..L.L40.CI.0000..N.Z):
          https://data.ecb.europa.eu/data/datasets/IRS

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from
                "United States", "Euro Area", "Germany", "United Kingdom", "Japan", "Canada",
                "Sweden", "Norway" and "Australia", and with monthly data any European Union
                member.
                Defaults to None, which retrieves every country.
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame with the yields as decimals, indexed by date with a
            column per country and maturity.

        Notes:
        - For other countries, see the government bond yield for the monthly 3-month and 10-year rates of around
          forty countries from the OECD.
        - Only the requested countries are retrieved, and only the days that are not cached yet.
        - The yields are returned as decimal fractions per annum (0.0419 for 4.19%), with one column per country and
          maturity, sorted from the shortest to the longest maturity.
        - Weekly and monthly periods take the yields on the last trading day of each period (weeks end on Friday).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-09-28', end_date='2026-10-01')

        yield_curve = fixedincome.get_government_bond_yield_curve(
            countries=['United States', 'Germany']
        )

        yield_curve['Germany'][['1Y', '2Y', '5Y', '10Y', '20Y', '30Y']]
        ```

        Which returns:

        |            |     1Y |     2Y |     5Y |    10Y |    20Y |    30Y |
        |:-----------|-------:|-------:|-------:|-------:|-------:|-------:|
        | 2026-09-28 | 0.031  | 0.0332 | 0.0344 | 0.0369 | 0.0393 | 0.0401 |
        | 2026-09-29 | 0.0307 | 0.0329 | 0.0341 | 0.0368 | 0.0394 | 0.0403 |
        | 2026-09-30 | 0.0304 | 0.0324 | 0.0336 | 0.0364 | 0.039  | 0.0399 |
        | 2026-10-01 | 0.0302 | 0.0321 | 0.0335 | 0.0366 | 0.0394 | 0.0403 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "government bond yield curve"
        )
        sources = self._get_country_yield_curves(
            buffered_start_date(self._start_date, period)
        )

        if countries is not None and not isinstance(countries, str | list | tuple):
            raise TypeError(
                "The countries must be a country name or a list of country names, such as "
                f"'Germany' or ['Germany', 'Japan'], not a {type(countries).__name__} ({countries!r})."
            )

        requested = (
            list(sources)
            if countries is None
            else [countries] if isinstance(countries, str) else list(countries)
        )

        # The 10-year yield of every other European Union member is published monthly, so a
        # monthly request includes those as a curve of one maturity.
        convergence_yields = (
            economics_ecb_model.get_long_term_convergence_yields(
                buffered_start_date(self._start_date, "monthly"), self._end_date
            )
            if period == "monthly"
            else pd.DataFrame()
        )
        if countries is None and not convergence_yields.empty:
            requested += [
                country
                for country in convergence_yields.columns
                if country not in sources
            ]

        if unavailable := [
            country
            for country in requested
            if country not in sources and country not in convergence_yields.columns
        ]:
            logger.warning(
                "No official daily yield curve is available for %s. The government bond yield "
                "curve covers %s daily, and the 10-year yield of every other European Union "
                "member with period='monthly'; get_government_bond_yield returns the monthly "
                "3-month and 10-year rates of around forty countries from the OECD.",
                ", ".join(unavailable),
                ", ".join(sources),
            )

        curves = {}
        for country in requested:
            if country not in sources:
                if country in convergence_yields.columns:
                    curves[country] = (
                        convergence_yields[[country]]
                        .rename(columns={country: "10Y"})
                        .dropna()
                    )
                continue

            curve = sources[country]()

            if curve.empty:
                continue

            curve = curve[sorted(curve.columns, key=_maturity_in_months)]
            curves[country] = resample_to_period(curve.dropna(how="all"), period)

        if not curves:
            return pd.DataFrame()

        yield_curve = pd.concat(curves, axis=1).sort_index()
        yield_curve.index.name = None
        yield_curve.columns.names = ["Country", "Maturity"]

        return finalize_dataset(
            dataset=yield_curve,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    def _get_keyless_treasury_rates(self) -> pd.DataFrame:
        """
        Retrieves the Treasury par yield curve from the U.S. Department of the Treasury, in
        the maturities and column names FinancialModelingPrep uses.

        Returns:
            pd.DataFrame: The rates as decimals, indexed by date ("Date").
        """
        curve = treasury_model.get_yield_curve(
            "nominal", self._start_date, self._end_date
        )

        if curve.empty:
            return curve

        # The Treasury's names for the maturities FinancialModelingPrep publishes.
        maturities = {
            "1 Mo": "1 Month",
            "2 Mo": "2 Month",
            "3 Mo": "3 Month",
            "6 Mo": "6 Month",
            "1 Yr": "1 Year",
            "2 Yr": "2 Year",
            "3 Yr": "3 Year",
            "5 Yr": "5 Year",
            "7 Yr": "7 Year",
            "10 Yr": "10 Year",
            "20 Yr": "20 Year",
            "30 Yr": "30 Year",
        }
        treasury_rates = curve.rename(columns=maturities)[
            [name for column, name in maturities.items() if column in curve.columns]
        ]
        treasury_rates.index.name = "Date"

        return treasury_rates

    @handle_errors
    def get_treasury_rates(
        self,
        maturities: float | str | list | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the daily U.S. Treasury par yield curve rates as officially published by the
        U.S. Department of the Treasury: the yields at which the US government borrows, for
        every maturity from 1 Month through 30 Year in a single dataset.

        The Treasury par yield curve is the curve of yields at which the US government borrows, for every maturity from
        1 Month through 30 Year, as the U.S. Department of the Treasury publishes it every day. It is the official curve
        of US government borrowing, which serves as a discount curve for bond valuation and as the benchmark for credit
        spreads such as the G-spread, and it answers what a risk-free investment in dollars yields over each horizon.

        The Treasury derives the curve with a monotone convex method from indicative bid-side price quotations for the
        most recently auctioned bills, notes and bonds, which the Federal Reserve Bank of New York collects at or near
        3:30 PM each trading day. Every maturity is read from that fitted curve, also where no security of exactly that
        maturity exists. These are par yields: the coupons at which a new Treasury of each maturity would price at par.
        They are bond-equivalent yields, compounded twice a year like the coupons, returned as decimals.

        The shape of the curve is read as the market's view of the economy and of monetary policy: a rising curve when
        rates are expected to rise or investors ask a premium for lending longer, an inverted one (short above long
        rates) when the market expects the Federal Reserve to cut, which Estrella and Mishkin (1998) find to be among
        the best financial predictors of US recessions. The spread between the 10-year and the 2-year or 3-month rate,
        which the yield curve spread of the same module gives, is the usual summary of that shape.

        Discounting individual cash flows needs zero-coupon (spot) rates bootstrapped from these par yields, which the
        zero-coupon curve of the same module gives; on a steep curve the two differ by several basis points at long
        maturities. The curve uses only the most recently auctioned securities, which trade at a premium for their
        liquidity, so older Treasuries of the same maturity yield a little more, as Krishnamurthy (2002) shows for the
        30-year bond. Maturities the Treasury did not issue for a time have gaps in their history. The Federal Reserve's
        own fitted Treasury curve, the government bond yields of other countries and the Nelson-Siegel-Svensson fit are
        close relatives.

        For more information, see the following sources:

        - U.S. Department of the Treasury, Treasury Yield Curve Methodology:
          https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology
        - Estrella, A. and Mishkin, F.S. (1998). "Predicting U.S. Recessions: Financial Variables as Leading
          Indicators." Review of Economics and Statistics, 80(1), 45-61.
          https://doi.org/10.1162/003465398557320
        - Krishnamurthy, A. (2002). "The Bond/Old-Bond Spread." Journal of Financial Economics, 66(2-3), 463-506.
          https://doi.org/10.1016/S0304-405X(02)00207-6

        Also known as: the Treasury yield curve, the risk-free curve.

        Data source:
        - FinancialModelingPrep, Treasury Rates (treasury-rates):
          https://site.financialmodelingprep.com/developer/docs/stable/treasury-rates
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            maturities (float | str | list | None, optional): The maturities to return, in years
                or as labels such as "3M" and "10Y" (a list or a comma-separated string, e.g.
                "2Y,10Y,30Y"), from 1M, 2M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y and 30Y.
                Defaults to None, which returns every maturity.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Notes:
            The underlying endpoint caps each request at 90 calendar days of data, so this method
            paginates in 90-day windows to cover the full `start_date` to `end_date` range the class
            was initialized with. A long range therefore issues many requests -- be mindful of
            this on a Free plan's daily request limit and consider a narrower `start_date` where
            possible.
        - With a FinancialModelingPrep API key the rates come from FinancialModelingPrep, and without one, or when
          the key's plan does not include them, from the U.S. Department of the Treasury directly, which gives the
          same figures.

            The U.S. Department of the Treasury publishes these rates in percentage points (a
            ten-year yield of 3.95%), but they are converted to decimals here (0.0395) so that
            they match every other rate method in this module -- the Euribor rates,
            the European Central Bank rates, the Federal Reserve rates,
            the government bond yield and the ICE BofA yield methods -- as well as the risk-free
            rate returned by `Toolkit.get_treasury_data`. They can therefore be passed directly
            into the present value, the Z-spread, the par yield and the key rate duration,
            each of which is documented as taking a rate in decimal form.

            The rates are decimal fractions, so they feed straight into the bond-pricing methods
            above. Multiply by 100 to recover the published Treasury figures.

        Returns:
            pd.DataFrame: A DataFrame containing the Treasury par yield curve rates, as decimals,
            with one column per maturity.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2024-01-01', end_date='2024-01-15')

        fixedincome.get_treasury_rates(maturities='3M,2Y,10Y,30Y')
        ```

        Which returns:

        | Date       |   3 Month |   2 Year |   10 Year |   30 Year |
        |:-----------|----------:|---------:|----------:|----------:|
        | 2024-01-02 |    0.0546 |   0.0433 |    0.0395 |    0.0408 |
        | 2024-01-03 |    0.0548 |   0.0433 |    0.0391 |    0.0405 |
        | 2024-01-04 |    0.0548 |   0.0438 |    0.0399 |    0.0413 |
        | 2024-01-05 |    0.0547 |   0.044  |    0.0405 |    0.0421 |
        | 2024-01-08 |    0.0549 |   0.0436 |    0.0401 |    0.0417 |
        | 2024-01-09 |    0.0547 |   0.0436 |    0.0402 |    0.0418 |
        | 2024-01-10 |    0.0546 |   0.0437 |    0.0404 |    0.042  |
        | 2024-01-11 |    0.0546 |   0.0426 |    0.0398 |    0.0418 |
        | 2024-01-12 |    0.0545 |   0.0414 |    0.0396 |    0.042  |
        """
        treasury_rates = pd.DataFrame()

        if self._api_key:
            try:
                treasury_rates = fmp_model.get_treasury_rates(
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                )
            except (ValueError, requests.exceptions.RequestException) as error:
                logger.warning(
                    "Could not retrieve the Treasury rates from FinancialModelingPrep (%s), "
                    "retrieving them from the U.S. Department of the Treasury instead.",
                    error,
                )
                treasury_rates = pd.DataFrame()

        # The Treasury publishes these in percentage points while every other rate method in this module returns decimals, so convert here rather than in the model -- that keeps the cached payload a faithful mirror of the endpoint. The error path, such as a plan that does not include the endpoint, returns a frame with no numeric columns, hence the guard.  # noqa: E501
        numeric_columns = treasury_rates.select_dtypes(include="number").columns

        if not numeric_columns.empty:
            treasury_rates[numeric_columns] = treasury_rates[numeric_columns] / 100
        else:
            # Without a key, or when FinancialModelingPrep does not serve them, the same
            # rates come from the U.S. Department of the Treasury, already as decimals.
            treasury_rates = self._get_keyless_treasury_rates()

        if maturities is not None and not treasury_rates.empty:
            # The columns are named "1 Month" to "30 Year"; in years they compare with the
            # maturities asked for, whether written as years or as labels such as "10Y".
            labels = {
                column: f"{column.split()[0]}{column.split()[1][0]}"
                for column in treasury_rates.columns
            }
            columns = {maturity_key(label): column for column, label in labels.items()}
            requested = parse_maturities(maturities, [])
            if unknown := [
                maturity for maturity in requested if maturity not in columns
            ]:
                raise InvalidArgumentError(
                    f"The Treasury par yield curve has no maturity of {', '.join(map(str, unknown))} "
                    f"years. Choose from {', '.join(labels.values())}."
                )
            treasury_rates = treasury_rates[
                [columns[maturity] for maturity in requested]
            ]

        return finalize_dataset(
            dataset=treasury_rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    def _latest_yield_curve(self, country: str, date: str | None = None) -> pd.Series:
        """
        The most recent yield curve of a country up to the end date, retrieving only the last
        weeks rather than the full history.

        Args:
            country (str): The country, see the government bond yield curve.
            date (str | None): The day to take the curve of (YYYY-MM-DD), or the last day
                before it with a curve. Defaults to None, the end date.

        Returns:
            pd.Series: The yields as decimals by maturity label, sorted by maturity.
        """
        end_date = date or self._end_date
        start_date = (
            datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=21)
        ).strftime("%Y-%m-%d")
        sources = self._get_country_yield_curves(start_date)
        check_option("country", country, sources)
        curve = sources[country]()
        curve = curve.loc[: pd.Period(end_date, "D")].dropna(how="all")
        if curve.empty:
            raise ValueError(
                f"The {country} yield curve has no observations in the weeks before {end_date}."
            )
        latest = curve.iloc[-1].dropna()
        return latest[sorted(latest.index, key=_maturity_in_months)]

    def _yield_curves(
        self, countries: list[str] | str, period: str
    ) -> dict[str, pd.DataFrame]:
        """
        The government bond yield curve of every requested country, by date (rows) and
        maturity label (columns), between the start and end date.

        Args:
            countries (list[str] | str): The countries, see the government bond yield curve.
            period (str): "daily", "weekly" or "monthly".

        Returns:
            dict[str, pd.DataFrame]: The curve per country that has one.

        Raises:
            InvalidArgumentError: If the period is not daily, weekly or monthly.
        """
        # Checked here rather than reported by get_government_bond_yield_curve, whose empty
        # answer would read as a country without a curve.
        check_period(str(period).lower(), ("daily", "weekly", "monthly"))
        requested = [countries] if isinstance(countries, str) else list(countries)
        # The yields are published to a basis point or finer, so the curve is not rounded
        # before the models use it.
        curves = self.get_government_bond_yield_curve(
            requested, period=period, rounding=10
        )
        available = (
            set(curves.columns.get_level_values(0))
            if isinstance(curves, pd.DataFrame) and not curves.empty
            else set()
        )
        result = {
            country: curves[country].dropna(how="all")
            for country in requested
            if country in available
        }
        if not result:
            raise ValueError(
                f"No government bond yield curve is available for {', '.join(requested)} "
                f"between {self._start_date} and {self._end_date}."
            )
        return result

    @staticmethod
    def _to_zero_coupon(curve: pd.DataFrame, country: str) -> pd.DataFrame:
        """
        Converts a country's par yield curve into zero-coupon rates by bootstrapping every
        date, see `curve_model.bootstrap_zero_rates`. The curves of the Euro Area and Germany
        are zero-coupon already, published continuously compounded by the ECB and the
        Bundesbank, and are only converted to annual compounding. A date is left out when
        the curve has no maturity of a year or less to start the bootstrap from.

        Args:
            curve (pd.DataFrame): The par yields by date (rows) and maturity label (columns).
            country (str): The country, which sets the coupon frequency.

        Returns:
            pd.DataFrame: The zero-coupon rates (annually compounded), in the same layout.
        """
        if country in ZERO_COUPON_CURVES:
            return np.expm1(curve)

        maturities = np.array(
            [curve_model.maturity_in_years(label) for label in curve.columns]
        )
        values = curve.to_numpy(dtype=float)
        zero_rates = np.full_like(values, np.nan)

        for row, yields in enumerate(values):
            available = np.isfinite(yields)
            if not available.any() or maturities[available].min() > 1:
                continue
            zero_rates[row, available] = curve_model.bootstrap_zero_rates(
                maturities[available],
                yields[available],
                COUPON_FREQUENCIES.get(country, 2),
                BILL_CONVENTIONS.get(country),
            )

        return pd.DataFrame(
            zero_rates, index=curve.index, columns=curve.columns
        ).dropna(how="all")

    @classmethod
    def _interpolated_zero_curve(
        cls,
        curve: pd.DataFrame,
        country: str,
        interpolation: str,
        maturities: float | str | list | None,
    ) -> pd.DataFrame:
        """
        The zero-coupon rates of every date of a country's par curve, bootstrapped with an
        interpolation and read at the maturities, see the zero coupon curve. Each date uses
        its own yields only.

        Args:
            curve (pd.DataFrame): The par yields by date (rows) and maturity label (columns).
            country (str): The country, which sets the coupon frequency.
            interpolation (str): One of interpolation_model.INTERPOLATIONS.
            maturities (float | str | list | None): The maturities, or None for those the
                curve quotes (left NaN on a date without a yield for it).

        Returns:
            pd.DataFrame: The zero-coupon rates (annually compounded) by date and maturity.
        """
        if maturities is None:
            years = np.array(
                [curve_model.maturity_in_years(label) for label in curve.columns]
            )
            labels = list(curve.columns)
        else:
            years = np.array(parse_maturities(maturities, []), dtype=float)
            labels = [fixedincome_helpers.maturity_label(value) for value in years]
        if np.any(years <= 0):
            raise InvalidArgumentError("The maturities must be longer than zero.")

        rows = {}
        for date, par_curve in curve.iterrows():
            try:
                nodes = cls._curve_nodes(par_curve, country, interpolation)
            except ValueError as error:
                if "maturity of a year or less" in str(error):
                    continue
                raise
            discount = interpolation_model.get_discount_factors(
                *nodes, years, interpolation
            )
            zero_rates = discount ** (-1 / years) - 1
            if maturities is None:
                zero_rates = np.where(par_curve.notna(), zero_rates, np.nan)
            rows[date] = zero_rates

        zero_curve = pd.DataFrame.from_dict(rows, orient="index", columns=labels)
        if maturities is not None:
            zero_curve = fixedincome_helpers.leave_out_beyond_curve(
                zero_curve,
                list(years),
                curve.rename(columns=curve_model.maturity_in_years),
                country,
            )

        return zero_curve.dropna(how="all")

    @handle_errors
    @transform_result
    def get_zero_coupon_curve(
        self,
        countries: list[str] | str = "United States",
        period: str = "daily",
        interpolation: str = "linear_par",
        maturities: float | str | list | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the zero-coupon (spot) yield curve of a country by bootstrapping its
        government bond par yields: the single rate that discounts a payment at each
        maturity.

        The zero-coupon (spot) yield curve gives, for every maturity, the single rate that discounts a
        payment at that maturity. A par yield is the coupon at which a bond trades at par, so it mixes
        the discount rates of every coupon date. Zero-coupon rates are what bonds and other cash flows
        are discounted with, and what forward rates and the curve models (Nelson-Siegel, Vasicek) are
        built on. Bootstrapping recovers them from the par yields one maturity at a time.

        Maturities up to one year are treasury bills, which pay no coupon, so their yield
        only needs converting to annual compounding: US bill yields are bond-equivalent
        yields (simple interest up to half a year), Canadian bill yields simple interest on a
        365-day year and Swedish bill yields simple interest on a 360-day year. Beyond that the
        par yields are interpolated linearly to every coupon date and each discount factor
        follows from the earlier ones:

        - P(t_n) = (1 - c / f * sum(i=1..n-1, P(t_i))) / (1 + c / f)

        Where c is the par yield of maturity $$t_n$$ and f the coupons per year (two, and one for
        Sweden and Norway). The curves of the Euro Area and Germany are estimated as
        zero-coupon curves by the ECB and the Bundesbank, which publish them continuously
        compounded; they are converted to annual compounding like the others. A
        curve needs a maturity of a year or less to start from, so the United Kingdom,
        Norway and Australia (and Canada before its bill yields start) are not covered.

        How the curve is read between the quoted maturities is a choice (Hagan and West,
        2006). With linear par interpolation the par yields are interpolated linearly to every
        coupon date, as above, and the zero rates linearly between those dates. The other
        interpolations bootstrap the zero curve itself: the coupon dates of a bond lie between
        quoted maturities, so their discount factors are read from the curve with the
        interpolation, and the discount factor of each maturity is solved so that its par bond
        prices at par on that curve. For the interpolations whose shape depends on the
        maturities further out (the cubic splines and monotone convex) the bootstrap is repeated
        until the curve no longer changes (to 1e-13). They work on continuously compounded zero
        rates $$r(t)$$, with P(t) = e^(-r(t) t):

        - Linear zero: $$r(t)$$ linear between the maturities.
        - Log-linear: ln $$P(t)$$ linear between the maturities, so the instantaneous forward
          rate is flat between them (piecewise flat forward, Hagan and West's raw
          interpolation).
        - Natural cubic: a natural cubic spline on r(t).
        - Monotone cubic: a cubic on $$r(t)$$ with the slopes of the natural spline held by
          Hyman's (1983) filter, so it does not overshoot where the rates rise or fall.
        - Monotone convex: Hagan and West's (2006) monotone convex method on the forward
          rates, which keeps the discrete forwards between the maturities, gives a continuous
          forward curve and does not oscillate.

        The zero rate before the first maturity is that of the first maturity (monotone
        convex extrapolates the forward instead) and beyond the last maturity it is held at
        the last one. The curves of the Euro Area and Germany are zero-coupon curves already,
        so the interpolation only matters between their maturities. Whatever the
        interpolation, the rates returned are annually compounded.

        For more information, see the following papers:

        - Hagan, P.S. and West, G. (2006). "Interpolation Methods for Curve Construction."
          Applied Mathematical Finance, 13(2), 89-129.
        - Hyman, J.M. (1983). "Accurate Monotonicity Preserving Cubic Interpolation." SIAM
          Journal on Scientific and Statistical Computing, 4(4), 645-654.

        Also known as: spot curve, zero curve, bootstrapped curve, discount curve, curve
        interpolation, monotone convex, flat forward.

        Referenced against:
        - QuantLib, PiecewiseYieldCurve: https://www.quantlib.org/reference/class_quant_lib_1_1_piecewise_yield_curve.html
        - QuantLib, FixedRateBondHelper: https://www.quantlib.org/reference/class_quant_lib_1_1_fixed_rate_bond_helper.html
        - QuantLib, DepositRateHelper: https://www.quantlib.org/reference/class_quant_lib_1_1_deposit_rate_helper.html
        - QuantLib, PiecewiseYieldCurve (linear_par): https://www.quantlib.org/reference/class_quant_lib_1_1_piecewise_yield_curve.html

        Args:
            countries (list[str] | str, optional): The countries, see
                the government bond yield curve. Defaults to "United States".
            period (str, optional): The frequency of the curves. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            interpolation (str, optional): How the curve is read between the quoted maturities. Options are:
                "linear_par" (linear annually compounded zero rates on every coupon date), "linear_zero" (linear zero
                rates), "log_linear" (linear log discount factors), "natural_cubic" (a natural cubic spline),
                "monotone_cubic" (a monotone cubic spline), "monotone_convex" (Hagan and West's monotone convex method).
                Defaults to "linear_par".
            maturities (float | str | list | None, optional): The maturities to return the
                zero rates of, in years or as labels such as '4Y' (a list or a
                comma-separated string). Defaults to None, the maturities the curve quotes.
                A maturity beyond the shortest or longest the curve quotes on a date is NaN on
                that date, with a warning.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The zero-coupon rates as decimals (annually compounded), indexed by
            date with a column per country and maturity.

        Notes:
        - Linear par interpolation is the default.
        - QuantLib's convex monotone forward curve is taken without forced positivity, quadraticity 0 and
          monotonicity 1. The monotone cubic sets the slope to zero at a local extremum of the zero rates, where
          QuantLib applies Hyman's extended filter.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-10-19', end_date='2026-10-23')

        zero_curve = fixedincome.get_zero_coupon_curve()

        zero_curve['United States'][['1Y', '2Y', '5Y', '10Y', '20Y', '30Y']]
        ```

        Which returns:

        |            |     1Y |     2Y |     5Y |    10Y |    20Y |    30Y |
        |:-----------|-------:|-------:|-------:|-------:|-------:|-------:|
        | 2026-10-19 | 0.0455 | 0.0484 | 0.0501 | 0.0526 | 0.0581 | 0.0564 |
        | 2026-10-20 | 0.0456 | 0.0486 | 0.0501 | 0.0522 | 0.0573 | 0.0556 |
        | 2026-10-21 | 0.0457 | 0.0488 | 0.0502 | 0.0523 | 0.0572 | 0.0556 |
        | 2026-10-22 | 0.0446 | 0.0471 | 0.0485 | 0.0506 | 0.0557 | 0.0545 |
        | 2026-10-23 | 0.0449 | 0.0475 | 0.0489 | 0.051  | 0.0563 | 0.0548 |
        """
        zero_curves = {}
        for country, curve in self._yield_curves(countries, period).items():
            if interpolation == "linear_par" and maturities is None:
                zero_curve = self._to_zero_coupon(curve, country)
            else:
                zero_curve = self._interpolated_zero_curve(
                    curve, country, interpolation, maturities
                )
            if zero_curve.empty:
                logger.warning(
                    "The %s yield curve has no maturity of a year or less to bootstrap "
                    "zero-coupon rates from.",
                    country,
                )
                continue
            zero_curves[country] = zero_curve

        if not zero_curves:
            return pd.DataFrame()

        zero_curve = pd.concat(zero_curves, axis=1).sort_index()
        zero_curve.columns.names = ["Country", "Maturity"]

        return apply_rounding(
            zero_curve, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    @transform_result
    def get_nelson_siegel_svensson(
        self,
        countries: list[str] | str = "United States",
        period: str = "daily",
        method: str = "svensson",
        maturities: list[float | str] | str | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Fit the Nelson-Siegel-Svensson model to the zero-coupon yield curve of a country on
        every date: the level, slope and curvature factors that describe each curve with a
        few parameters.

        A parametric curve model describes the whole yield curve with a handful of parameters. A government yield curve
        is observed at a dozen maturities, each with its own noise, and a parametric curve model smooths out the noise
        of individual maturities, gives a yield for any maturity in between and turns the history of curves into a
        history of a few factors, the level, the slope and the curvature, which move with monetary policy and the
        economic cycle. The models here are fitted to continuously compounded
        zero-coupon rates, as central banks fit them, so their parameters are continuously compounded rates that compare
        with the published ones; the yields they give at chosen maturities are converted to annual compounding.

        The Nelson-Siegel-Svensson Model (NSS) describes the yield curve with a level, a slope and two humps, six
        parameters. Svensson (1994) added the second hump, a curvature term with its own decay, to the Nelson-Siegel
        Model, which gives the curve the flexibility to fit the long end and the more complex shapes of the forward
        curve. It is the model central banks such as the European Central Bank, the
        Bundesbank and the Federal Reserve (Gürkaynak, Sack and Wright, 2007) publish their curves with.

        The formula for the Nelson-Siegel-Svensson Model builds the zero rate at a maturity of m years from the
        loadings of its factors, the weight each factor gets at that maturity. The slope loading $$L_1$$ is 1 at the
        shortest maturity and decays to 0 at a speed set by the first decay $$tau_1$$:

        - L_1 = (1 - exp(-m / tau_1)) / (m / tau_1)

        The two curvature loadings are 0 at both ends and peak in between, the first with the decay $$tau_1$$ and the
        second with its own decay $$tau_2$$:

        - C_1 = L_1 - exp(-m / tau_1)
        - C_2 = (1 - exp(-m / tau_2)) / (m / tau_2) - exp(-m / tau_2)

        The continuously compounded zero rate $$y(m)$$ is the level plus each factor times its loading:

        - y(m) = beta_0 + beta_1 * L_1 + beta_2 * C_1 + beta_3 * C_2

        Where $$beta_0$$ is the level, the zero rate at an infinite maturity, $$beta_1$$ the slope, so that the rate at
        the shortest maturity is $$beta_0 + beta_1$$, $$beta_2$$ the first curvature, a hump (or a trough when negative)
        that peaks at about 1.8 times $$tau_1$$ years, and $$beta_3$$ the second curvature, which peaks at about 1.8 times
        $$tau_2$$ years. A negative $$beta_1$$ is an upward-sloping curve and a positive $$beta_1$$ an inverted one. With
        the dozen maturities a government curve has, the six parameters are weakly identified: the level and the second
        curvature can offset each other, so similar curves can have quite different parameters from one date to the next.
        The fitted curve is more reliable than its individual parameters, and beyond the longest maturity it tends to the
        level $$beta_0$$.

        Read the four factors as a summary of one date's curve: the level is the long-run rate, the slope is the short
        rate less the level, so a negative slope means an upward curve, and the two curvatures show the humps. A change
        in the slope with the level unchanged is a change in the shape of the curve. Six parameters trade off against
        each other, so a parameter that jumps while the fitted curve barely moves is an identification effect, and the
        rate at a chosen maturity is the figure to compare.

        The Nelson-Siegel Model is the three-factor curve of Nelson and Siegel (1987): a level, a slope and one hump,
        a parsimonious form that fits the usual shapes of the yield curve, upward-sloping, inverted and humped, with
        four parameters. Diebold and Li (2006) showed that its three factors read as the level, slope and curvature of
        the curve and are a good basis to forecast it.

        The formula for the Nelson-Siegel Model builds the zero rate at a maturity of m years from the loadings of its
        factors. The slope loading $$L_1$$ is 1 at the shortest maturity and decays to 0 at a speed set by the decay
        $$tau_1$$, and the curvature loading $$C_1$$ is 0 at both ends and peaks in between:

        - L_1 = (1 - exp(-m / tau_1)) / (m / tau_1)
        - C_1 = L_1 - exp(-m / tau_1)

        The continuously compounded zero rate $$y(m)$$ is the level plus each factor times its loading:

        - y(m) = beta_0 + beta_1 * L_1 + beta_2 * C_1

        Where $$beta_0$$ is the level, the zero rate at an infinite maturity, $$beta_1$$ the slope, so that the rate at
        the shortest maturity is $$beta_0 + beta_1$$, and $$beta_2$$ the curvature, a hump (or a trough when negative)
        that peaks at about 1.8 times $$tau_1$$ years. A negative $$beta_1$$ is an upward-sloping curve and a positive
        $$beta_1$$ an inverted one. With three factors the parameters are better identified than those of the
        Nelson-Siegel-Svensson Model, which makes them suited to tracking the level, slope and curvature over time, but a
        single hump can miss the shape of the long end.

        Read the three factors as the level, slope and curvature of one date's curve, the factors that a comparison or
        a forecast over time uses. With three parameters they are better identified than the Svensson set, so a change
        in one factor is a change in the shape of the curve, while a long end that a single hump cannot follow shows up
        as a pattern in the residuals rather than in the factors.

        For more information, see the following papers:

        - Nelson-Siegel Model, Nelson-Siegel-Svensson Model: Nelson, C.R. and Siegel, A.F. (1987). "Parsimonious
          Modeling of Yield Curves." The Journal of Business, 60(4), 473-489.
        - Nelson-Siegel-Svensson Model: Svensson, L.E.O. (1994). "Estimating and Interpreting Forward Interest Rates:
          Sweden 1992-1994." NBER Working Paper 4871.
        - Nelson-Siegel Model: Diebold, F.X. and Li, C. (2006). "Forecasting the Term Structure of Government Bond
          Yields." Journal of Econometrics, 130(2), 337-364.
        - Nelson-Siegel-Svensson Model: Gürkaynak, R.S., Sack, B. and Wright, J.H. (2007). "The U.S. Treasury Yield
          Curve: 1961 to the Present." Journal of Monetary Economics, 54(8), 2291-2304.

        Also known as:
        - Nelson-Siegel-Svensson Model: NSS, Svensson model, Svensson curve
        - Nelson-Siegel Model: NS, Nelson-Siegel curve, level slope curvature factors

        Args:
            countries (list[str] | str, optional): The countries, see
                the zero coupon curve. Defaults to "United States".
            period (str, optional): The frequency of the curves. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            method (str, optional): The model to fit. Options are: "svensson" (Nelson-Siegel-Svensson
                Model, the six parameters of Svensson, 1994) or "nelson_siegel" (Nelson-Siegel Model, the
                three factors of Nelson and Siegel, 1987). Defaults to "svensson".
            maturities (list[float | str] | str | None, optional): The maturities, in years or
                as labels such as "3M" and "10Y" (a list or a comma-separated string), to
                return the fitted zero-coupon yields at instead of the parameters. A maturity
                beyond the shortest or longest the curve quotes on a date is NaN on that date
                (the fit is not extrapolated), with a warning. Defaults to None, which returns
                the parameters.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per date, the parameters (Beta 0 to Beta 3 as continuously
            compounded rates, Tau 1 and Tau 2 in years) and the Root Mean Squared Error of the
            fit, or the fitted (annually compounded) yields, with a column per country and
            parameter (or maturity).

        Notes:
        - The curve is the zero coupon curve, so the countries are those it covers that
        have at least as many maturities as the model has parameters. Its annually compounded rates are converted to
        continuous compounding before the fit, and the yields at `maturities` back to annual compounding.
        - Given the decays the betas follow exactly from least squares, so the decays are searched on a grid and
        refined for every date. The second decay is kept at least 1.5 times the first and the first at least a third
        of the shortest maturity, and the level at or above the lower of zero and the longest yield (as Gürkaynak,
        Sack and Wright keep it at or above zero), so that the curve extrapolates sensibly beyond the maturities it is
        fitted to.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-10-19', end_date='2026-10-23')

        fixedincome.get_nelson_siegel_svensson(countries='Germany')
        ```

        Which returns:

        |            |   Beta 0 |   Beta 1 |   Beta 2 |   Beta 3 |   Tau 1 |   Tau 2 |   Root Mean Squared Error |
        |:-----------|---------:|---------:|---------:|---------:|--------:|--------:|--------------------------:|
        | 2026-10-19 |   0.0409 |  -0.0173 |   0.0418 |  -0.051  |  1.1799 |  1.7805 |                         0 |
        | 2026-10-20 |   0.0408 |  -0.0172 |   0.0411 |  -0.0505 |  1.1997 |  1.7996 |                         0 |
        | 2026-10-21 |   0.0406 |  -0.0168 |   0.0308 |  -0.041  |  1.1497 |  1.8913 |                         0 |
        | 2026-10-22 |   0.0397 |  -0.0161 |   0.0313 |  -0.0385 |  1.1471 |  1.8929 |                         0 |
        | 2026-10-23 |   0.0395 |  -0.0154 |   0.0365 |  -0.0462 |  1.2162 |  1.8245 |                         0 |
        """
        check_option("method", method, ("svensson", "nelson_siegel"))
        svensson = method == "svensson"
        # A number of years (also written as a string, "0.5") is labeled "0.5Y".
        labels = [
            (
                f"{curve_model.maturity_in_years(label):g}Y"
                if not isinstance(label, str) or label.replace(".", "", 1).isdigit()
                else label
            )
            for label in helpers.split_values(maturities)
        ] or None

        fits = {}
        for country, curve in self._yield_curves(countries, period).items():
            zero_curve = self._to_zero_coupon(curve, country)
            if zero_curve.empty:
                logger.warning(
                    "The %s yield curve has no maturity of a year or less to bootstrap "
                    "zero-coupon rates from.",
                    country,
                )
                continue
            zero_curve.columns = [
                curve_model.maturity_in_years(label) for label in zero_curve.columns
            ]
            parameters = curve_model.fit_nelson_siegel_curves(
                np.log1p(zero_curve), svensson
            )
            parameters = parameters.dropna(how="all")
            if parameters.empty:
                logger.warning(
                    "The %s yield curve has too few maturities to fit the %s model.",
                    country,
                    "Svensson" if svensson else "Nelson-Siegel",
                )
                continue

            if labels is None:
                fits[country] = parameters
                continue

            years = np.array([curve_model.maturity_in_years(label) for label in labels])
            fits[country] = pd.DataFrame(
                [
                    np.expm1(
                        curve_model.nelson_siegel_svensson_yield(
                            years,
                            row["Beta 0"],
                            row["Beta 1"],
                            row["Beta 2"],
                            row.get("Beta 3", 0.0),
                            row["Tau 1"],
                            row.get("Tau 2", 1.0),
                        )
                    )
                    for _, row in parameters.iterrows()
                ],
                index=parameters.index,
                columns=labels,
            )
            fits[country] = fixedincome_helpers.leave_out_beyond_curve(
                fits[country], list(years), zero_curve, country
            )

        if not fits:
            return pd.DataFrame()

        result = pd.concat(fits, axis=1).sort_index()
        result.columns.names = [
            "Country",
            "Parameter" if labels is None else "Maturity",
        ]

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    @transform_result
    def get_carry_and_roll_down(
        self,
        countries: list[str] | str = "United States",
        period: str = "daily",
        horizon: float | str = 0.25,
        maturities: list[float | str] | str | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the carry and roll-down of zero-coupon government bonds on every date: the
        return in excess of financing that a bond of each maturity earns over the horizon if
        the yield curve stays as it is.

        Carry and roll-down are the return in excess of financing that a bond earns over a horizon if
        the yield curve stays as it is. The bond earns its own yield over the financing rate (the carry)
        and, as it ages, is priced at the yield of a shorter maturity, which on an upward sloping curve
        is lower, so its price rises (the roll-down). Together they are the return an unchanged curve
        gives, the bond carry of Koijen, Moskowitz, Pedersen and Vrugt (2018): the yield spread over the
        short rate plus the roll-down. It shows where on the curve a position is paid most for holding
        it, and where an inverted curve makes holding a bond cost money.

        The formula for the carry and roll-down is as follows:

        - Carry = (1 + z(T))^h - (1 + r)^h
        - Roll Down = (1 + z(T))^T / (1 + z(T - h))^(T - h) - (1 + z(T))^h
        - Total = Carry + Roll Down
        - Total = P(T - h) / P(T) - (1 + r)^h

        Where $$z(m)$$ is the annually compounded zero-coupon rate of maturity m, $$P(m) = (1 + z(m))^(-m)$$ the price of
        a zero-coupon bond paying 1 at m, T the maturity of the bond and h the horizon, both in years, and r the financing
        rate over the horizon, the zero-coupon rate of the horizon $$z(h)$$.

        Each bond is repriced exactly on the unchanged curve: the carry is what it earns over the
        financing if its own yield stays $$z(T)$$, the roll-down the price change from its yield moving to
        $$z(T - h)$$, valued at the horizon. Every value is a return over the horizon, not annualized.

        To first order, with $$D = (T - h) / (1 + z(T))$$ the modified duration (annual
        compounding) of the bond at the horizon, as Koijen et al. (2018) approximate it:

        - Carry Approximation = (z(T) - r) * h
        - Roll Down Approximation = -D * (z(T - h) - z(T))

        Read the total as the return over the horizon if the curve does not move: a positive value on an upward curve
        pays for holding a longer bond, and a negative value on an inverted curve means holding it costs money while
        the curve stays put. It is not a forecast, since a parallel rise in yields larger than the total gives a loss,
        so compare the total with the modified duration times the yield move one expects over the horizon.

        For more information, see the following sources:

        - Koijen, R.S.J., Moskowitz, T.J., Pedersen, L.H. and Vrugt, E.B. (2018). "Carry."
          Journal of Financial Economics, 127(2), 197-225.
        - Ilmanen, A. (2011). "Expected Returns: An Investor's Guide to Harvesting Market
          Rewards." Wiley, chapter 9.

        Also known as: bond carry, rolldown, horizon return on an unchanged curve.

        Args:
            countries (list[str] | str, optional): The countries, see
                the zero coupon curve. Defaults to "United States".
            period (str, optional): The frequency of the curves. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            horizon (float | str, optional): The holding period, in years or as a label such
                as "3M" or "1Y". Defaults to 0.25 (three months).
            maturities (list[float | str] | str | None, optional): The maturities of the
                bonds, in years or as labels such as "2Y" (a list or a comma-separated
                string), at least one longer than the horizon; a maturity shorter than the horizon
                is NaN, and so is a maturity beyond the longest the curve quotes on a date (with
                a warning). Defaults to None, every maturity of the curve longer than the horizon.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Carry, Roll-Down and Total as decimals (returns over the
            horizon), indexed by date with a column per country, component and maturity. A
            date whose curve has no maturity of a year or less to bootstrap from (such as
            Canada before its bill yields of the day are published) is left out.

        Notes:
        - The curve is the zero coupon curve, bootstrapped from the government bond par
          yields of the day (or published as zero-coupon rates for the Euro Area and Germany) and annually
          compounded, with the zero rate of every coupon date the bootstrap solves for.
        - $$z(T - h)$$ and $$z(h)$$ are interpolated linearly on it, as for the forward rate, and held flat below the
          shortest maturity, so where the curve starts beyond the horizon (Germany at one year) the financing rate
          is the shortest rate. Beyond the longest maturity L the curve is held flat as well, so a bond with $$T - h$$ at
          or beyond L has a roll-down of 0 and only the carry $$(1 + z(L))^h - (1 + z(h))^h$$. Germany and Japan quote
          maturities from one year, so a horizon of a year avoids the flat extrapolation there.
        - For a curve or a financing rate of your own, use `yieldcurve_model.get_carry_and_roll_down`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-10-19', end_date='2026-10-23')

        carry_and_roll_down = fixedincome.get_carry_and_roll_down(maturities='2Y,5Y,10Y,30Y')

        carry_and_roll_down['United States']['Total']
        ```

        Which returns:

        |            |     2Y |     5Y |    10Y |    30Y |
        |:-----------|-------:|-------:|-------:|-------:|
        | 2026-10-19 | 0.0024 | 0.0022 | 0.0033 | 0.002  |
        | 2026-10-20 | 0.0025 | 0.0022 | 0.0031 | 0.0019 |
        | 2026-10-21 | 0.0026 | 0.0021 | 0.0032 | 0.0019 |
        | 2026-10-22 | 0.0021 | 0.0017 | 0.0028 | 0.002  |
        | 2026-10-23 | 0.0022 | 0.0019 | 0.003  | 0.002  |
        """
        horizon_years = fixedincome_helpers.maturity_in_years(horizon)
        if horizon_years <= 0:
            raise InvalidArgumentError(
                f"The horizon must be longer than zero, not {horizon!r}."
            )
        if maturities is not None and not any(
            maturity > horizon_years for maturity in parse_maturities(maturities, [])
        ):
            raise InvalidArgumentError(
                f"A bond is held over the horizon of {horizon!r}, so at least one of the maturities "
                f"must be longer than it, not {maturities!r}. Please pass longer maturities or a "
                "shorter horizon."
            )

        results = {}
        for country, curve in self._yield_curves(countries, period).items():
            quoted = [curve_model.maturity_in_years(label) for label in curve.columns]
            years = parse_maturities(
                maturities,
                [maturity for maturity in quoted if maturity > horizon_years],
            )
            if not years:
                logger.warning(
                    "The %s yield curve has no maturity longer than the horizon of %s years, "
                    "so no bond is held over it.",
                    country,
                    horizon_years,
                )
                continue
            measures = {}
            for date, par_curve in curve.iterrows():
                try:
                    zero_curve = self._zero_curve(par_curve, country)
                except ValueError:
                    # A day without a maturity of a year or less has no zero-coupon curve.
                    continue
                measures[date] = yieldcurve_model.get_carry_and_roll_down(
                    zero_curve, years, horizon_years
                ).T.stack()
            if not measures:
                logger.warning(
                    "The %s yield curve has no maturity of a year or less to bootstrap "
                    "zero-coupon rates from.",
                    country,
                )
                continue
            result = pd.DataFrame.from_dict(measures, orient="index")
            beyond = (
                fixedincome_helpers.leave_out_beyond_curve(
                    pd.DataFrame(1.0, index=result.index, columns=years),
                    years,
                    curve.rename(columns=curve_model.maturity_in_years),
                    country,
                )
                .isna()
                .to_numpy()
            )
            positions = [years.index(maturity) for _, maturity in result.columns]
            result = result.mask(beyond[:, positions])
            result.columns = pd.MultiIndex.from_tuples(
                [
                    (component, fixedincome_helpers.maturity_label(maturity))
                    for component, maturity in result.columns
                ]
            )
            results[country] = result

        if not results:
            return pd.DataFrame()

        carry_and_roll_down = pd.concat(results, axis=1).sort_index()
        carry_and_roll_down.columns.names = ["Country", "Component", "Maturity"]

        return apply_rounding(
            carry_and_roll_down, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_yield_curve_principal_components(
        self,
        country: str = "United States",
        period: str = "daily",
        components: int = 3,
        changes: bool = True,
        scores: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the principal components of a country's government bond yield curve: the
        few independent movements that explain nearly all of how the curve changes.

        The principal components of the yield curve are the few independent movements that explain
        nearly all of how the curve changes. Litterman and Scheinkman (1991) found that three components
        explain over 95% of the changes of Treasury yields: a parallel shift (level, PC1, loading about
        equally on every maturity), a steepening (slope, PC2, with opposite signs at the short and long
        end) and a bending (curvature, PC3, moving the middle against both ends). Hedging a bond
        portfolio against the first two covers most of its interest rate risk.

        The components are the eigenvectors of the covariance matrix of the yield changes (or levels),
        sorted by the share of the variance they explain. Their sign is arbitrary, so PC1 is oriented as
        a rise in all yields (its loadings sum to a positive number), PC2 as a steepening (the longest
        maturity loads above the shortest) and the others so that their loadings sum to a positive
        number. The yields keep the compounding of the government bond yield curve they come from.

        Read the components as shares of the curve's movement and the loadings as how each maturity moves with them: a
        large first component means most of the change is a parallel move, so a level hedge covers most of the risk,
        while a larger second or third share means the curve is changing shape. The shares come from the sample of
        changes in the window, so a different window gives different shares, and the signs are a convention rather than
        a direction of the market.

        For more information, see the following paper:

        - Litterman, R. and Scheinkman, J. (1991). "Common Factors Affecting Bond Returns."
          The Journal of Fixed Income, 1(1), 54-61.

        Also known as: PCA of the yield curve, level slope curvature, term structure factors.

        Args:
            country (str, optional): The country, see the government bond yield curve.
                Defaults to "United States".
            period (str, optional): The frequency of the curves. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            components (int, optional): The number of components, at least 1 and at most the number of
                maturities of the curve. Defaults to 3.
            changes (bool, optional): Whether to analyze the changes of the yields, the usual
                choice as yields themselves are not stationary, or their levels. Defaults to True.
            scores (bool, optional): Whether to return the value of every component per date
                (the scores) instead of the loadings. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The loadings per maturity and component, with the share of the
            variance each component explains as the last row, or the scores per date.

        Notes:
        - Maturities that are only published for part of the period (such as the 4-month Treasury bill from 2022)
          are left out, so that the analysis covers the full period.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2016-01-01', end_date='2025-12-31')

        fixedincome.get_yield_curve_principal_components(period='monthly')
        ```

        Which returns:

        | Maturity           |    PC1 |     PC2 |     PC3 |
        |:-------------------|-------:|--------:|--------:|
        | 1M                 | 0.1332 | -0.6209 |  0.3084 |
        | 3M                 | 0.1713 | -0.4809 |  0.1636 |
        | 6M                 | 0.225  | -0.3809 | -0.0592 |
        | 1Y                 | 0.2789 | -0.2545 | -0.2647 |
        | 2Y                 | 0.3538 | -0.0249 | -0.4383 |
        | 3Y                 | 0.3676 |  0.0701 | -0.3617 |
        | 5Y                 | 0.3733 |  0.1595 | -0.1347 |
        | 7Y                 | 0.3636 |  0.1907 |  0.0399 |
        | 10Y                | 0.3434 |  0.1972 |  0.2136 |
        | 20Y                | 0.3052 |  0.1888 |  0.4277 |
        | 30Y                | 0.2855 |  0.1773 |  0.4831 |
        | Explained Variance | 0.732  |  0.1938 |  0.0501 |
        """
        validate_window("components", components)
        curve = self._yield_curves(country, period)[country]

        # A maturity published for only part of the period would cut the analysis short,
        # as only the dates with every maturity can be used.
        coverage = curve.notna().sum()
        curve = curve.loc[:, coverage >= CURVE_COVERAGE * coverage.max()]
        # A curve of one maturity has no components whatever is asked, which the model reports.
        if 1 < curve.shape[1] < components:
            raise InvalidArgumentError(
                f"The {country} yield curve has {curve.shape[1]} maturities, so at most "
                f"{curve.shape[1]} components, not {components}. Please pass fewer components."
            )

        loadings, component_scores, explained = curve_model.get_principal_components(
            curve, components=components, changes=changes
        )

        if scores:
            result = component_scores
        else:
            result = pd.concat([loadings, explained.to_frame().T])
            result.index.name = "Maturity"

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @staticmethod
    def _continuous_short_rate(rates: pd.Series, country: str, label: str) -> pd.Series:
        """
        The yields of one maturity as continuously compounded rates, the short rate the
        Vasicek, CIR and Hull-White models describe, converted the way `_to_zero_coupon`
        converts the bills.

        Args:
            rates (pd.Series): The yields over time.
            country (str): The country, which sets the quote convention.
            label (str): The maturity label, such as "3M".

        Returns:
            pd.Series: The continuously compounded rates.
        """
        rates = rates.dropna()
        if country in ZERO_COUPON_CURVES:
            return rates
        maturity = curve_model.maturity_in_years(label)
        annual = curve_model.bill_yields_to_annual(
            np.full(len(rates), maturity),
            rates.to_numpy(dtype=float),
            COUPON_FREQUENCIES.get(country, 2),
            BILL_CONVENTIONS.get(country),
        )
        return pd.Series(np.log1p(annual), index=rates.index, name=rates.name)

    @handle_errors
    def get_term_premium(
        self,
        method: str = "acm",
        period: str = "daily",
        maturity_years: list[int] | str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the Treasury term premia: the extra yield investors demand for holding a
        long Treasury instead of rolling over short ones, daily for maturities of 1 to 10
        years from the model of Adrian, Crump and Moench (2013), which the Federal Reserve
        Bank of New York estimates from 1961, or from the three-factor model of Kim and
        Wright (2005), which the Federal Reserve Board estimates from 1990.

        The term premium is the part of a Treasury yield that compensates for bearing the risk that rates turn out
        differently over the bond's life; the rest is the average short rate investors expect over that time. The split
        tells whether a move in long yields comes from expected monetary policy or from compensation for risk, such as
        inflation and fiscal uncertainty. Neither part is observed: both are estimates of a term structure model, fitted
        to the zero-coupon Treasury curve of Gürkaynak, Sack and Wright (2007). Every rate is a continuously compounded
        zero-coupon rate, as the models are fitted to continuously compounded zero-coupon yields. The term premium is a
        model estimate rather than an observed price, and the models give different levels with similar movements, so a
        change over time is more informative than the level of either one.

        The Adrian-Crump-Moench Term Premium (ACM) comes from the affine term structure model of Adrian, Crump and
        Moench (2013), which the Federal Reserve Bank of New York publishes. Where affine models are usually fitted by
        maximum likelihood, a computationally demanding search, they estimate the model with linear regressions: a vector
        autoregression of five principal components of Treasury yields, a regression of the excess returns of bonds
        of many maturities on those factors and their innovations, and a cross-sectional regression that gives the
        market prices of risk. Setting those prices of risk to zero gives the risk-neutral yields, the yields if
        investors were indifferent to risk.

        The formula for the Adrian-Crump-Moench Term Premium is as follows:

        - Term Premium = Fitted Yield - Expected Short Rate

        Where the Fitted Yield is the model's continuously compounded zero-coupon yield of a maturity, close to the
        observed yield, and the Expected Short Rate the risk-neutral yield of the same maturity, the average short rate
        the model expects over the bond's life. A positive term premium means investors demand extra yield to hold the
        long bond, a negative one that they accept less, for instance when long bonds serve as a hedge against other
        risks or central bank purchases hold their yields down. The expected short rates come from the yields alone,
        so how a move in long yields splits into the two parts depends on how persistent the model finds the short
        rate.

        The Kim-Wright Term Premium comes from the three-factor arbitrage-free model of Kim and Wright (2005), which the
        Federal Reserve Board publishes. It is a Gaussian affine term structure model with three latent factors, fitted
        to the yields together with survey forecasts of the short rate. Those forecasts anchor the expected short rates
        to what forecasters expect, which a model fitted to yields alone pins down poorly, as the short rate is highly
        persistent.

        The formula for the Kim-Wright Term Premium is as follows:

        - Term Premium = Fitted Yield - Expected Short Rate

        Where the Fitted Yield is the model's continuously compounded zero-coupon yield of a maturity and the Expected
        Short Rate the risk-neutral yield of the same maturity, the average short rate the model expects over the
        bond's life. A positive term premium means investors demand extra yield to hold the long bond, a negative one
        that they accept less. Its expected short rates lean on the survey forecasts, so they follow the forecasters'
        views of the short rate, including their errors.

        For more information, see the following sources:

        - Adrian-Crump-Moench Term Premium: Adrian, T., Crump, R.K. and Moench, E. (2013). "Pricing the Term Structure
        with Linear Regressions." Journal of Financial Economics, 110(1), 110-138.
        https://doi.org/10.1016/j.jfineco.2013.04.009
        - Kim-Wright Term Premium: Kim, D.H. and Wright, J.H. (2005). "An Arbitrage-Free Three-Factor Term Structure
        Model and the Recent Behavior of Long-Term Yields and Distant-Horizon Forward Rates." Finance and Economics
        Discussion Series 2005-33, Federal Reserve Board.
        https://www.federalreserve.gov/pubs/feds/2005/200533/200533abs.html
        - Adrian-Crump-Moench Term Premium, Kim-Wright Term Premium: Gürkaynak, R.S., Sack, B. and Wright, J.H. (2007).
        "The U.S. Treasury Yield Curve: 1961 to the Present." Journal of Monetary Economics, 54(8), 2291-2304.

        Also known as:
        - Adrian-Crump-Moench Term Premium: ACM term premium, ACMTP, New York Fed term premium, Treasury term premium,
        bond risk premium
        - Kim-Wright Term Premium: KW term premium, Fed Board term premium, three-factor term premium

        Data source:
        - Federal Reserve Bank of New York, Treasury term premia of the Adrian, Crump and Moench model (ACMTermPremium):
          https://www.newyorkfed.org/research/data_indicators/term-premia-tabs
        - Federal Reserve Board, Three-factor nominal term structure model of Kim and Wright (feds200533):
          https://www.federalreserve.gov/data/three-factor-nominal-term-structure-model.htm

        Args:
            method (str, optional): The model. Options are: "acm" (Adrian-Crump-Moench Term Premium, from the Federal
                Reserve Bank of New York), "kim_wright" (Kim-Wright Term Premium, from the Federal Reserve Board).
                Defaults to "acm".
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            maturity_years (list[int] | str | None, optional): The maturities in years to keep,
                from 1 to 10, e.g. [2, 5, 10] (or "2,5,10"). Defaults to None, which keeps every
                maturity.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The rates, indexed by date with a column per component ("Term
            Premium", "Expected Short Rate" and "Fitted Yield") and maturity ("1Y" to "10Y").

        Notes:
        - Three components are returned per maturity: the "Term Premium", the "Expected Short Rate" (the risk-neutral
        yield) and the "Fitted Yield" of the model, which is their sum, each a continuously compounded zero-coupon rate
        as a decimal fraction (0.0067 for 0.67%).
        - Weekly and monthly periods take the last day of each period, matching the New York Fed's own month-end
        series.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-05-01', end_date='2026-10-31')

        term_premium = fixedincome.get_term_premium(period='monthly', maturity_years=[2, 5, 10])

        term_premium['Term Premium']
        ```

        Which returns:

        |         |     2Y |     5Y |    10Y |
        |:--------|-------:|-------:|-------:|
        | 2026-05 | 0.0011 | 0.003  | 0.0066 |
        | 2026-06 | 0.0004 | 0.0018 | 0.0051 |
        | 2026-07 | 0.0018 | 0.0043 | 0.0083 |
        | 2026-08 | 0.0015 | 0.0038 | 0.0076 |
        | 2026-09 | 0.0042 | 0.0057 | 0.0089 |
        | 2026-10 | 0.0024 | 0.0037 | 0.0068 |
        """
        check_option("method", method, ("acm", "kim_wright"))
        period = validate_period(period, ["daily", "weekly", "monthly"], "term premium")
        term_premium = resample_to_period(
            (
                frb_model.get_kim_wright_term_premium()
                if method == "kim_wright"
                else nyfed_model.get_term_premium()
            ),
            period,
        )

        if isinstance(maturity_years, str):
            maturity_years = [
                int(float(maturity))
                for maturity in maturity_years.split(",")
                if maturity.strip()
            ]
        if maturity_years is not None and not term_premium.empty:
            term_premium = term_premium.loc[
                :,
                term_premium.columns.get_level_values(1).isin(
                    [f"{maturity}Y" for maturity in maturity_years]
                ),
            ]

        return finalize_dataset(
            dataset=term_premium,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_federal_reserve_yield_curve(
        self,
        curve: str = "nominal",
        maturity_years: list[int] | str | None = None,
        period: str = "daily",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the US Treasury zero-coupon yield curve that the Federal Reserve Board fits every day with the method
        of Gürkaynak, Sack and Wright: the single rate that discounts a payment at each maturity, for the nominal curve
        from 1961 (maturities of 1 to 30 years) and the TIPS (real) curve from 1999 (2 to 20 years).

        The Federal Reserve Board's yield curve is the US Treasury zero-coupon curve the Board fits every day with
        the method of Gürkaynak, Sack and Wright (2007): the single rate that discounts a payment at each maturity,
        for the nominal curve from 1961 (maturities of 1 to 30 years) and the TIPS (real) curve from 1999 (2 to 20
        years, Gürkaynak, Sack and Wright, 2010).

        The Board fits the Svensson (1994) curve to the prices of off-the-run Treasury notes and bonds, leaving out
        bills and the most recently issued securities whose liquidity premium distorts their yields, so the curve
        is smooth and free of the quirks of single bonds. The real curve is fitted the same way to TIPS. Unlike a
        curve bootstrapped from the Treasury's par yields of the day, it has history back to 1961.

        The Board publishes the zero-coupon yields continuously compounded; they are returned annually compounded,
        like the other zero-coupon curves of the Finance Toolkit. The formula for the conversion is as follows:

        - Annually Compounded Yield = e^(Continuously Compounded Yield) - 1

        A curve is fitted only to the maturities the securities of the day span, so the longest maturities start
        later (the 10-year point in 1971, the 20-year point in 1981 and the 30-year point in 1985). The Board notes
        that the curves are a staff research product rather than an official statistical release.

        Read a point on the curve as the Board's fitted rate at that maturity, a smooth line through the prices of off-
        the-run securities, so it is the typical yield for that term and not the yield of any single bond. The longer
        maturities start later in the history, so compare them over the same dates. A gap between this curve and the
        Treasury par curve of the same day reflects the fitting choice and the liquidity of the newest bonds rather
        than a mispricing that could be traded.

        For more information, see the following sources:

        - Gürkaynak, R. S., Sack, B., & Wright, J. H. (2007). The U.S. Treasury Yield Curve: 1961 to the Present.
          Journal of Monetary Economics, 54(8), 2291-2304. https://doi.org/10.1016/j.jmoneco.2007.06.029
        - Gürkaynak, R. S., Sack, B., & Wright, J. H. (2010). The TIPS Yield Curve and Inflation Compensation.
          American Economic Journal: Macroeconomics, 2(1), 70-92. https://doi.org/10.1257/mac.2.1.70
        - Svensson, L. E. O. (1994). Estimating and Interpreting Forward Interest Rates: Sweden 1992-1994. NBER Working
          Paper 4871. https://doi.org/10.3386/w4871

        Also known as: GSW yield curve, Gürkaynak-Sack-Wright curve, Fed zero-coupon curve.

        Data source:
        - Federal Reserve Board, The U.S. Treasury Yield Curve: 1961 to the Present (feds200628):
          https://www.federalreserve.gov/data/nominal-yield-curve.htm
        - Federal Reserve Board, The TIPS Yield Curve and Inflation Compensation (feds200805):
          https://www.federalreserve.gov/data/tips-yield-curve-and-inflation-compensation.htm

        Args:
            curve (str, optional): The curve. Options are: "nominal" (Treasury notes and bonds), "real" (TIPS).
                Defaults to "nominal".
            maturity_years (list[int] | str | None, optional): The maturities in years to keep, from 1 to 30 for the
                nominal curve and 2 to 20 for the real curve, e.g. [2, 5, 10] (or "2,5,10"). Defaults to None, which
                keeps every maturity.
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The zero-coupon yields as decimals (annually compounded), indexed by date with a column per
            maturity in years.

        Notes:
        - The Board updates the files every week. Weekly and monthly periods take the curve on the last day of each
          period.
        - Related measures: the zero coupon curve, the Federal Reserve Svensson parameters.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-05-01', end_date='2026-10-31')

        fixedincome.get_federal_reserve_yield_curve(period='monthly', maturity_years=[1, 2, 5, 10, 20, 30])
        ```

        Which returns:

        |         |     1Y |     2Y |     5Y |    10Y |    20Y |    30Y |
        |:--------|-------:|-------:|-------:|-------:|-------:|-------:|
        | 2026-05 | 0.0395 | 0.0401 | 0.0423 | 0.0463 | 0.052  | 0.0532 |
        | 2026-06 | 0.0414 | 0.0415 | 0.0427 | 0.0459 | 0.0512 | 0.0521 |
        | 2026-07 | 0.0423 | 0.043  | 0.0454 | 0.0495 | 0.0551 | 0.0562 |
        | 2026-08 | 0.0428 | 0.0436 | 0.0458 | 0.0494 | 0.0544 | 0.056  |
        | 2026-09 | 0.0466 | 0.0496 | 0.0517 | 0.0543 | 0.0591 | 0.0583 |
        | 2026-10 | 0.0449 | 0.0465 | 0.0479 | 0.0506 | 0.0556 | 0.0554 |
        """
        check_option("curve", curve, tuple(frb_model.YIELD_CURVE_FILES))
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "Federal Reserve yield curve"
        )

        yield_curve = frb_model.get_gsw_yield_curve(curve).drop(
            columns=list(frb_model.SVENSSON_PARAMETERS.values())
        )
        yield_curve = resample_to_period(np.expm1(yield_curve), period)

        if maturity_years is not None:
            yield_curve = yield_curve[
                [
                    f"{maturity}Y"
                    for maturity in parse_maturities(maturity_years, [])
                    if f"{maturity}Y" in yield_curve.columns
                ]
            ]

        return finalize_dataset(
            dataset=yield_curve,
            indicator_name="Federal Reserve Yield Curve",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_federal_reserve_svensson_parameters(
        self,
        curve: str = "nominal",
        period: str = "daily",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the parameters of the Svensson curve that the Federal Reserve Board fits every day to US Treasury
        notes and bonds (from 1961) or to TIPS (from 1999) with the method of Gürkaynak, Sack and Wright: the level,
        slope and two curvatures that describe the whole yield curve of the day.

        The Federal Reserve Board fits a Svensson (1994) curve every day to US Treasury notes and bonds (from 1961)
        and to TIPS (from 1999) with the method of Gürkaynak, Sack and Wright, and publishes its parameters: the
        level, slope and two curvatures that describe the whole yield curve of the day. They give the continuously
        compounded zero-coupon yield at any maturity, also between and beyond the published maturities.

        Beta 0 is the level the yields tend to at long maturities, Beta $$0 + Beta$$ 1 the instantaneous short rate, and
        Beta 2 and Beta 3 the humps whose positions Tau 1 and Tau 2 set. Before the Board used the second hump (until
        1980 for the nominal curve and 2004 for the real curve), Beta 3 is zero or empty and Tau 2 empty: the
        Nelson-Siegel (1987) curve.

        The formula for the continuously compounded zero-coupon yield y at a maturity of m years is as follows:

        - y(m) = beta_0 + beta_1 * (1 - exp(-m / tau_1)) / (m / tau_1) + beta_2 * ((1 - exp(-m / tau_1)) /
          (m / tau_1) - exp(-m / tau_1)) + beta_3 * ((1 - exp(-m / tau_2)) / (m / tau_2) - exp(-m / tau_2))

        Where $$beta_0$$ to $$beta_3$$ are Beta 0 to Beta 3 and $$tau_1$$ and $$tau_2$$ are Tau 1 and Tau 2.

        When Tau 1 and Tau 2 are close, the two curvature loadings nearly coincide, so the fit can give Beta 2 and
        Beta 3 large values of opposite sign (with the level moving into Beta 1): the curve they describe, and the
        yields, are unaffected, but single parameters are then hard to read on their own. The Board notes that the
        parameters are a staff research product rather than an official statistical release.

        Read the parameters as a summary of one day's curve rather than as separate quantities: Beta 0 is the long-run
        level, Beta 0 plus Beta 1 the short rate, and Beta 2 and Beta 3 the humps. When the two taus are close, the
        humps can take large offsetting values while the curve stays ordinary, so compare the yields the parameters
        produce across days rather than any one parameter. Before the second hump was used, Beta 3 is empty, so a
        change in the number of parameters over time is a change in the model and not in the market.

        For more information, see the following sources:

        - Svensson, L. E. O. (1994). Estimating and Interpreting Forward Interest Rates: Sweden 1992-1994. NBER Working
          Paper 4871. https://doi.org/10.3386/w4871
        - Gürkaynak, R. S., Sack, B., & Wright, J. H. (2007). The U.S. Treasury Yield Curve: 1961 to the Present.
          Journal of Monetary Economics, 54(8), 2291-2304. https://doi.org/10.1016/j.jmoneco.2007.06.029
        - Gürkaynak, R. S., Sack, B., & Wright, J. H. (2010). The TIPS Yield Curve and Inflation Compensation.
          American Economic Journal: Macroeconomics, 2(1), 70-92. https://doi.org/10.1257/mac.2.1.70
        - Nelson, C. R., & Siegel, A. F. (1987). Parsimonious Modeling of Yield Curves. The Journal of Business, 60(4),
          473-489. https://doi.org/10.1086/296409

        Also known as: GSW parameters, Svensson parameters, Nelson-Siegel-Svensson betas, Fed yield curve factors.

        Data source:
        - Federal Reserve Board, The U.S. Treasury Yield Curve: 1961 to the Present (feds200628):
          https://www.federalreserve.gov/data/nominal-yield-curve.htm
        - Federal Reserve Board, The TIPS Yield Curve and Inflation Compensation (feds200805):
          https://www.federalreserve.gov/data/tips-yield-curve-and-inflation-compensation.htm

        Args:
            curve (str, optional): The curve. Options are: "nominal" (Treasury notes and bonds), "real" (TIPS).
                Defaults to "nominal".
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The betas as decimals (of a continuously compounded yield) and the taus in years, indexed by
            date with a column per parameter ("Beta 0" to "Beta 3", "Tau 1" and "Tau 2").

        Notes:
        - The yields of whole years, annually compounded, come from the Federal Reserve yield curve.
        - The Board updates the files every week. Weekly and monthly periods take the parameters of the last day of
          each period.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-05-01', end_date='2026-10-31')

        fixedincome.get_federal_reserve_svensson_parameters(period='monthly', rounding=6)
        ```

        Which returns:

        |         |   Beta 0 |   Beta 1 |    Beta 2 |   Beta 3 |    Tau 1 |   Tau 2 |
        |:--------|---------:|---------:|----------:|---------:|---------:|--------:|
        | 2026-05 |  1.4e-05 | 0.038272 | -4.754    | 4.86755  | 13.282   | 13.4591 |
        | 2026-06 |  0       | 0.0407   | -4.61953  | 4.72558  | 12.2529  | 12.4384 |
        | 2026-07 |  3.3e-05 | 0.040798 | -4.53542  | 4.65498  | 13.5322  | 13.72   |
        | 2026-08 |  2e-05   | 0.04118  | -3.5171   | 3.63592  | 16.3788  | 16.6299 |
        | 2026-09 |  0       | 0.039278 |  0.052703 | 0.170928 |  1.86455 | 15.7025 |
        | 2026-10 |  0       | 0.040536 |  0.039924 | 0.162458 |  2.03482 | 16.3773 |
        """
        check_option("curve", curve, tuple(frb_model.YIELD_CURVE_FILES))
        period = validate_period(
            period,
            ["daily", "weekly", "monthly"],
            "Federal Reserve Svensson parameters",
        )

        parameters = frb_model.get_gsw_yield_curve(curve)[
            list(frb_model.SVENSSON_PARAMETERS.values())
        ]

        return finalize_dataset(
            dataset=resample_to_period(parameters, period),
            indicator_name="Federal Reserve Svensson Parameters",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_eiopa_risk_free_rate(
        self,
        countries: list[str] | str | None = None,
        curve: str = "spot_no_va",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        maturity_years: list[int] | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the risk-free interest rate term structures the European Insurance and
        Occupational Pensions Authority (EIOPA) publishes monthly: the curves European
        insurers must discount their liabilities with under Solvency II.

        The risk-free interest rate term structures are the curves European insurers must discount their
        liabilities with under Solvency II, which the European Insurance and Occupational Pensions Authority
        (EIOPA) publishes monthly. They cover the euro and the currencies of every country of the European
        Economic Area, plus Switzerland, the United Kingdom, Australia, Canada, China, Colombia, Hong Kong,
        Japan, Taiwan and the United States, for maturities of 1 to 150 years.

        Every rate is an annually compounded spot rate, as Solvency II defines the term structure: a rate r
        discounts a payment in t years with $$(1 + r)^(-t)$$.

        Up to the last liquid point the curve follows market rates (for the euro, swap rates minus a credit
        risk adjustment); beyond it each curve converges to the ultimate forward rate (UFR), as Solvency II
        prescribes, so long maturities reflect the regulatory assumption more than market prices.

        Four curves are published: the basic spot curve, the spot curve with the volatility adjustment, and
        the basic curve after the upward and downward interest rate shocks of the Solvency II standard
        formula. Insurers that are allowed to apply the volatility adjustment discount with that curve, and
        the shocked curves give the interest rate risk capital requirement of the standard formula.

        Read a rate as the one the insurer discounts with, so a difference from a market curve at a long maturity
        reflects the ultimate forward rate rather than market pricing: beyond the last liquid point the curve is built
        toward the regulatory forward rate. Compare the basic and the volatility-adjusted curves at the same maturity
        to see what the adjustment adds, and read the shocked curves as the sensitivity that sets the interest rate
        capital, not as forecasts of rates.

        Also known as: Solvency II discount curve, EIOPA RFR, risk-free rate term structure,
        UFR curve.

        Data source:
        - EIOPA, Risk-free interest rate term structures (EIOPA_RFR_YYYYMMDD_Term_Structures):
          https://www.eiopa.europa.eu/tools-and-data/risk-free-interest-rate-term-structures_en

        Args:
            countries (list[str] | str | None, optional): The currencies or countries to include,
                as EIOPA names them, e.g. 'Euro Area', 'United Kingdom' or 'United States'.
                Defaults to None, which returns all of them.
            curve (str, optional): The curve. Options are: "spot_no_va" (the basic spot curve),
                "spot_with_va" (the spot curve with the volatility adjustment), "shock_up" (the
                basic curve after the upward shock), "shock_down" (the basic curve after the
                downward shock). Defaults to "spot_no_va".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            maturity_years (list[int] | None, optional): The maturities in years to keep, e.g.
                [1, 2, 5, 10, 20, 30] (or "1,2,5,10,20,30") for the key points of the curve. Defaults to None, which
                keeps every maturity from 1 to 150 years.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The rates, indexed by month with a column per currency or country and
            maturity ("1Y" to "150Y").

        Notes:
        - EIOPA ships the shocked worksheets as formulas without computed values, so they are computed with those
          formulas: upwards by the relative shock per maturity and at least one percentage point, downwards by the
          relative shock with negative rates left unchanged.
        - Every value is a decimal fraction (0.0358 for 3.58%), at the end of the month the release is for.
        - EIOPA's page links the releases from January 2023; each is a separate file, so only the months between the
          start and end date are downloaded, and a release is cached for a year since it does not change.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-07-01', end_date='2026-09-30')

        curves = fixedincome.get_eiopa_risk_free_rate(countries=['Euro Area', 'United Kingdom'])

        curves.loc[:, (slice(None), ['1Y', '10Y', '30Y', '60Y', '150Y'])]
        ```

        Which returns:

        |         |   Euro Area 1Y        |   United Kingdom 1Y        |   Euro Area 10Y        |   United Kingdom 10Y        |   Euro Area 30Y        |   United Kingdom 30Y        |   Euro Area 60Y        |   United Kingdom 60Y        |   Euro Area 150Y        |   United Kingdom 150Y        |
        |:--------|----------------------:|---------------------------:|-----------------------:|----------------------------:|-----------------------:|----------------------------:|-----------------------:|----------------------------:|------------------------:|-----------------------------:|
        | 2026-07 |                0.0283 |                     0.0415 |                 0.0316 |                      0.0468 |                 0.0337 |                      0.0518 |                 0.0335 |                      0.0443 |                  0.0332 |                       0.0375 |
        | 2026-09 |                0.0327 |                     0.0445 |                 0.0358 |                      0.0501 |                 0.0351 |                      0.0533 |                 0.0342 |                      0.0447 |                  0.0335 |                       0.0376 |
        """
        check_option(
            "curve", curve, {**eiopa_model.CURVES, **eiopa_model.SHOCKED_CURVES}
        )
        if countries is not None and not isinstance(countries, str | list | tuple):
            raise TypeError(
                "The countries must be a name or a list of names, such as 'Euro Area' or "
                f"['Euro Area', 'Japan'], not a {type(countries).__name__} ({countries!r})."
            )

        term_structures = eiopa_model.get_risk_free_rate_term_structures(
            curve, self._start_date, self._end_date
        )

        if countries is not None and not term_structures.empty:
            requested = [countries] if isinstance(countries, str) else list(countries)
            available = list(dict.fromkeys(term_structures.columns.get_level_values(0)))

            if unknown := [name for name in requested if name not in available]:
                logger.warning(
                    "EIOPA publishes no risk-free rates for %s. It covers %s.",
                    ", ".join(unknown),
                    ", ".join(available),
                )

            term_structures = term_structures.loc[
                :, term_structures.columns.get_level_values(0).isin(requested)
            ]

        if isinstance(maturity_years, str):
            maturity_years = [
                int(float(maturity))
                for maturity in maturity_years.split(",")
                if maturity.strip()
            ]
        if maturity_years is not None:
            # 150 maturities per country and month are rarely all needed.
            term_structures = term_structures.loc[
                :,
                term_structures.columns.get_level_values(1).isin(
                    [f"{maturity}Y" for maturity in maturity_years]
                ),
            ]

        return finalize_dataset(
            dataset=term_structures,
            indicator_name="EIOPA Risk-Free Rate",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_eiopa_symmetric_adjustment(
        self,
        period: str = "daily",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the symmetric adjustment of the equity capital charge of Solvency II: how
        much the "equity dampener" EIOPA publishes, daily from 1991, raises or lowers the
        equity charges of the standard formula.

        The symmetric adjustment, or "equity dampener", is the amount by which the equity capital charges of the
        Solvency II standard formula are raised or lowered. EIOPA publishes it daily from 1991. It answers how much
        capital a European insurer has to hold against its equity investments at a given moment, and it is
        counter-cyclical by design: after a fall in equity prices it lowers the charge, so insurers are not forced to
        sell into a falling market.

        Article 172 of the Solvency II Delegated Regulation defines it from an equity index EIOPA computes from a basket
        of stock market indices:

        - Symmetric Adjustment = 1 / 2 * ((CI - AI) / AI - 0.08)

        Where CI is the current level of the index and AI the average of its daily levels over the last 36 months. The
        adjustment is capped at -0.1 and +0.1, so it raises the charge when equity prices are above their three-year
        average (by more than the 8% the formula allows for) and lowers it when they are below. With the risk-free rate
        term structures it completes the market inputs of the standard formula's market risk module.

        The formula for the equity charges is as follows:

        - Equity Charge_1 = 0.39 + Symmetric Adjustment
        - Equity Charge_2 = 0.49 + Symmetric Adjustment

        Where $$Equity Charge_1$$ is the charge of type 1 equities, listed in the EEA or OECD, and $$Equity Charge_2$$
        that of type 2, the other equities, both as a decimal of the value of the holdings. All values are decimals: an
        adjustment of -0.05 lowers a type 1 charge to 0.34.

        A positive adjustment follows a rally above the three-year average and raises the capital insurers need for the
        same equities; a negative one follows a fall and frees capital. Read it with the EIOPA risk-free rates, the
        other market input of the standard formula, to see how the market moved the capital requirements of insurers.

        The adjustment applies only to insurers on the standard formula, not to those with an approved internal model,
        and only to the equity risk charge, with other charges (such as for strategic participations or long-term equity
        investments) set differently. It is based on one index for all of Europe, so it moves with the broad market
        rather than with an insurer's own holdings. As a three-year average, AI lags: after a long rally the adjustment
        stays positive even when prices have started to fall.

        For more information, see the following source:

        - European Union, Commission Delegated Regulation (EU) 2015/35 (Solvency II), Article 172:
          https://eur-lex.europa.eu/eli/reg_del/2015/35/oj

        Also known as: equity dampener, symmetric adjustment, Solvency II equity charge.

        Data source:
        - EIOPA, Symmetric adjustment of the equity capital charge (EIOPA_symmetric_adjustment):
          https://www.eiopa.europa.eu/tools-and-data/symmetric-adjustment-equity-capital-charge_en

        Args:
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The symmetric adjustment and the type 1 and type 2 equity charges,
            indexed by date.

        Notes:
        - Every value is a decimal fraction (0.0771 for 7.71%). Weekly and monthly periods take the value on the last
          day of each period, which is the value insurers apply at that reporting date.
        - Related measures: the EIOPA risk-free rate.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-04-01', end_date='2026-09-30')

        fixedincome.get_eiopa_symmetric_adjustment(period='monthly')
        ```

        Which returns:

        |         |   Symmetric Adjustment |   Type 1 Equity Charge |   Type 2 Equity Charge |
        |:--------|-----------------------:|-----------------------:|-----------------------:|
        | 2026-04 |                 0.0767 |                 0.4667 |                 0.5667 |
        | 2026-05 |                 0.0868 |                 0.4768 |                 0.5768 |
        | 2026-06 |                 0.0894 |                 0.4794 |                 0.5794 |
        | 2026-07 |                 0.0951 |                 0.4851 |                 0.5851 |
        | 2026-08 |                 0.0938 |                 0.4838 |                 0.5838 |
        | 2026-09 |                 0.0771 |                 0.4671 |                 0.5671 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "EIOPA symmetric adjustment"
        )
        symmetric_adjustment = resample_to_period(
            eiopa_model.get_symmetric_adjustment(), period
        )
        if not symmetric_adjustment.empty:
            symmetric_adjustment.index.name = None

        return finalize_dataset(
            dataset=symmetric_adjustment,
            indicator_name="EIOPA Symmetric Adjustment",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_bank_of_england_yield_curve(
        self,
        curve: str = "nominal",
        period: str = "daily",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the UK yield curves the Bank of England estimates daily from 1985: the
        spot rates of UK government bonds (gilts) and of overnight index swaps on SONIA
        (OIS, from 2009), for maturities from 0.5 years to 40 years (25 years for OIS).

        The Bank of England's yield curves are the UK spot curves the Bank estimates daily from 1985: the zero-coupon
        rates of UK government bonds (gilts) and of overnight index swaps on SONIA (OIS, from 2009), for maturities from
        0.5 years to 40 years (25 years for OIS). Unlike the par yields of 5, 10 and 20 years of the government bond
        yield curve, they cover the full range of maturities with history back to 1985. They answer what the UK
        government, and the market for overnight rates, pay for money over every horizon, the curves for discounting
        sterling cash flows.

        The Bank fits each curve with the variable roughness penalty spline of Anderson and Sleath (2001), a smoothing
        spline after Waggoner (1997) that is allowed to bend more at the short end, where the market prices in policy
        rate moves, than at the long end, where a smooth curve is expected. The nominal curve is fitted to the prices of
        conventional gilts, the OIS curve to SONIA overnight index swap rates. The curves can be chosen daily, weekly or
        monthly, the last value of each period.

        The Bank of England publishes them continuously compounded, and they are returned that way: a spot rate r
        discounts a payment in t years with the formula:

        - Discount Factor = exp(-r * t)

        A rising curve means longer borrowing costs more, usually because the market expects higher rates or asks a term
        premium; an inverted short end that the market expects the Bank to cut rates. The gap between the gilt and the
        OIS curve shows the price of gilts compared with the expected policy rate, which moves with the supply of and
        demand for gilts. The real and the implied inflation curves of the Bank, in the economics module, split the
        nominal curve into its real rate and its inflation compensation.

        Fitted curves are smooth by design, so individual gilts trade above or below them, and the fit is least reliable
        at the ends: at the shortest maturities, where few gilts exist, and at the longest, beyond the last bonds.
        Continuous compounding gives slightly lower numbers than the annual or semi-annual yields of gilts quoted in the
        market, so convert before comparing. The OIS curve is the closer one to a risk-free rate, the gilt curve
        includes the supply and convenience of government bonds.

        For more information, see the following sources:

        - Anderson, N. and Sleath, J. (2001). "New Estimates of the UK Real and Nominal Yield Curves." Bank of England
          Working Paper No. 126.
          https://www.bankofengland.co.uk/working-paper/2001/new-estimates-of-the-uk-real-and-nominal-yield-curves
        - Waggoner, D.F. (1997). "Spline Methods for Extracting Interest Rate Curves from Coupon Bond Prices." Federal
          Reserve Bank of Atlanta Working Paper 97-10.

        Also known as: gilt curve, UK spot curve, SONIA OIS curve.

        Data source:
        - Bank of England, UK nominal government liability and OIS spot curves (glcnominalddata, oisddata):
          https://www.bankofengland.co.uk/statistics/yield-curves

        Args:
            curve (str, optional): The curve. Options are: "nominal" (the gilt spot curve), "ois" (the
                SONIA overnight index swap spot curve). Defaults to "nominal".
            period (str, optional): The frequency of the data. Options are: "daily", "weekly", "monthly". Defaults to
                "daily".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The spot rates as decimals, indexed by date with a column per
            maturity in years, in steps of half a year.

        Notes:
        - The par yields come from the government bond yield curve. The Bank of England's real and implied
          inflation curves are part of `economics.get_real_yield_curve` and
          `economics.get_breakeven_inflation_expectations` for the United Kingdom.
        - The archive is a set of large files, of which only those covering the requested years are read, and they
          are cached since past years do not change. Weekly and monthly periods take the curve on the last day of
          each period.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-04-01', end_date='2026-09-30')

        fixedincome.get_bank_of_england_yield_curve(period='monthly')[
            ['1Y', '3Y', '5Y', '10Y', '20Y', '30Y']
        ]
        ```

        Which returns:

        |         |     1Y |     3Y |     5Y |    10Y |    20Y |    30Y |
        |:--------|-------:|-------:|-------:|-------:|-------:|-------:|
        | 2026-04 | 0.0426 | 0.0433 | 0.0447 | 0.0506 | 0.0573 | 0.0581 |
        | 2026-05 | 0.0403 | 0.0414 | 0.043  | 0.0486 | 0.0555 | 0.0563 |
        | 2026-06 | 0.0402 | 0.041  | 0.0427 | 0.0483 | 0.0552 | 0.0561 |
        | 2026-07 | 0.0417 | 0.0438 | 0.0456 | 0.051  | 0.058  | 0.0589 |
        | 2026-08 | 0.0418 | 0.0441 | 0.046  | 0.0514 | 0.0582 | 0.0591 |
        | 2026-09 | 0.0442 | 0.0478 | 0.0494 | 0.054  | 0.0598 | 0.06   |
        """
        if curve in ("real", "inflation"):
            raise InvalidArgumentError(
                f"The {curve} curve of the Bank of England is part of economics."
                + (
                    "get_real_yield_curve"
                    if curve == "real"
                    else "get_breakeven_inflation_expectations"
                )
                + "(countries='United Kingdom')."
            )
        check_option("curve", curve, ("nominal", "ois"))
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "Bank of England yield curve"
        )

        spot_curve = resample_to_period(
            boe_model.get_spot_curve(
                curve, buffered_start_date(self._start_date, period), self._end_date
            ),
            period,
        )

        return finalize_dataset(
            dataset=spot_curve,
            indicator_name="Bank of England Yield Curve",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )
