"""Credit Module"""

__docformat__ = "google"

import functools
from datetime import datetime, timedelta

import pandas as pd

from financetoolkit import helpers
from financetoolkit.economics.helpers import (
    average_monthly_index,
    buffered_start_date,
    resample_to_period,
    validate_period,
)
from financetoolkit.economics.sources import (
    ecb_model as economics_ecb_model,
    frb_model,
)
from financetoolkit.fixedincome.credit import cds_model, credit_curve_model
from financetoolkit.fixedincome.helpers import maturity_label, parse_maturities
from financetoolkit.fixedincome.short_rates import short_rate_model
from financetoolkit.fixedincome.sources import (
    bundesbank_model,
    esma_model,
    fred_model,
    hqm_model,
    rba_model,
)
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding, finalize_dataset

# ruff: noqa: E501

logger = logger_model.get_logger()

# The maturity in years each ICE BofA US Corporate maturity bucket is taken at: its middle,
# and 20 years for the open-ended 15+ years bucket.
ICE_BOFA_BUCKET_MATURITIES = {
    "1-3 Years": 2,
    "3-5 Years": 4,
    "5-7 Years": 6,
    "7-10 Years": 8.5,
    "10-15 Years": 12.5,
    "15+ Years": 20,
}

# The maturity of the par bond a rating index's single spread is read as; its flat hazard
# rate moves by less than 0.2% between 5 and 10 years.
ICE_BOFA_RATING_MATURITY = 7

DEFAULT_SURVIVAL_HORIZONS = (1, 2, 3, 5, 7, 10, 15, 20, 30)
DEFAULT_CDS_TENORS = (1, 3, 5, 7, 10)


@filter_shown_columns
@track_sources
class CreditFixedIncome:
    """
    Credit: ICE BofA corporate bond indices, HQM and Moody's corporate yields, corporate bond yields by country, rating transitions, default rates, implied default probabilities, survival curves, CDS-equivalent spreads, the excess bond premium, corporate borrowing costs and the financial stress index.
    """

    @handle_errors
    def get_ice_bofa_option_adjusted_spread(
        self,
        maturity: bool = True,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the ICE BofA Option-Adjusted Spreads (OASs): the extra yield that US corporate bonds of a given
        maturity or rating category pay over a spot Treasury curve once their embedded options are taken out, the
        compensation investors demand for credit risk.

        The ICE BofA Option-Adjusted Spreads (OASs) are the spreads of the ICE BofA US corporate bond indices over the
        spot Treasury curve, per maturity and per rating category. They measure the extra yield investors demand for the
        credit risk of corporate bonds once the embedded options are taken out.

        ICE Data Indices calculates the ICE BofA Option-Adjusted Spreads and FRED (Federal Reserve Bank of St. Louis)
        republishes them. The spreads are semi-annually compounded, as decimals.

        The Option-Adjusted Spread (OAS) of a bond is the constant spread over the Treasury curve at which a model of its
        embedded options, discounting its possible cash flows, reproduces the bond's market price.

        A spread is the corporate credit compensation over Treasuries in that rating or maturity bucket, so a wider
        value means investors ask more for that risk. It is not the yield gap of any one bond, and the buckets' members
        change, so a jump can come from a changed index as well as from a changed market. Compare the buckets with each
        other and over time rather than reading a single level as cheap or expensive.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate and High Yield Index Option-Adjusted Spread by
          rating (BAMLC0A1CAAA, BAMLC0A2CAA, BAMLC0A3CA, BAMLC0A4CBBB, BAMLH0A1HYBB, BAMLH0A2HYB, BAMLH0A3HYC):
          https://fred.stlouisfed.org/series/BAMLC0A4CBBB
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate Index Option-Adjusted Spread by maturity
          (BAMLC1A0C13Y, BAMLC2A0C35Y, BAMLC3A0C57Y, BAMLC4A0C710Y, BAMLC7A0C1015Y, BAMLC8A0C15PY):
          https://fred.stlouisfed.org/series/BAMLC1A0C13Y

        Args:
            maturity (bool, optional): Whether to return the maturity option adjusted spread or the rating option adjusted spread.
                Defaults to True (by maturity).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            ICE licenses only the most recent three years of every ICE BofA series to FRED. A
            `start_date` earlier than that returns fewer rows rather than an error, and the example
            below falls out of that window over time. Go to the ICE source directly for longer
            histories.

            - ICE adds the option-adjusted spread to the semi-annually compounded forward rates of the Treasury curve (ICE
              Bond Index Methodologies), so it is a semi-annually compounded spread. The option-adjusted spread of an
              index is the average of the spreads of its bonds, weighted by their market value.

        Returns:
            pd.DataFrame: A DataFrame containing the Option Adjusted Spread as decimal fractions, like
            every other rate. The FRED series are published in percent and are divided by 100 here, so
            a 0.77% (77 basis point) spread is returned as 0.0077.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(
            start_date='2024-01-01',
            end_date='2024-01-15',
        )

        fixedincome.get_ice_bofa_option_adjusted_spread()
        ```

        Which returns:

        | Date       |   1-3 Years |   3-5 Years |   5-7 Years |   7-10 Years |   10-15 Years |   15+ Years |
        |:-----------|------------:|------------:|------------:|-------------:|--------------:|------------:|
        | 2024-01-01 |             |             |             |              |               |             |
        | 2024-01-02 |      0.0078 |      0.0095 |      0.0109 |       0.0128 |        0.0133 |      0.0119 |
        | 2024-01-03 |      0.008  |      0.0098 |      0.0113 |       0.0133 |        0.0136 |      0.0122 |
        | 2024-01-04 |      0.008  |      0.0098 |      0.0112 |       0.0133 |        0.0135 |      0.0122 |
        | 2024-01-05 |      0.008  |      0.0098 |      0.0112 |       0.0132 |        0.0134 |      0.0121 |
        | 2024-01-08 |      0.0079 |      0.0098 |      0.0112 |       0.0132 |        0.0134 |      0.012  |
        | 2024-01-09 |      0.0078 |      0.0096 |      0.011  |       0.013  |        0.0131 |      0.0117 |
        | 2024-01-10 |      0.0077 |      0.0094 |      0.0108 |       0.0128 |        0.0128 |      0.0113 |
        | 2024-01-11 |      0.0075 |      0.0094 |      0.0107 |       0.0128 |        0.0127 |      0.0113 |
        | 2024-01-12 |      0.0074 |      0.0094 |      0.0107 |       0.0128 |        0.0126 |      0.0112 |
        | 2024-01-15 |      0.0074 |      0.0094 |      0.0107 |       0.0128 |        0.0125 |      0.0111 |
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")

        option_adjusted_spread = (
            fred_model.get_maturity_option_adjusted_spread(
                self._start_date, self._end_date, self._fred_api_key
            )
            if maturity
            else fred_model.get_rating_option_adjusted_spread(
                self._start_date, self._end_date, self._fred_api_key
            )
        )

        return finalize_dataset(
            dataset=option_adjusted_spread,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_ice_bofa_effective_yield(
        self,
        maturity: bool = True,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the effective yield of the ICE BofA Indices: the yield that US corporate bonds of a given maturity
        or rating category pay, an index of the cost of corporate borrowing.

        The effective yield of an ICE BofA index is the yield of the US corporate bonds of a given maturity or rating
        category as a whole, an index of the cost of corporate borrowing. It answers what companies of a given credit
        quality pay to borrow in the bond market, and what an investor locks in by buying the market today, before
        defaults.

        ICE Data Indices calculates the ICE BofA effective yields and FRED (Federal Reserve Bank of St. Louis)
        republishes them.

        The formula for the effective yield is as follows:

        - Effective Yield = sum(i=1..N, w_i * y_i)

        Where $$y_i$$ is the yield of each of the N bonds in the index and $$w_i$$ its weight by market capitalisation, so
        it is an index-level yield of the corporate bond market segment rather than a statistic derived from any single
        bond's coupon. The yields are decimals and compound semi-annually, like Treasury yields.

        The effective yield moves with Treasury yields and with credit spreads: the option-adjusted spread of the same
        indices is the part above Treasuries, so a rise in the effective yield with an unchanged spread is a rate move,
        and one with a widening spread is a credit move. The higher the rating, the closer the yield to Treasuries; the
        gap between BBB and BB marks the step from investment grade to high yield, which many investors cannot cross.

        For more information, see the following sources:

        - ICE Data Indices, Bond Index Methodologies (downloadable from the index platform): https://indices.ice.com/
        - Elton, E.J., Gruber, M.J., Agrawal, D. and Mann, C. (2001). "Explaining the Rate Spread on Corporate Bonds."
          The Journal of Finance, 56(1), 247-277.
          https://doi.org/10.1111/0022-1082.00324

        Also known as: ICE BofA corporate bond yield, credit yield.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate and High Yield Index Effective Yield by rating
          (BAMLC0A1CAAAEY, BAMLC0A2CAAEY, BAMLC0A3CAEY, BAMLC0A4CBBBEY, BAMLH0A1HYBBEY, BAMLH0A2HYBEY, BAMLH0A3HYCEY):
          https://fred.stlouisfed.org/series/BAMLC0A4CBBBEY
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate Index Effective Yield by maturity
          (BAMLC1A0C13YEY, BAMLC2A0C35YEY, BAMLC3A0C57YEY, BAMLC4A0C710YEY, BAMLC7A0C1015YEY, BAMLC8A0C15PYEY):
          https://fred.stlouisfed.org/series/BAMLC1A0C13YEY

        Args:
            maturity (bool, optional): Whether to return the maturity effective yield or the rating effective yield.
                Defaults to True (by maturity).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            ICE licenses only the most recent three years of every ICE BofA series to FRED. A
            `start_date` earlier than that returns fewer rows rather than an error, and the example
            below falls out of that window over time. Go to the ICE source directly for longer
            histories.
        - When the last calendar day of the month takes place on the weekend, weekend observations will occur as a
          result of month ending accrued interest adjustments.
        - The FRED series are published in percent and are converted to decimals, so a 5.40% BBB index yield is
          returned as 0.054.
        - For the yield of a single bond, see the "Yield to Maturity" of the bond statistics.
        - A yield is not an expected return: defaults and downgrades take part of it, the more so the lower the rating,
          and Elton, Gruber, Agrawal and Mann (2001) find that expected default losses explain only a small part of
          corporate spreads, with taxes and a risk premium making up most of the rest. For callable bonds, common in
          high yield, the yield to worst of the same indices is the more conservative figure. The index changes
          composition every month as bonds enter and leave, so a change in yield can come from a change in its maturity
          or rating mix.
        - The ICE BofA investment grade indices hold US dollar corporate bonds publicly issued in the US domestic market
          with an investment grade rating, based on the average of Moody's, S&P and Fitch, at least one year to final
          maturity, a fixed coupon schedule and a minimum amount outstanding; the high yield indices those rated below
          investment grade. The ICE BofA maturity indices split the investment grade index by remaining maturity (1-3,
          3-5, 5-7, 7-10, 10-15 and more than 15 years), the rating indices by rating (AAA, AA, A and BBB, and for high
          yield BB, B and CCC and lower).
        - ICE states the yield of each bond in conventional terms, compounded at the bond's coupon frequency (ICE Bond
          Index Methodologies): twice a year for the US indices, so their effective yields compound semi-annually like
          Treasury yields.

        Returns:
            pd.DataFrame: A DataFrame containing the ICE BofA Effective Yield

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(
            start_date='2024-01-01',
            end_date='2024-01-15',
        )

        fixedincome.get_ice_bofa_effective_yield(maturity=False)
        ```

        Which returns:

        | Date       |      AAA |       AA |        A |      BBB |       BB |        B |      CCC |
        |:-----------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
        | 2024-01-01 |          |          |          |          |          |          |          |
        | 2024-01-02 |   0.0459 |   0.0473 |   0.0509 |   0.0543 |   0.0622 |   0.0763 |   0.1333 |
        | 2024-01-03 |   0.0459 |   0.0474 |   0.051  |   0.0544 |   0.0634 |   0.0779 |   0.1358 |
        | 2024-01-04 |   0.0466 |   0.0481 |   0.0518 |   0.0551 |   0.0639 |   0.0784 |   0.1367 |
        | 2024-01-05 |   0.047  |   0.0485 |   0.0521 |   0.0554 |   0.0641 |   0.0787 |   0.137  |
        | 2024-01-08 |   0.0465 |   0.0481 |   0.0517 |   0.055  |   0.0633 |   0.0776 |   0.1365 |
        | 2024-01-09 |   0.0464 |   0.048  |   0.0516 |   0.0548 |   0.0629 |   0.0771 |   0.1359 |
        | 2024-01-10 |   0.0464 |   0.048  |   0.0515 |   0.0547 |   0.0622 |   0.0762 |   0.1351 |
        | 2024-01-11 |   0.0456 |   0.0472 |   0.0507 |   0.054  |   0.0619 |   0.076  |   0.1344 |
        | 2024-01-12 |   0.0451 |   0.0467 |   0.0502 |   0.0534 |   0.0613 |   0.0753 |   0.1338 |
        | 2024-01-15 |   0.0451 |   0.0467 |   0.0501 |   0.0533 |   0.0611 |   0.0751 |   0.1328 |
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")

        effective_yield = (
            fred_model.get_maturity_effective_yield(
                self._start_date, self._end_date, self._fred_api_key
            )
            if maturity
            else fred_model.get_rating_effective_yield(
                self._start_date, self._end_date, self._fred_api_key
            )
        )

        return finalize_dataset(
            dataset=effective_yield,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_ice_bofa_total_return(
        self,
        maturity: bool = True,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the total return of the ICE BofA Indices: the gain of holding US corporate bonds of a given
        maturity or rating category, coupons and price changes included.

        The total return of an ICE BofA index is the gain of holding the US corporate bonds of a given maturity or
        rating category, coupons and price changes included, as an index value. It answers what an investor in the
        corporate bond market earned, the number to compare with the returns of stocks, Treasuries or a bond fund.

        ICE Data Indices calculates the ICE BofA total return indices and FRED (Federal Reserve Bank of St. Louis)
        republishes them.

        The formula for the total return index is as follows:

        - Index_t = Index_{t-1} * (1 + Return_t)

        Where $$Return_t$$ is the total return of the bonds in the index on day t: the change in their prices plus the
        coupons and accrued interest earned, weighted by market value. The return over any period is the ratio of the
        index values at its end and start minus 1.

        For a bond index the total return combines the coupons with the changes in the bonds' prices. Over long periods
        the coupons dominate; over months the price changes do, which come from moves in Treasury yields (a longer
        maturity index reacts more, through its duration) and in credit spreads (a lower rated index reacts more).
        Compare the rating indices with each other to see the reward for credit risk, and with Treasury returns of the
        same duration to separate it from the interest rate effect.

        For more information, see the following source:

        - ICE Data Indices, Bond Index Methodologies (downloadable from the index platform): https://indices.ice.com/

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate and High Yield Index Total Return Index Value
          by rating (BAMLCC0A1AAATRIV, BAMLCC0A2AATRIV, BAMLCC0A3ATRIV, BAMLCC0A4BBBTRIV, BAMLHYH0A1BBTRIV,
          BAMLHYH0A2BTRIV, BAMLHYH0A3CMTRIV):
          https://fred.stlouisfed.org/series/BAMLCC0A4BBBTRIV
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate Index Total Return Index Value by maturity
          (BAMLCC1A013YTRIV, BAMLCC2A035YTRIV, BAMLCC3A057YTRIV, BAMLCC4A0710YTRIV, BAMLCC7A01015YTRIV,
          BAMLCC8A015PYTRIV):
          https://fred.stlouisfed.org/series/BAMLCC1A013YTRIV

        Args:
            maturity (bool, optional): Whether to return the maturity total return or the rating total return.
                Defaults to True (by maturity).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            ICE licenses only the most recent three years of every ICE BofA series to FRED. A
            `start_date` earlier than that returns fewer rows rather than an error, and the example
            below falls out of that window over time. Go to the ICE source directly for longer
            histories.
        - When the last calendar day of the month takes place on the weekend, weekend observations will occur as a
          result of month ending accrued interest adjustments.
        - An ICE BofA index is not investable at no cost: a fund that tracks it pays transaction costs and fees, and
          corporate bonds are expensive to trade, so fund returns fall short of the index. Bonds leave the index when
          they are downgraded out of their rating category or fall below a year to maturity, so a rating index sells its
          fallen angels after their price has already dropped, which lowers its return compared with holding the bonds.
          The index values are levels, comparable only as returns over the same dates.
        - The ICE BofA investment grade indices hold US dollar corporate bonds publicly issued in the US domestic market
          with an investment grade rating, based on the average of Moody's, S&P and Fitch, at least one year to final
          maturity, a fixed coupon schedule and a minimum amount outstanding; the high yield indices hold those rated
          below investment grade, by rating category. The bonds are weighted by their market value and the index is
          rebalanced at the end of every month, with coupons received during the month held as cash until then. The
          maturity indices split the investment grade index by remaining maturity (1-3, 3-5, 5-7, 7-10, 10-15 and more
          than 15 years), the rating indices split it by rating (AAA, AA, A and BBB, and for high yield BB, B and CCC and
          lower).

        Returns:
            pd.DataFrame: A DataFrame containing the ICE BofA Total Return, as an index level rather
            than a rate of return. It is not rescaled, since the FRED series' unit is already an index.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(
            start_date='2024-01-01',
            end_date='2024-01-15',
        )

        fixedincome.get_ice_bofa_total_return(maturity=True)
        ```

        Which returns:

        | Date       |   1-3 Years |   3-5 Years |   5-7 Years |   7-10 Years |   10-15 Years |   15+ Years |
        |:-----------|------------:|------------:|------------:|-------------:|--------------:|------------:|
        | 2024-01-01 |             |             |             |              |               |             |
        | 2024-01-02 |     1912.73 |     2484.25 |      807.62 |       584.32 |       4193.7  |     4343.71 |
        | 2024-01-03 |     1912.18 |     2483.95 |      807.54 |       583.84 |       4194.39 |     4339.07 |
        | 2024-01-04 |     1910.86 |     2477.9  |      804.35 |       580.42 |       4163.24 |     4289.24 |
        | 2024-01-05 |     1910.86 |     2475.75 |      802.82 |       578.73 |       4148.31 |     4262.52 |
        | 2024-01-08 |     1912.48 |     2480.39 |      804.97 |       580.71 |       4167.04 |     4302.16 |
        | 2024-01-09 |     1913.5  |     2482.27 |      805.72 |       581.26 |       4173.04 |     4303.34 |
        | 2024-01-10 |     1914.12 |     2483.6  |      806.21 |       581.29 |       4175.16 |     4304.82 |
        | 2024-01-11 |     1918.28 |     2492.25 |      809.94 |       583.92 |       4200.49 |     4330.72 |
        | 2024-01-12 |     1922.1  |     2498.89 |      812.41 |       585.2  |       4213.47 |     4338.43 |
        | 2024-01-15 |     1922.67 |     2499.76 |      812.67 |       585.41 |       4215.34 |     4340.24 |
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")

        total_return = (
            fred_model.get_maturity_total_return(
                self._start_date, self._end_date, self._fred_api_key
            )
            if maturity
            else fred_model.get_rating_total_return(
                self._start_date, self._end_date, self._fred_api_key
            )
        )

        return finalize_dataset(
            dataset=total_return,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_ice_bofa_yield_to_worst(
        self,
        maturity: bool = True,
        rounding: int | None = None,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the semi-annual yield to worst of the ICE BofA Indices: the lowest yield US corporate bonds of a
        given maturity or rating category pay if their issuers redeem them at the least favourable moment for
        investors.

        The yield to worst of an ICE BofA index is the lowest yield the US corporate bonds of a given maturity or rating
        category pay, short of a default, if their issuers redeem them at the least favourable moment for investors. It
        answers what an investor can count on at the least, given that issuers call their bonds when refinancing is
        cheaper.

        ICE Data Indices calculates the ICE BofA yields to worst and FRED (Federal Reserve Bank of St. Louis)
        republishes them.

        The formula for the yield to worst of a bond is as follows:

        - Yield to Worst = min(Yield to Maturity, Yield to Call)

        Where the Yield to Call is the yield if the issuer redeems the bond at each date and price its call schedule
        allows, the lowest of them counting. The index yield to worst is the market-value weighted average over the bonds
        in the index.

        US corporate bonds pay their coupons twice a year, and the series state every index in the same semi-annual
        terms, so the yields are compounded twice a year, as decimals.

        For an index of mostly non-callable bonds, as investment grade indices largely are, the yield to worst is almost
        the same as the effective yield. For high yield, where most bonds are callable, it is lower, as a bond trading
        above its call price is expected to be called and its yield is capped there; the gap widens when yields fall and
        bonds rise above their call prices. Compare the yield to worst with the effective yield of the same index to see
        how much call risk the index carries, and with the yield of Treasuries of a similar maturity for the credit
        spread.

        For more information, see the following sources:

        - ICE Data Indices, Bond Index Methodologies (downloadable from the index platform): https://indices.ice.com/
        - Elton, E.J., Gruber, M.J., Agrawal, D. and Mann, C. (2001). "Explaining the Rate Spread on Corporate Bonds."
          The Journal of Finance, 56(1), 247-277.
          https://doi.org/10.1111/0022-1082.00324

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate and High Yield Index Semi-Annual Yield to Worst
          by rating (BAMLC0A1CAAASYTW, BAMLC0A2CAASYTW, BAMLC0A3CASYTW, BAMLC0A4CBBBSYTW, BAMLH0A1HYBBSYTW,
          BAMLH0A2HYBSYTW, BAMLH0A3HYCSYTW):
          https://fred.stlouisfed.org/series/BAMLC0A4CBBBSYTW
        - FRED (Federal Reserve Bank of St. Louis), ICE BofA US Corporate Index Semi-Annual Yield to Worst by maturity
          (BAMLC1A0C13YSYTW, BAMLC2A0C35YSYTW, BAMLC3A0C57YSYTW, BAMLC4A0C710YSYTW, BAMLC7A0C1015YSYTW,
          BAMLC8A0C15PYSYTW):
          https://fred.stlouisfed.org/series/BAMLC1A0C13YSYTW

        Args:
            maturity (bool, optional): Whether to return the maturity yield to worst or the rating yield to worst.
                Defaults to True (by maturity).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. Defaults to False.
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
            ICE licenses only the most recent three years of every ICE BofA series to FRED. A
            `start_date` earlier than that returns fewer rows rather than an error, and the example
            below falls out of that window over time. Go to the ICE source directly for longer
            histories.
        - When the last calendar day of the month takes place on the weekend, weekend observations will occur as a
          result of month ending accrued interest adjustments.
        - The yield to worst assumes the issuer acts at the worst moment for the investor and that the bond does not
          default, so for low rated bonds it still overstates what investors receive on average. Calls depend on future
          rates, which the yield to worst replaces with a single worst case; the option-adjusted spread of the same
          indices values the call option with a model instead. Elton, Gruber, Agrawal and Mann (2001) show that most of
          the spread over Treasuries is not compensation for expected defaults, which a yield does not show.
        - The ICE BofA investment grade indices hold US dollar corporate bonds publicly issued in the US domestic market
          with an investment grade rating, based on the average of Moody's, S&P and Fitch, and the high yield indices
          those rated below investment grade; the maturity indices split the investment grade index by remaining maturity,
          the rating indices by rating.

        Returns:
            pd.DataFrame: A DataFrame containing the ICE BofA Yield to Worst. The FRED series are
            published in percent and are converted to decimals here, so 5.42% is returned as 0.0542.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(
            start_date='2024-01-01',
            end_date='2024-01-15',
        )

        fixedincome.get_ice_bofa_yield_to_worst(maturity=False)
        ```

        Which returns:

        | Date       |      AAA |       AA |        A |      BBB |       BB |        B |      CCC |
        |:-----------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
        | 2024-01-01 |          |          |          |          |          |          |          |
        | 2024-01-02 |   0.046  |   0.0475 |   0.0506 |   0.0546 |   0.0652 |   0.0796 |   0.1329 |
        | 2024-01-03 |   0.0461 |   0.0475 |   0.0507 |   0.0547 |   0.0662 |   0.081  |   0.1353 |
        | 2024-01-04 |   0.0468 |   0.0483 |   0.0515 |   0.0554 |   0.0665 |   0.0814 |   0.136  |
        | 2024-01-05 |   0.0471 |   0.0486 |   0.0518 |   0.0557 |   0.0667 |   0.0816 |   0.1362 |
        | 2024-01-08 |   0.0466 |   0.0482 |   0.0514 |   0.0553 |   0.066  |   0.0806 |   0.1359 |
        | 2024-01-09 |   0.0465 |   0.0481 |   0.0513 |   0.0551 |   0.0656 |   0.0803 |   0.1353 |
        | 2024-01-10 |   0.0465 |   0.0481 |   0.0512 |   0.0551 |   0.065  |   0.0795 |   0.1345 |
        | 2024-01-11 |   0.0458 |   0.0473 |   0.0504 |   0.0543 |   0.0648 |   0.0793 |   0.134  |
        | 2024-01-12 |   0.0453 |   0.0468 |   0.0499 |   0.0537 |   0.0642 |   0.0786 |   0.1335 |
        | 2024-01-15 |   0.0452 |   0.0468 |   0.0498 |   0.0537 |   0.064  |   0.0784 |   0.1325 |
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")

        yield_to_worst = (
            fred_model.get_maturity_yield_to_worst(
                self._start_date, self._end_date, self._fred_api_key
            )
            if maturity
            else fred_model.get_rating_yield_to_worst(
                self._start_date, self._end_date, self._fred_api_key
            )
        )

        return finalize_dataset(
            dataset=yield_to_worst,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_hqm_corporate_bond_yield_curve(
        self,
        rate: str = "spot",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the High Quality Market (HQM) corporate bond yield curve of the U.S.
        Department of the Treasury: the yields of high quality (AAA, AA and A rated) US
        corporate bonds by maturity, from 6 months to 100 years, monthly from 1984.

        The High Quality Market (HQM) corporate bond yield curve is the curve of yields of high quality (AAA, AA and A
        rated) US corporate bonds by maturity, from 6 months to 100 years. The Treasury builds it for discounting
        long-dated liabilities, which is why it is the prescribed discount curve for US corporate pension obligations,
        and its long history makes it a natural basis for modelling how corporate yields and spreads move.

        The U.S. Department of the Treasury publishes the HQM curve monthly from 1984.

        There are two curves. Spot rates are zero-coupon yields, the rate to discount a single
        payment at that maturity, for 17 maturities. Par yields are the coupons a bond priced at
        par would pay, for 2, 5, 10 and 30 years, comparable to the Treasury par yield curve. Both
        are semi-annual bond-equivalent rates, compounded twice a year, as the Treasury publishes
        them, and every value is the average over the month.

        Read a point on the curve as the yield on high quality corporate debt at that maturity, not as the yield of one
        traded bond, so it is the discount rate for long corporate liabilities rather than a price to trade at. Its
        shape shows how much more the market asks for a longer horizon, and its level moves with Treasury yields as
        well as with credit, so compare it with the Treasury par curve at the same maturity to tell the two apart.

        Also known as: HQM curve, corporate bond yield curve, pension discount curve, AA
        corporate curve.

        Data source:
        - U.S. Department of the Treasury, HQM Corporate Bond Yield Curve spot rates and par yields (`hqm_YY_YY.xls`,
          `hqm_qh_pars.xls`):
          https://home.treasury.gov/data/treasury-coupon-issues-and-corporate-bond-yield-curves
        - FRED (Federal Reserve Bank of St. Louis), High Quality Market (HQM) Corporate Bond Spot Rates and Par Yields
          (HQMCB6MT to HQMCB100YR, HQMCB2YRP to HQMCB30YRP):
          https://fred.stlouisfed.org/series/HQMCB10YR

        Args:
            rate (str, optional): The curve. Options are: "spot" (the spot rates), "par" (the par
                yields). Defaults to "spot".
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
            pd.DataFrame: The monthly average rates, indexed by month with a column per maturity.

        Notes:
        - Without a FRED API key the curve comes from the Treasury's own HQM files, which gives the same figures.
          When a FRED API key is set (the `fred_api_key` parameter of the FixedIncome class), it comes from FRED,
          which republishes the Treasury's curve.
        - The rates are returned as decimal fractions (0.0558 for 5.58%).
        - Related measures: the Treasury rates (the Treasury par yield curve), the HQM corporate bond spread.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-03-01', end_date='2026-08-31')

        fixedincome.get_hqm_corporate_bond_yield_curve()[['1Y', '5Y', '10Y', '30Y', '100Y']]
        ```

        Which returns:

        |         |     1Y |     5Y |    10Y |    30Y |   100Y |
        |:--------|-------:|-------:|-------:|-------:|-------:|
        | 2026-03 | 0.0406 | 0.0447 | 0.0514 | 0.0614 | 0.0653 |
        | 2026-04 | 0.0408 | 0.0449 | 0.0513 | 0.0612 | 0.065  |
        | 2026-05 | 0.0414 | 0.0467 | 0.0528 | 0.0622 | 0.0656 |
        | 2026-06 | 0.0422 | 0.0472 | 0.0527 | 0.0611 | 0.0641 |
        | 2026-07 | 0.0433 | 0.0488 | 0.0545 | 0.0643 | 0.0677 |
        | 2026-08 | 0.0431 | 0.0497 | 0.0558 | 0.0665 | 0.0702 |
        """
        check_option("rate", rate, ("spot", "par"))

        # FRED republishes the Treasury's curve, so it is used when a key is set and the
        # Treasury's files otherwise.
        if self._fred_api_key:
            hqm_curve = fred_model.get_hqm_corporate_bond_yield_curve(
                rate, self._start_date, self._end_date, self._fred_api_key
            )
        elif rate == "spot":
            hqm_curve = hqm_model.get_hqm_spot_rates(self._start_date, self._end_date)
        else:
            hqm_curve = hqm_model.get_hqm_par_yields()

        return finalize_dataset(
            dataset=hqm_curve,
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
    def get_hqm_corporate_bond_spread(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Compute the credit spread of high quality US corporate bonds per maturity: the
        Treasury's High Quality Market (HQM) corporate par yield minus the Treasury constant
        maturity yield, at 2, 5, 10 and 30 years, monthly.

        The HQM corporate bond spread is the credit spread of high quality US corporate bonds per
        maturity: the par yield of the U.S. Treasury's High Quality Market (HQM) corporate bond
        yield curve minus the Treasury constant maturity yield, at 2, 5, 10 and 30 years. Both legs
        are par yields averaged over the month, so they are directly comparable. The spread is what
        investors demand for the default and liquidity risk of investment grade companies, and its
        shape across maturities shows how that compensation changes with time.

        Unlike the ICE BofA option-adjusted spreads, of which FRED only carries the last three
        years, this spread covers decades, long enough to calibrate how credit spreads behave
        through several business cycles.

        The formula for the HQM spread is as follows, for the maturities T of 2, 5, 10 and 30 years,
        with both yields monthly averages:

        - HQM Spread(T) = HQM Corporate Par Yield(T) - Treasury Constant Maturity Yield(T)

        Read the spread as the credit compensation for investment grade companies at each maturity, so a wider value
        means more is asked for default and liquidity risk at that horizon. Because it subtracts a Treasury yield of
        the same maturity, a move in both yields that leaves the spread unchanged is a rate move and not a credit move.
        Read the shape across maturities as well as the level, since the compensation may rise more steeply at one
        horizon than at another.

        Also known as: corporate credit spread curve, credit spread term structure,
        investment grade spread.

        Data source:
        - U.S. Department of the Treasury, HQM Corporate Bond Yield Curve par yields (`hqm_qh_pars.xls`):
          https://home.treasury.gov/data/treasury-coupon-issues-and-corporate-bond-yield-curves
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - FRED (Federal Reserve Bank of St. Louis), High Quality Market (HQM) Corporate Bond Par Yields (HQMCB2YRP,
          HQMCB5YRP, HQMCB10YRP, HQMCB30YRP):
          https://fred.stlouisfed.org/series/HQMCB10YRP
        - FRED (Federal Reserve Bank of St. Louis), Market Yield on U.S. Treasury Securities at Constant Maturity (GS2,
          GS5, GS10, GS30):
          https://fred.stlouisfed.org/series/GS10

        Args:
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
            pd.DataFrame: The monthly spreads, indexed by month with a column per maturity.

        Notes:
        - Without a FRED API key both legs come from the Treasury, the HQM par yields from its HQM files and the
          Treasury yields as the monthly averages of its daily par yield curve, rounded to two decimals in percent as
          the Federal Reserve's H.15 release publishes them. That curve starts in 1990 and has no 30-year yield from
          February 2002 to February 2006, so the spread without a FRED API key starts in 1990 and leaves those
          30-year months empty.
        - When a FRED API key is set (the `fred_api_key` parameter of the FixedIncome class), the Treasury yields are
          FRED's constant maturity series, from 1984.
        - The spreads are returned as decimal fractions (0.0079 for 0.79 percentage points).
        - Related measures: the ICE BofA option-adjusted spread, the HQM corporate bond yield curve.
        - Both yields are semi-annual bond-equivalent par yields, compounded twice a year, so the spread is a difference
          of semi-annually compounded rates.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-03-01', end_date='2026-08-31')

        fixedincome.get_hqm_corporate_bond_spread()
        ```

        Which returns:

        |         |     2Y |     5Y |    10Y |    30Y |
        |:--------|-------:|-------:|-------:|-------:|
        | 2026-03 | 0.0048 | 0.006  | 0.0078 | 0.0091 |
        | 2026-04 | 0.0042 | 0.0053 | 0.0071 | 0.0084 |
        | 2026-05 | 0.0037 | 0.005  | 0.007  | 0.0082 |
        | 2026-06 | 0.0035 | 0.0049 | 0.0071 | 0.0083 |
        | 2026-07 | 0.0035 | 0.0053 | 0.0075 | 0.0092 |
        | 2026-08 | 0.0036 | 0.0056 | 0.0079 | 0.0095 |
        """
        # FRED carries both legs, so it is used when a key is set and the Treasury otherwise.
        hqm_spread = (
            fred_model.get_hqm_corporate_bond_spread(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else hqm_model.get_hqm_corporate_bond_spread(
                self._start_date, self._end_date
            )
        )

        return finalize_dataset(
            dataset=hqm_spread,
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
    def get_corporate_bond_yields(
        self,
        countries: list[str] | str | None = None,
        spread: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the yields of corporate bonds of a variety of countries, by rating where
        the source splits them, monthly and with long histories: the input for a credit
        spread factor outside the United States, where corporate bond indices by rating
        (iBoxx, ICE BofA) are licensed data.

        Corporate bond yields are what companies pay to borrow in the bond market.

        The central banks of several countries publish them freely, by rating where they split them and with long
        histories, which makes them the input for a credit spread factor outside the United States, where corporate bond
        indices by rating (iBoxx, ICE BofA) are licensed data.

        The yields cover Germany (all ratings together), Australia (A and BBB) and the United States (Moody's Aaa and
        Baa).

        The yields can also be expressed as spreads over government bonds: for Germany over the
        yield on public debt securities outstanding (from 1956), for Australia over the Australian
        government bond yield of the same tenor (end of month, interpolated between 5 and 10 years
        for 7 years, from 2013), and for the United States over the 10-year Treasury yield.

        Yields are what companies pay on their debt, and a spread over the government yield is the credit compensation
        on top of it. A rise in the spread with the government yield unchanged means the market charges more for
        corporate risk, while a rise in both is a move in rates. Judge each country against its own history, since the
        series differ in rating, tenor and averaging.

        Also known as: corporate credit spread, corporate bond yield by rating, euro credit
        spread, BBB spread.

        Data source:
        - Deutsche Bundesbank, Yields on debt securities outstanding issued by non-MFI corporations and by the public
          sector (BBSIS/`M.I.UMR.RD.EUR.X2000.B.A.A.R.A.A._Z._Z.A`, BBSIS/`M.I.UMR.RD.EUR.S13.B.A.A.R.A.A._Z._Z.A`):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - Reserve Bank of Australia, Aggregate Measures of Australian Corporate Bond Yields (F3, FNFYA3M to FNFYBBB10M):
          https://www.rba.gov.au/statistics/tables/csv/f3-data.csv
        - Reserve Bank of Australia, Capital Market Yields - Government Bonds (F2, FCMYGBAG2D to FCMYGBAG10D):
          https://www.rba.gov.au/statistics/tables/csv/f2-data.csv
        - FRED (Federal Reserve Bank of St. Louis), Moody's Seasoned Aaa and Baa Corporate Bond Yields (AAA, BAA, DAAA,
          DBAA):
          https://fred.stlouisfed.org/series/BAA
        - FRED (Federal Reserve Bank of St. Louis), Moody's Seasoned Aaa and Baa Corporate Bond Yields Relative to Yield
          on 10-Year Treasury Constant Maturity (AAA10Y, BAA10Y, GS10):
          https://fred.stlouisfed.org/series/BAA10Y

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from
                "Germany", "Australia" and "United States". Defaults to None, which
                retrieves every country available, the United States only with a FRED API
                key.
            spread (bool, optional): Whether to return the spread over government bonds
                instead of the yield. Defaults to False.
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
            pd.DataFrame: The yields (or spreads) as decimals, indexed by month with a column
            per country and rating.

        Notes:
        - The United States requires a FRED API key (the `fred_api_key` of the FixedIncome class); see
          the Moody's corporate bond yields for daily data.
        - The yields are decimal fractions (0.0446 for 4.46%), with one column per country and rating.
        - The corporate bond yields of each country:
          - Germany: the average yield on debt securities outstanding of non-MFI corporations
            the Bundesbank publishes monthly from 1957 (monthly averages), all ratings
            together ("All ratings").
          - Australia: the yields of non-financial corporate bonds rated A and BBB with a
            target tenor of 3, 5, 7 and 10 years the Reserve Bank of Australia publishes from
            2005 (end of month), e.g. "BBB 10Y".
          - United States: Moody's seasoned Aaa and Baa corporate bond yields, from 1919.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-03-01', end_date='2026-08-31')

        corporate_bond_yields = fixedincome.get_corporate_bond_yields(
            countries=['Germany', 'Australia'], spread=True
        )

        corporate_bond_yields.loc[
            :, (slice(None), ['All ratings', 'A 5Y', 'BBB 5Y', 'BBB 10Y'])
        ].droplevel(0, axis=1)
        ```

        Which returns:

        |         |   All ratings |   A 5Y |   BBB 5Y |   BBB 10Y |
        |:--------|--------------:|-------:|---------:|----------:|
        | 2026-03 |        0.01   | 0.0097 |   0.0123 |    0.0114 |
        | 2026-04 |        0.0091 | 0.0085 |   0.011  |    0.01   |
        | 2026-05 |        0.0086 | 0.0089 |   0.011  |    0.0097 |
        | 2026-06 |        0.0084 | 0.0086 |   0.0103 |    0.0088 |
        | 2026-07 |        0.0085 | 0.0085 |   0.0102 |    0.0086 |
        | 2026-08 |        0.0085 | 0.0083 |   0.0099 |    0.0084 |
        """
        start_date = buffered_start_date(self._start_date, "monthly")

        sources = {
            "Germany": functools.partial(
                bundesbank_model.get_all_ratings_corporate_bond_yield,
                start_date,
                self._end_date,
                spread,
            ),
            "Australia": (
                rba_model.get_corporate_bond_spreads
                if spread
                else rba_model.get_corporate_bond_yields
            ),
        }

        if self._fred_api_key:
            sources["United States"] = functools.partial(
                fred_model.get_moodys_aaa_baa_corporate_bonds,
                "monthly",
                start_date,
                self._end_date,
                self._fred_api_key,
                spread,
            )

        requested = (
            list(sources)
            if countries is None
            else [countries] if isinstance(countries, str) else list(countries)
        )

        if "United States" in requested and not self._fred_api_key:
            helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")

        if unavailable := [country for country in requested if country not in sources]:
            logger.warning(
                "Corporate bond yields are not available for %s. They cover %s.",
                ", ".join(unavailable),
                ", ".join(sources),
            )

        frames = {
            country: values
            for country in requested
            if country in sources and not (values := sources[country]()).empty
        }

        if not frames:
            return pd.DataFrame()

        corporate_bond_yields = pd.concat(frames, axis=1).sort_index()
        corporate_bond_yields.index.name = None
        corporate_bond_yields.columns.names = ["Country", "Rating"]

        return finalize_dataset(
            dataset=corporate_bond_yields,
            indicator_name="Corporate Bond Yields",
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
    def get_rating_transition_matrix(
        self,
        agency: str = "S&P",
        rating_type: str = "corporate",
        year: int | None = None,
        horizon: int = 1,
        probabilities: bool = True,
        include_withdrawals: bool = False,
        region: str | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the rating transition matrix of a credit rating agency: for every rating
        at the start of a period, the share of ratings that ended the period in each rating
        category, in default or withdrawn, which shows how likely a rating is to be
        upgraded, downgraded or to default.

        A rating transition matrix shows, for every rating at the start of a period, the share
        of ratings that ended the period in each rating category, in default or withdrawn: how
        likely a rating is to be upgraded, downgraded or to default. It is the input of rating
        migration and default models, such as the Jarrow-Lando-Turnbull model.

        By default the matrix is withdrawal-adjusted: ratings withdrawn during the period are left out, so each row sums
        to 1. The matrix compares the rating at the start of the period with the rating at its
        end, so a default that was followed by a new rating within the period (as after a
        distressed exchange) shows as that new rating; the default rates count every default
        within the period and are the measure to calibrate default rates on.

        The formula for the transition probabilities is as follows:

        - Transition Probability_{i,j} = Count_{i,j} / sum(Count_{i,k})

        Where i is the rating at the start, j the category at the end and the sum runs over every
        end category k: the ratings and default, plus withdrawals only when they are kept.

        A single year's matrix rests on few observations in the top and bottom rows: an AAA
        row with few issuers can be 100% stable one year and show a downgrade the next. The
        average over many years, or a longer horizon, rests on more observations, and how far
        the latest year deviates from it shows how unusual that year is.

        For more information, see the following paper:

        - Jarrow, R.A., Lando, D. and Turnbull, S.M. (1997). "A Markov Model for the Term
          Structure of Credit Risk Spreads." The Review of Financial Studies, 10(2), 481-523.

        Also known as: rating migration matrix, credit migration matrix, transition
        probabilities.

        Data source:
        - ESMA, Central Repository (CEREP), rating transition matrices (Transition-Matrix):
          https://registers.esma.europa.eu/cerep-publication/

        Args:
            agency (str, optional): The rating agency, e.g. "S&P", "Moody's", "Fitch",
                "DBRS", "Scope" or "Kroll", or the CEREP code of any registered agency.
                Defaults to "S&P".
            rating_type (str, optional): The rated instruments. Options are: "corporate" (companies),
                "sovereign" (governments), "structured_finance" (structured finance products),
                "covered_bonds" (covered bonds). Defaults to "corporate".
            year (int | None, optional): The first year of the period. Defaults to None,
                which takes the latest year published.
            horizon (int, optional): The length of the period in years, from 1 January of
                year. Defaults to 1.
            probabilities (bool, optional): Whether to return the share of ratings per row
                instead of the number. Defaults to True.
            include_withdrawals (bool, optional): Whether to keep the ratings withdrawn
                during the period as a "Withdrawals" column. Defaults to False.
            region (str | None, optional): The area of the rated entities. Options are: "Africa",
                "America", "Asia", "Europe", "EU members", "International", "Oceania", None (all of
                them). Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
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
            pd.DataFrame: The transition matrix, with a row per rating at the start of the
            period and a column per rating at its end.

        Notes:
        - The withdrawals can be kept as a separate "Withdrawals" column, and the counts can be returned instead of
          the probabilities.
        - Related measures: the default rates.
        - The rating transition matrices come from CEREP, the central repository where every credit rating agency
          registered in the European Union reports its ratings to ESMA, published twice a year with periods from 1989. It
          covers the global ratings of agencies such as S&P, Moody's, Fitch, DBRS and Scope, for corporates
          (non-financial, financial and insurance), sovereigns, structured finance and covered bonds, in each agency's own
          rating scale.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(end_date="2025-12-31")

        transition_matrix = fixedincome.get_rating_transition_matrix(agency='S&P', year=2025)

        transition_matrix.loc['AAA':'CCC', ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'D']]
        ```

        Which returns:

        | From Rating   |   AAA |     AA |      A |    BBB |     BB |      B |    CCC |      D |
        |:--------------|------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
        | AAA           |     1 | 0      | 0      | 0      | 0      | 0      | 0      | 0      |
        | AA            |     0 | 0.9518 | 0.0482 | 0      | 0      | 0      | 0      | 0      |
        | A             |     0 | 0.0135 | 0.9646 | 0.0219 | 0      | 0      | 0      | 0      |
        | BBB           |     0 | 0.0006 | 0.0355 | 0.9563 | 0.007  | 0.0006 | 0      | 0      |
        | BB            |     0 | 0      | 0      | 0.0353 | 0.9283 | 0.0353 | 0.0011 | 0      |
        | B             |     0 | 0      | 0      | 0      | 0.0387 | 0.9001 | 0.0558 | 0.0023 |
        | CCC           |     0 | 0      | 0      | 0      | 0      | 0.18   | 0.76   | 0.03   |
        """
        agency_code = esma_model.resolve_agency(agency)

        check_option("rating_type", rating_type, esma_model.RATING_TYPES)
        if horizon < 1:
            raise InvalidArgumentError(
                f"The horizon must be at least 1 year, not {horizon}."
            )

        # The statistics of a year are published in the first half of the next one.
        years = [year] if year else [datetime.now().year - 1, datetime.now().year - 2]
        matrix = pd.DataFrame()

        for start_year in years:
            matrix = esma_model.get_transition_matrix(
                agency_code,
                rating_type,
                pd.Timestamp(f"{start_year}-01-01"),
                pd.Timestamp(f"{start_year + horizon - 1}-12-31"),
                region,
            )
            if not matrix.empty:
                break

        if matrix.empty:
            return matrix

        if not include_withdrawals:
            matrix = matrix.drop(columns="Withdrawals", errors="ignore")

        # Ratings no longer outstanding at the start have no row of their own to speak of.
        matrix = matrix.loc[matrix.sum(axis=1) > 0]

        if probabilities:
            matrix = matrix.div(matrix.sum(axis=1), axis=0)

        matrix = finalize_dataset(
            dataset=matrix,
            start_date=None,
            end_date=None,
            default_rounding=self._rounding,
            rounding=rounding,
            apply_slice=False,
            transform=transform,
        )
        matrix.index.name = "From Rating"

        return matrix

    @handle_errors
    def get_default_rates(
        self,
        agency: str = "S&P",
        rating_type: str = "corporate",
        region: str | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the one-year default rates per rating of a credit rating agency, year by
        year from 1989: the share of the ratings outstanding at the start of each year that
        defaulted within it.

        The one-year default rate of a rating is the share of the ratings outstanding at the start
        of a year that defaulted within it. The history of default rates per rating calibrates the
        default intensity of credit risk models and shows how defaults vary from year to year.

        The default rates come from CEREP, the central repository where every credit rating agency
        registered in the European Union reports its ratings to ESMA, in each agency's own rating
        scale (AAA to C for S&P and Fitch, Aaa to C for Moody's), year by year from 1989.

        Default rates rise steeply down the rating scale, from close to zero for investment
        grade to tens of percent a year for CCC, and a probability of default calibrated on the
        calm years of the history is lower than one calibrated on its worst years. Rates for the
        top ratings rest on very few defaults.

        The rate is the share of a rating's issuers that defaulted within one year, a frequency across many companies
        and not the probability for any one of them. A high value in a single year marks a bad year for that rating, so
        judge a rating by its average across the years rather than by one of them.

        Also known as: default frequency, annual default rate by rating, historical default
        rates.

        Data source:
        - ESMA, Central Repository (CEREP), default rates (Default-Rate):
          https://registers.esma.europa.eu/cerep-publication/

        Args:
            agency (str, optional): The rating agency, e.g. "S&P", "Moody's", "Fitch",
                "DBRS", "Scope" or "Kroll", or the CEREP code of any registered agency.
                Defaults to "S&P".
            rating_type (str, optional): The rated instruments. Options are: "corporate" (companies),
                "sovereign" (governments), "structured_finance" (structured finance products),
                "covered_bonds" (covered bonds). Defaults to "corporate".
            region (str | None, optional): The area of the rated entities. Options are: "Africa",
                "America", "Asia", "Europe", "EU members", "International", "Oceania", None (all of
                them). Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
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
            pd.DataFrame: The default rates as decimals, indexed by year with a column per
            rating.

        Notes:
        - Only the years between the start and end date are retrieved, one request per year. CEREP answers slowly
          (up to half a minute per year), so a long history takes a few minutes the first time; each year is cached
          afterwards.
        - The years before an agency reported to CEREP read as zero defaults and are left out, so the history starts
          at the first year with a default.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2018-01-01', end_date='2025-12-31')

        default_rates = fixedincome.get_default_rates(agency='S&P')

        default_rates[['BBB', 'BB', 'B', 'CCC']]
        ```

        Which returns:

        |      |    BBB |     BB |      B |    CCC |
        |:-----|-------:|-------:|-------:|-------:|
        | 2018 | 0      | 0      | 0.0094 | 0.2617 |
        | 2019 | 0.0016 | 0      | 0.0182 | 0.3534 |
        | 2020 | 0      | 0.0097 | 0.038  | 0.4661 |
        | 2021 | 0      | 0      | 0.0039 | 0.0895 |
        | 2022 | 0      | 0.0046 | 0.0115 | 0.1402 |
        | 2023 | 0.0006 | 0.001  | 0.0138 | 0.3116 |
        | 2024 | 0      | 0.0021 | 0.0188 | 0.2852 |
        | 2025 | 0      | 0.0011 | 0.0146 | 0.252  |
        """
        agency_code = esma_model.resolve_agency(agency)

        check_option("rating_type", rating_type, esma_model.RATING_TYPES)

        # CEREP's periods start in 1989; a year is published in the first half of the next.
        first_year = max(pd.Timestamp(self._start_date).year, 1989)
        last_year = min(pd.Timestamp(self._end_date).year, datetime.now().year - 1)
        years = list(range(first_year, last_year + 1))

        if not years:
            logger.warning(
                "CEREP publishes default rates for the years from 1989 to %s.",
                datetime.now().year - 1,
            )
            return pd.DataFrame()

        results = helpers.run_in_parallel(
            lambda year: (
                year,
                esma_model.get_default_rates(
                    agency_code,
                    rating_type,
                    pd.Timestamp(f"{year}-01-01"),
                    pd.Timestamp(f"{year}-12-31"),
                    region,
                ),
            ),
            [(year,) for year in years],
            max_workers=6,
        )
        default_rates = {
            year: rates["Default Rate"] for year, rates in results if not rates.empty
        }

        if not default_rates:
            return pd.DataFrame()

        default_rates = pd.DataFrame(default_rates).T
        default_rates.index = pd.PeriodIndex(
            [str(year) for year in default_rates.index], freq="Y"
        )

        # The years before an agency reported to CEREP read as zero for every rating, so
        # the history starts at the first year with a default.
        with_defaults = default_rates.fillna(0).gt(0).any(axis=1)
        default_rates = (
            default_rates.loc[with_defaults.idxmax() :]
            if with_defaults.any()
            else default_rates
        )

        return finalize_dataset(
            dataset=default_rates.dropna(how="all", axis=1),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_implied_default_probability(
        self,
        ratings: list[str] | str | None = None,
        recovery_rate: float = 0.4,
        horizons: list[float] | str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the default probabilities that credit spreads imply: how likely the
        market prices a default of an issuer of each rating within each horizon.

        An implied default probability is the likelihood of default that the market prices into
        credit spreads. Investors in a corporate bond are compensated for the loss they expect from
        a default, so with a constant default intensity (hazard rate) λ and a share R recovered on
        default the spread s is about λ (1 - R), the "credit triangle":

            λ = s / (1 - R),  P(default within t years) = 1 - e^(-λt)

        The spreads are the ICE BofA option-adjusted spreads of the US corporate bond indices per
        rating (AAA to CCC), semi-annually compounded spreads over the Treasury curve, and the
        hazard rate is a continuously compounded intensity.

        Spreads also pay for liquidity and for the uncertainty of the losses, so these
        risk-neutral probabilities are higher than the default rates that are observed
        historically; the gap is the credit risk premium.

        The probability is what the spread implies under the assumed recovery and piecewise flat hazard rates, so it is
        the market's price for default and not a forecast of it, and a different recovery share moves it directly. A
        value above the historical default rate of the same rating is expected, since the spread also pays for liquidity
        and risk.

        For more information, see the following book:

        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th
          edition, chapter 24.

        Also known as: implied default probability, hazard rate, credit triangle,
        risk-neutral default probability.

        Args:
            ratings (list[str] | str | None, optional): The ratings: "AAA", "AA", "A", "BBB",
                "BB", "B" or "CCC", as a list or a comma-separated string. Defaults to None,
                every rating.
            recovery_rate (float, optional): The share of the face value recovered on
                default, the scenario the probabilities assume. Defaults to 0.4, about the
                average recovery of senior unsecured bonds.
            horizons (list[float] | str | None, optional): The horizons in years, as a list or
                a comma-separated string. Defaults to None, which uses 1, 3, 5 and 10 years.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Spread, the Hazard Rate and the default probability per horizon
            as decimals, with a row per rating.

        Notes:
        - The spreads are the latest up to the end date, which need a FRED API key.
        - For a spread of your own, use `short_rate_model.get_implied_default_probability`.
        - Related measures: the default rates, the survival curve.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(end_date="2026-11-05", fred_api_key="your_fred_api_key")

        fixedincome.get_implied_default_probability()
        ```

        Which returns:

        | Rating   |   Spread |   Hazard Rate |   1Y Default Probability |   3Y Default Probability |   5Y Default Probability |   10Y Default Probability |
        |:---------|---------:|--------------:|-------------------------:|-------------------------:|-------------------------:|--------------------------:|
        | AAA      |   0.0048 |        0.008  |                   0.008  |                   0.0237 |                   0.0392 |                    0.0769 |
        | AA       |   0.0069 |        0.0115 |                   0.0114 |                   0.0339 |                   0.0559 |                    0.1086 |
        | A        |   0.0077 |        0.0128 |                   0.0128 |                   0.0378 |                   0.0622 |                    0.1204 |
        | BBB      |   0.0116 |        0.0193 |                   0.0191 |                   0.0564 |                   0.0921 |                    0.1758 |
        | BB       |   0.0213 |        0.0355 |                   0.0349 |                   0.101  |                   0.1626 |                    0.2988 |
        | B        |   0.0367 |        0.0612 |                   0.0593 |                   0.1676 |                   0.2635 |                    0.4576 |
        | CCC      |   0.132  |        0.22   |                   0.1975 |                   0.4831 |                   0.6671 |                    0.8892 |
        """
        horizons = [
            float(horizon)
            for horizon in helpers.split_values(horizons) or [1, 3, 5, 10]
        ]

        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")
        start_date = (
            datetime.strptime(self._end_date, "%Y-%m-%d") - timedelta(days=31)
        ).strftime("%Y-%m-%d")
        option_adjusted_spread = fred_model.get_rating_option_adjusted_spread(
            start_date, self._end_date, self._fred_api_key
        ).dropna(how="all")
        if option_adjusted_spread.empty:
            raise ValueError(
                f"FRED has no ICE BofA option-adjusted spreads in the month before {self._end_date}."
            )
        # The FRED spreads arrive as decimals (0.0077 for 77 basis points), the unit the model takes.
        spread_series = option_adjusted_spread.iloc[-1].dropna()
        if ratings is not None:
            requested = [rating.upper() for rating in helpers.split_values(ratings)]
            if unknown := [
                rating for rating in requested if rating not in spread_series.index
            ]:
                raise InvalidArgumentError(
                    f"No spread is available for the rating {', '.join(unknown)}. Choose from "
                    f"{', '.join(spread_series.index)}."
                )
            spread_series = spread_series[requested]
        spread_series.index.name = "Rating"

        result = pd.DataFrame(
            {
                name: {
                    "Spread": spread,
                    **short_rate_model.get_implied_default_probability(
                        spread, recovery_rate, tuple(horizons)
                    ),
                }
                for name, spread in spread_series.items()
            }
        ).T
        result.index.name = "Rating"

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    def _credit_curves(
        self,
        maturity: bool,
        ratings: list[str] | str | None,
        recovery_rate: float,
    ) -> tuple[pd.Series, dict[str, pd.Series]]:
        """
        The Treasury zero-coupon curve and the hazard rate curves the latest ICE BofA
        option-adjusted spreads up to the end date imply, see the survival curve.

        Args:
            maturity (bool): Whether to bootstrap one curve from the maturity buckets of the
                US Corporate index, or a flat curve per rating.
            ratings (list[str] | str | None): The ratings, when maturity is False.
            recovery_rate (float): The share of the face value recovered on default.

        Returns:
            tuple[pd.Series, dict[str, pd.Series]]: The annually compounded zero-coupon
            curve and the piecewise flat hazard rates per curve, indexed by maturity.
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")
        start_date = (
            datetime.strptime(self._end_date, "%Y-%m-%d") - timedelta(days=31)
        ).strftime("%Y-%m-%d")
        option_adjusted_spread = (
            fred_model.get_maturity_option_adjusted_spread
            if maturity and ratings is None
            else fred_model.get_rating_option_adjusted_spread
        )(start_date, self._end_date, self._fred_api_key).dropna(how="all")
        if option_adjusted_spread.empty:
            raise ValueError(
                f"FRED has no ICE BofA option-adjusted spreads in the month before {self._end_date}."
            )
        spreads = option_adjusted_spread.iloc[-1].dropna()
        # The Treasury curve of the day the spreads are of (or the last day before it), so
        # neither looks ahead of the other.
        spread_date = pd.Timestamp(str(option_adjusted_spread.index[-1])).strftime(
            "%Y-%m-%d"
        )
        zero_curve = self._latest_zero_curve("United States", spread_date)

        if maturity and ratings is None:
            maturities = [
                ICE_BOFA_BUCKET_MATURITIES[bucket] for bucket in spreads.index
            ]
            return zero_curve, {
                "Corporate": credit_curve_model.get_bond_implied_hazard_rates(
                    maturities, spreads.to_numpy(), zero_curve, recovery_rate
                )
            }

        if ratings is not None:
            requested = [rating.upper() for rating in helpers.split_values(ratings)]
            if unknown := [
                rating for rating in requested if rating not in spreads.index
            ]:
                raise InvalidArgumentError(
                    f"No spread is available for the rating {', '.join(unknown)}. Choose from "
                    f"{', '.join(spreads.index)}."
                )
            spreads = spreads[requested]

        return zero_curve, {
            rating: credit_curve_model.get_bond_implied_hazard_rates(
                [ICE_BOFA_RATING_MATURITY], [spread], zero_curve, recovery_rate
            )
            for rating, spread in spreads.items()
        }

    @handle_errors
    def get_survival_curve(
        self,
        maturity: bool = True,
        ratings: list[str] | str | None = None,
        recovery_rate: float = 0.4,
        horizons: list[float] | str | None = None,
        hazard_rates: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Bootstrap survival curves, the probability that a US corporate issuer has not
        defaulted after each horizon, from the ICE BofA option-adjusted spreads.

        A survival curve gives the probability that an issuer has not defaulted after each horizon.
        Here the default time follows a hazard rate that is piecewise flat: constant between the
        maturities of the spreads it is bootstrapped from and held at its last value beyond them
        (Jarrow and Turnbull, 1995; O'Kane, 2008, ch. 7), bootstrapped from the ICE BofA
        option-adjusted spreads of US corporate bonds.

        Each spread is read as a bond that trades at par: its coupon is the par yield of the
        Treasury zero-coupon curve plus the spread. The hazard rate up to its maturity is
        solved, in maturity order with the earlier ones fixed, so that the bond priced on the
        Treasury curve with that default risk is worth par again, every coupon and the
        principal paid only on survival and the recovery rate times the face value paid at
        default.

        The formula for the survival curve is as follows:

        - D_s(t) = P(t) * (1 + s_i / 2)^(-2 * t)
        - c_i = 2 * (1 - D_s(T_i)) / sum(D_s(t_k))
        - c_i / 2 * sum(P(t_k) * Q(t_k)) + P(T_i) * Q(T_i) + R * Integral(0, T_i, P(t) * lambda(t) * Q(t)) = 1
        - Q(t) = exp(-sum(j=1..i, lambda_j * max(min(t, T_j) - T_{j-1}, 0)))

        Where the par pricing condition, the equation equal to 1, is solved for the hazard rate $$lambda_i$$ up to $$T_i$$
        with the earlier ones fixed, $$D_s$$ is the discount factor of the spread curve, $$c_i$$ the par coupon,
        $$Integral(a, b, f)$$ the integral of f over t from a to b (lambda(t) * Q(t) * dt = -dQ(t)), $$s_i$$ is the
        option-adjusted spread of maturity $$T_i$$, compounded twice a year as ICE adds it to the semi-annual Treasury
        rates (an option-adjusted spread is a Z-spread once the call options are taken out), $$P(t) = (1 + r(t))^(-t)$$
        the discount factor of the annually compounded US Treasury zero-coupon curve, $$t_k$$ the semi-annual coupon dates
        and R the recovery rate.

        Spreads also pay for liquidity and the uncertainty of losses, so these risk-neutral
        survival probabilities are below those of the default rates observed.

        For more information, see the following sources:

        - Jarrow, R.A. and Turnbull, S.M. (1995). "Pricing Derivatives on Financial Securities
          Subject to Credit Risk." The Journal of Finance, 50(1), 53-85.
        - O'Kane, D. (2008). "Modelling Single-name and Multi-name Credit Derivatives." Wiley,
          ch. 3 and 7.
        - Markit (2009). "ISDA CDS Standard Model."

        Referenced against:
        - QuantLib, HazardRateCurve: https://www.quantlib.org/reference/class_quant_lib_1_1_interpolated_hazard_rate_curve.html
        - QuantLib, RiskyBondEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_risky_bond_engine.html

        Shares similar logic:
        - QuantLib, PiecewiseFlatHazardRate: https://www.quantlib.org/reference/class_quant_lib_1_1_piecewise_default_curve.html

        Also known as: hazard rate curve, default probability term structure.

        Args:
            maturity (bool, optional): Whether to bootstrap one curve from the maturity buckets
                of the US Corporate Index, or a flat curve per rating. Defaults to True (by
                maturity).
            ratings (list[str] | str | None, optional): The ratings: "AAA", "AA", "A", "BBB",
                "BB", "B" or "CCC", as a list or a comma-separated string; giving them returns
                the curves by rating. Defaults to None, every rating when maturity is False.
            recovery_rate (float, optional): The share of the face value recovered on
                default. Defaults to 0.4, about the average recovery of senior unsecured bonds
                and the ISDA standard.
            horizons (list[float] | str | None, optional): The horizons in years or as labels
                such as "6M", as a list or a comma-separated string. Defaults to None, which
                uses 1, 2, 3, 5, 7, 10, 15, 20 and 30 years.
            hazard_rates (bool, optional): Whether to return the hazard rate in force at each
                horizon (continuous, per year) instead of the survival probability. Defaults
                to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the FixedIncome rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The survival probabilities (or hazard rates) as decimals, with a row
            per horizon and a column per curve: Corporate by maturity, or the ratings.

        Notes:
            ICE licenses only the most recent three years of every ICE BofA series to FRED,
            so the end date must lie within them. The hazard rate between two maturities is a
            forward rate of default: where the spreads flatten between two buckets, it falls
            below the hazard rate of the bucket before.
        - The spreads are the latest up to the end date, and the Treasury curve, as in the zero coupon curve, the
          one of the same day (or the last day before it).
        - Related measures: the implied default probability (the credit triangle), the default rates,
          the credit default swap spread.
        - By maturity, the curve is bootstrapped from the six maturity buckets of the ICE BofA US Corporate Index
          (investment grade), each taken at its middle: 2, 4, 6, 8.5 and 12.5 years, and 20 years for 15+ years. By
          rating, each rating index (AAA to CCC and lower) has a single spread and so a flat hazard rate, bootstrapped
          from a par bond of 7 years; the hazard rate moves by less than 0.2% between 5 and 10 years.
        - The default integral of the survival curve is exact on the grid of the curve, hazard rate and coupon dates (ISDA
          CDS Standard Model). The credit triangle λ ≈ s / (1 - R) is its first-order version.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(end_date="2026-11-05", fred_api_key="your_fred_api_key")

        fixedincome.get_survival_curve(maturity=False)
        ```

        Which returns:

        | Maturity   |    AAA |     AA |      A |    BBB |     BB |      B |    CCC |
        |:-----------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
        | 1Y         | 0.9921 | 0.9887 | 0.9873 | 0.981  | 0.9656 | 0.9418 | 0.8124 |
        | 2Y         | 0.9842 | 0.9774 | 0.9749 | 0.9624 | 0.9323 | 0.887  | 0.66   |
        | 3Y         | 0.9764 | 0.9663 | 0.9625 | 0.9442 | 0.9003 | 0.8353 | 0.5361 |
        | 5Y         | 0.961  | 0.9445 | 0.9383 | 0.9087 | 0.8394 | 0.7409 | 0.3538 |
        | 7Y         | 0.9459 | 0.9232 | 0.9147 | 0.8745 | 0.7826 | 0.6572 | 0.2335 |
        | 10Y        | 0.9236 | 0.8921 | 0.8805 | 0.8257 | 0.7045 | 0.549  | 0.1252 |
        | 15Y        | 0.8876 | 0.8427 | 0.8261 | 0.7503 | 0.5913 | 0.4067 | 0.0443 |
        | 20Y        | 0.8531 | 0.7959 | 0.7752 | 0.6818 | 0.4963 | 0.3014 | 0.0157 |
        | 30Y        | 0.7879 | 0.7101 | 0.6825 | 0.563  | 0.3497 | 0.1654 | 0.002  |
        """
        survival_horizons = parse_maturities(horizons, DEFAULT_SURVIVAL_HORIZONS)
        _, curves = self._credit_curves(maturity, ratings, recovery_rate)
        calculate = (
            credit_curve_model.get_hazard_rate
            if hazard_rates
            else credit_curve_model.get_survival_probability
        )

        result = pd.DataFrame(
            {
                name: calculate(hazard, hazard.index.to_numpy(), survival_horizons)
                for name, hazard in curves.items()
            },
            index=[maturity_label(horizon) for horizon in survival_horizons],
        )
        result.index.name = "Maturity"

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_credit_default_swap_spread(
        self,
        maturity: bool = True,
        ratings: list[str] | str | None = None,
        recovery_rate: float = 0.4,
        tenors: list[float] | str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the CDS-equivalent spreads of US corporate credit: the spread a
        protection buyer would pay each year to insure against a default of an issuer with
        that credit, by maturity or by rating.

        A credit default swap (CDS) insures against the default of an issuer: the protection buyer
        pays a spread each year, and receives the loss on default. The CDS-equivalent spreads are
        the par spreads of credit default swaps on the survival curves the ICE BofA option-adjusted
        spreads imply, which turns the spreads of US corporate bonds into CDS spreads.

        The formula for the CDS spread is as follows:

        - RPV_01 = sum(tau_k * P(t_k) * Q(t_k)) + 365 / 360 * sum(Integral(t_{k-1}, t_k, (t - t_{k-1}) * P(t) *
          lambda(t) * Q(t)))
        - Protection Leg = (1 - R) * Integral(0, T, P(t) * lambda(t) * Q(t))
        - CDS Spread = Protection Leg / RPV_01

        Where $$RPV_01$$ is the risky annuity (RPV01), $$Integral(a, b, f)$$ the integral of f over t from a
        to b, $$lambda(t)$$ the hazard rate (lambda(t) * Q(t) * dt = -dQ(t)), $$tau_k$$ the ACT/360 accrual
        of the k-th quarter, $$P(t) = (1 + r(t))^(-t)$$ the discount factor of the annually compounded US
        Treasury zero-coupon curve, $$Q(t)$$ the survival probability of the piecewise flat hazard rate
        curve and R the recovery rate. The spread is a simple annual rate on that ACT/360 accrual.

        The gap between a CDS-equivalent spread and the bond spread at the same maturity is a
        model basis: a bond loses its price less the recovery at default while a CDS pays the
        face value less the recovery, and the CDS premium stops at default. Traded CDS spreads
        also differ by the liquidity of each market, the cheapest-to-deliver option and the
        funding of the bonds.

        For more information, see the following sources:

        - O'Kane, D. (2008). "Modelling Single-name and Multi-name Credit Derivatives." Wiley,
          ch. 5 to 7.
        - Markit (2009). "ISDA CDS Standard Model."
        - Hull, J.C. and White, A. (2000). "Valuing Credit Default Swaps I: No Counterparty
          Default Risk." The Journal of Derivatives, 8(1), 29-40.

        Also known as: CDS spread, CDS-equivalent spread, credit default swap premium,
        bond-implied CDS spread.

        Referenced against:
        - QuantLib, CreditDefaultSwap: https://www.quantlib.org/reference/class_quant_lib_1_1_credit_default_swap.html
        - QuantLib, IsdaCdsEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_isda_cds_engine.html

        Shares similar logic:
        - FinancePy, CDS: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/credit/cds.py#L262

        Args:
            maturity (bool, optional): Whether to use the survival curve of the maturity
                buckets of the US Corporate Index, or one per rating. Defaults to True (by
                maturity).
            ratings (list[str] | str | None, optional): The ratings: "AAA", "AA", "A", "BBB",
                "BB", "B" or "CCC", as a list or a comma-separated string; giving them returns
                the spreads by rating. Defaults to None, every rating when maturity is False.
            recovery_rate (float, optional): The share of the face value recovered on
                default, for the bonds and the swaps alike. Defaults to 0.4, the ISDA standard
                for senior unsecured debt.
            tenors (list[float] | str | None, optional): The tenors of the swaps in years or as
                labels such as "6M", as a list or a comma-separated string. Defaults to None,
                which uses 1, 3, 5, 7 and 10 years.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the FixedIncome rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The par CDS spreads as decimals (0.01 for 100 basis points), with a
            row per tenor and a column per curve: Corporate by maturity, or the ratings.

        Notes:
            ICE licenses only the most recent three years of every ICE BofA series to FRED,
            so the end date must lie within them.
        - The survival curves are calculated as in the survival curve.
        - For a single name with spreads or hazard rates of your own, use `cds_model.get_credit_default_swap` and
          `cds_model.get_cds_implied_hazard_rates`.
        - The integrals are exact on the grid of the curve, hazard rate and premium dates, as in the standard model. The
          spreads are discounted on the Treasury curve, the curve the option-adjusted spreads are measured over, rather
          than the swap curve dealers use, and the protection starts today without the standard model's step-in day.
        - The credit default swaps follow the ISDA CDS Standard Model: the premium is paid quarterly on an ACT/360 basis,
          the premium accrued since the last payment is paid on default, and the protection pays ($$1 - R$$) of the
          notional at the time of default. The par spread is the premium at which both legs are worth the same.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(end_date="2026-11-05", fred_api_key="your_fred_api_key")

        fixedincome.get_credit_default_swap_spread()
        ```

        Which returns:

        | Maturity   |   Corporate |
        |:-----------|------------:|
        | 1Y         |      0.0061 |
        | 3Y         |      0.0075 |
        | 5Y         |      0.0091 |
        | 7Y         |      0.0104 |
        | 10Y        |      0.011  |
        """
        cds_tenors = parse_maturities(tenors, DEFAULT_CDS_TENORS)
        zero_curve, curves = self._credit_curves(maturity, ratings, recovery_rate)

        result = pd.DataFrame(
            {
                name: [
                    cds_model.get_credit_default_swap(
                        tenor,
                        zero_curve,
                        hazard,
                        hazard.index.to_numpy(),
                        recovery_rate=recovery_rate,
                    )["Par Spread"]
                    for tenor in cds_tenors
                ]
                for name, hazard in curves.items()
            },
            index=[maturity_label(tenor) for tenor in cds_tenors],
        )
        result.index.name = "Maturity"

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_moodys_corporate_bond_yields(
        self,
        period: str = "daily",
        spread: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve Moody's seasoned corporate bond yields for Aaa (the highest rating) and
        Baa (the lowest investment grade rating) US corporate bonds: what the safest and the
        riskiest investment grade companies pay to borrow, daily from 1986 and monthly from
        1919.

        Moody's seasoned corporate bond yields are the yields of US corporate bonds rated Aaa (the highest rating) and
        Baa (the lowest investment grade rating). They show what the safest and the riskiest investment grade companies
        pay to borrow, daily from 1986 and monthly from 1919.

        Moody's publishes the yields and FRED (Federal Reserve Bank of St. Louis) republishes them.

        The yields can also be expressed as spreads over the 10-year Treasury yield, together with
        the Baa minus Aaa spread, a measure of default risk close to the default spread of Fama
        and French (1989), which they find is high when business conditions are poor. Monthly spreads start in
        1953, when the monthly 10-year Treasury yield does.

        The formula for the spreads is as follows:

        - Aaa = Aaa Yield - Treasury Yield_10
        - Baa = Baa Yield - Treasury Yield_10
        - Baa - Aaa = Baa Yield - Aaa Yield

        Where $$Treasury Yield_10$$ is the 10-year Treasury yield. Monthly spreads subtract the monthly
        average 10-year Treasury constant maturity yield; daily spreads are the ones FRED publishes
        against the daily 10-year yield.

        Read the Aaa and Baa yields as what the safest and the riskiest investment grade companies pay to borrow, and
        the Baa minus Aaa gap as the extra compensation for default risk inside investment grade. A widening gap with
        the Treasury yield unchanged means the market asks more for the risk of the lower rated group, though the gap
        also carries some liquidity, so read it against its own history rather than against a fixed level.

        For more information, see the following paper:

        - Fama, E.F. and French, K.R. (1989). "Business Conditions and Expected Returns on Stocks
          and Bonds." Journal of Financial Economics, 25(1), 23-49.

        Also known as: Moody's Aaa, Moody's Baa, Moody's seasoned corporate bond yields.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Moody's Seasoned Aaa and Baa Corporate Bond Yields (DAAA, DBAA, AAA,
          BAA):
          https://fred.stlouisfed.org/series/DBAA
        - FRED (Federal Reserve Bank of St. Louis), Moody's Seasoned Aaa and Baa Corporate Bond Yields Relative to Yield
          on 10-Year Treasury Constant Maturity (AAA10Y, BAA10Y):
          https://fred.stlouisfed.org/series/BAA10Y
        - FRED (Federal Reserve Bank of St. Louis), Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity
          (GS10):
          https://fred.stlouisfed.org/series/GS10

        Args:
            period (str, optional): The frequency of the data. Options are: "daily" (daily),
                "weekly" (the last day of every week), "monthly" (monthly averages), "quarterly"
                and "yearly" (the averages of the monthly averages of the complete quarters and
                years). Defaults to "daily".
            spread (bool, optional): Whether to return the spreads over the 10-year Treasury
                yield instead of the yields. Defaults to False.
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
            pd.DataFrame: The "Aaa" and "Baa" yields, or as spreads the "Aaa", "Baa" and
            "Baa - Aaa" spreads.

        Notes:
        - Monthly values are the averages over the month, as Moody's publishes them; weekly values are the yields on
          the last day of each week (weeks end on Friday).
        - The spread of Baa over Aaa yields is the "Baa - Aaa" column.
        - The data comes from FRED, so a free FRED API key is required. The yields and spreads are returned as decimal
          fractions (0.0675 for 6.75%).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-03-01', end_date='2026-08-31')

        fixedincome.get_moodys_corporate_bond_yields(period='monthly', spread=True)
        ```

        Which returns:

        |         |    Aaa |    Baa |   Baa - Aaa |
        |:--------|-------:|-------:|------------:|
        | 2026-03 | 0.0123 | 0.0179 |      0.0056 |
        | 2026-04 | 0.011  | 0.0171 |      0.0061 |
        | 2026-05 | 0.0108 | 0.0162 |      0.0054 |
        | 2026-06 | 0.0105 | 0.0153 |      0.0048 |
        | 2026-07 | 0.0116 | 0.0159 |      0.0043 |
        | 2026-08 | 0.012  | 0.0164 |      0.0044 |
        """
        helpers.require_fred_api_key(self._fred_api_key, "ICE BofA data")
        period = validate_period(
            period,
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "Moody's corporate bond yield",
        )
        # Quarters and years average the monthly averages, which reach back to 1919.
        frequency = "daily" if period in ("daily", "weekly") else "monthly"

        moodys = (
            fred_model.get_moodys_corporate_bond_spreads(
                frequency, self._start_date, self._end_date, self._fred_api_key
            )
            if spread
            else fred_model.get_moodys_corporate_bond_yields(
                frequency, self._start_date, self._end_date, self._fred_api_key
            )
        )

        if period == "weekly":
            moodys = resample_to_period(moodys, "weekly")
        elif period in ("quarterly", "yearly"):
            moodys = average_monthly_index(moodys, period)

        return finalize_dataset(
            dataset=moodys,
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
    def get_excess_bond_premium(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the credit spread of Gilchrist and Zakrajšek (2012) and its excess bond
        premium, monthly from 1973, as the Federal Reserve Board updates them.

        The GZ credit spread of Gilchrist and Zakrajšek (2012) is the average spread of US corporate bonds over
        Treasuries with the same cash flows, built bond by bond from the secondary market. The excess bond premium is
        the part of that spread that expected defaults do not explain: a measure of investors' appetite for credit risk,
        which Gilchrist and Zakrajšek (2012) find predicts economic activity. It answers whether credit is expensive
        because defaults are expected or because lenders have pulled back, and the second is the one that foreshadows
        recessions.

        Gilchrist and Zakrajšek build the spread from the prices of senior unsecured bonds of US non-financial
        companies. Each bond's spread is its yield minus the yield of a synthetic Treasury security with exactly the
        same cash flows, priced off the Treasury zero-coupon curve, so the spread is free of differences in maturity and
        coupon:

        - S_{i,t} = y_{i,t} - y_{i,t}^f
        - GZ Spread_t = mean(S_{i,t})

        Where $$y_{i,t}$$ is the yield of bond i in month t and $$y_{i,t}^f$$ that of its synthetic Treasury. To split the
        spread, they regress the log spread of every bond on the issuer's distance to default (from the Merton model, a
        measure of the expected default risk) and the bond's characteristics $$Z_{i,t}$$ (such as its duration, amount
        outstanding, coupon, age and whether it is callable), and the excess bond premium is the average gap between the
        spreads and the spreads that regression predicts:

        - ln(S_{i,t}) = beta * DD_{i,t} + gamma^T * Z_{i,t} + epsilon_{i,t}
        - Fitted S_{i,t} = exp(beta * DD_{i,t} + gamma^T * Z_{i,t} + sigma^2 / 2)
        - EBP_t = mean(S_{i,t} - Fitted S_{i,t})

        Where $$sigma$$ is the standard deviation of the regression errors $$epsilon$$. The spread and premium are
        decimals, the recession probability that comes with them a fraction.

        A rising premium means investors demand more for credit risk than default expectations justify, a sign that the
        risk-bearing capacity of lenders is shrinking; Gilchrist and Zakrajšek find that it predicts lower employment
        and output and has more predictive power than the GZ spread as a whole. A premium near zero is normal and a
        negative one points to loose credit conditions. The recession probability puts the premium on a scale that is
        easier to read, and the financial stress index measures stress across all markets.

        For more information, see the following sources:

        - Gilchrist, S., & Zakrajšek, E. (2012). Credit Spreads and Business Cycle Fluctuations. American Economic
          Review, 102(4), 1692-1720.
          https://doi.org/10.1257/aer.102.4.1692
        - Favara, G., Gilchrist, S., Lewis, K.F. and Zakrajšek, E. (2016). Federal Reserve Board, Updating the Recession
          Risk and the Excess Bond Premium:
          https://www.federalreserve.gov/econres/notes/feds-notes/updating-the-recession-risk-and-the-excess-bond-premium-20161006.html

        Also known as: GZ spread, Gilchrist-Zakrajšek spread, EBP.

        Data source:
        - Federal Reserve Board, GZ credit spread and excess bond premium (`ebp_csv`):
          https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv

        Args:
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
            pd.DataFrame: The "GZ Credit Spread", "Excess Bond Premium" and "Recession
            Probability", indexed by month.

        Notes:
        - The recession probability is the Recession Probability column.
        - The spread and premium are returned as decimal fractions (0.0084 for 0.84 percentage points) and the
          probability as a fraction (0.108 for 10.8%).
        - The excess bond premium is an estimate, so its values depend on the model and on the sample of bonds. It
          covers US non-financial companies only, so stress among banks or abroad shows only through its effect on US
          corporate bonds. The premium is a residual, so it absorbs anything the model leaves out, such as liquidity in
          the bond market, not only risk appetite.
        - The Federal Reserve Board updates the excess bond premium monthly from 1973, with the probability of a recession
          over the next twelve months that a probit model of the premium and other financial indicators implies (Favara,
          Gilchrist, Lewis and Zakrajšek, 2016).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-02-01', end_date='2026-07-31')

        fixedincome.get_excess_bond_premium()
        ```

        Which returns:

        | date    |   GZ Credit Spread |   Excess Bond Premium |   Recession Probability |
        |:--------|-------------------:|----------------------:|------------------------:|
        | 2026-02 |             0.0097 |               -0.0026 |                  0.1222 |
        | 2026-03 |             0.0103 |               -0.0026 |                  0.1208 |
        | 2026-04 |             0.0092 |               -0.002  |                  0.1374 |
        | 2026-05 |             0.0083 |               -0.0037 |                  0.0951 |
        | 2026-06 |             0.0086 |               -0.0028 |                  0.1152 |
        | 2026-07 |             0.0084 |               -0.0031 |                  0.1093 |
        """
        excess_bond_premium = frb_model.get_excess_bond_premium()

        return finalize_dataset(
            dataset=excess_bond_premium,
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
    def get_corporate_borrowing_cost(
        self,
        countries: list[str] | str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve the composite cost of borrowing for non-financial corporations the European
        Central Bank publishes monthly from 2003, for the euro area and every member: the
        average interest rate on new bank loans to companies across maturities and loan sizes.

        The composite cost of borrowing for non-financial corporations is the average interest rate on new bank loans to
        companies across maturities and loan sizes. It answers what companies pay for bank credit, a large source of
        debt financing in the euro area, and so how the ECB's policy rates pass through to the economy.

        The European Central Bank publishes the cost of borrowing monthly from 2003 for the euro area and every member.

        The formula for the composite cost of borrowing is as follows:

        - Cost of Borrowing = sum(k=1..K, w_k * r_k)

        Where $$r_k$$ is the rate on new loans of category k (short and long rate fixation, small and large loans) and
        $$w_k$$ its share of the new business volume. It is an annualised agreed rate: the rate the bank and the company
        agree on, converted to a rate compounded once a year, as a decimal.

        A rising cost of borrowing tightens financing for companies and usually follows the policy rates and the Euribor
        with a lag, as loans reprice. The gap between member states shows fragmentation: in the euro area debt crisis
        companies in some countries paid far more than in others for the same policy rate. Compare it with the Euribor
        and the ECB's policy rates to see how much of a change passed through, and with the corporate bond yields of the
        ICE BofA indices, as large companies can borrow in the bond market instead.

        For more information, see the following source:

        - European Central Bank, Composite cost of borrowing indicators:
          https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/bank_interest_rates/composite_cost_of_borrowing/html/index.en.html

        Also known as: cost of borrowing for corporations, euro area lending rate, corporate
        credit cost.

        Data source:
        - European Central Bank, Composite cost of borrowing indicator for new loans to non-financial corporations
          (MIR/M..B.A2I.AM.R.A.2240.EUR.N):
          https://data.ecb.europa.eu/data/datasets/MIR

        Args:
            countries (list[str] | str | None, optional): The countries to include, e.g.
                'Euro Area' or ['Germany', 'Italy']. Defaults to None, which returns all of them.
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
            pd.DataFrame: The rate, indexed by month with a column per country.

        Notes:
        - The rate is a decimal fraction (0.0377 for 3.77%).
        - The cost of borrowing covers new business only, so it moves faster than the average rate companies pay on
          their existing debt. The agreed rate leaves out fees and other charges of the loan, so the total cost of a
          loan is higher. A change in the mix of loans, such as more short-term borrowing when short rates are low,
          moves the composite without any change in the price of a given loan. It is unlike euro area corporate bond
          indices, which are licensed data, in that it is freely available.
        - The ECB builds the composite cost of borrowing from its MFI interest rate statistics: the banks of every member
          report the rates on the new loans they grant each month, by maturity and size, and the composite weighs the
          rates of these loan categories by their new business volumes into one rate per country.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-03-01', end_date='2026-08-31')

        fixedincome.get_corporate_borrowing_cost(
            countries=['Euro Area', 'Germany', 'France', 'Italy', 'Spain']
        )
        ```

        Which returns:

        |         |   Euro Area |   Germany |   France |   Italy |   Spain |
        |:--------|------------:|----------:|---------:|--------:|--------:|
        | 2026-03 |      0.0358 |    0.0381 |   0.035  |  0.0349 |  0.0328 |
        | 2026-04 |      0.0362 |    0.0378 |   0.0353 |  0.0365 |  0.0345 |
        | 2026-05 |      0.0363 |    0.0372 |   0.0352 |  0.0377 |  0.0351 |
        | 2026-06 |      0.0379 |    0.04   |   0.0367 |  0.0377 |  0.0355 |
        | 2026-07 |      0.038  |    0.0398 |   0.0363 |  0.0386 |  0.037  |
        | 2026-08 |      0.0377 |    0.0388 |   0.037  |  0.0385 |  0.0363 |
        """
        borrowing_cost = economics_ecb_model.get_corporate_borrowing_cost(
            buffered_start_date(self._start_date, "monthly"), self._end_date
        )

        return finalize_dataset(
            dataset=borrowing_cost,
            indicator_name="Corporate Borrowing Cost",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            countries=countries,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_financial_stress_index(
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
        Retrieve the Composite Indicator of Systemic Stress (CISS) the European Central Bank
        publishes daily for the euro area, its largest members, the United Kingdom, the United
        States and China, back to 1980 for some.

        The Composite Indicator of Systemic Stress (CISS) is an index of financial stress (Hollo, Kremer and Lo Duca,
        2012). It answers how stressed the financial system is as a whole, rather than one market, and so whether a
        sell-off is a market correction or a systemic event that threatens lending and growth.

        The European Central Bank publishes the CISS daily for the euro area, its largest members, the United Kingdom,
        the United States and China, back to 1980 for some.

        A rising CISS means stress is building and spreading across markets. It peaked in 2008 and in the euro area debt
        crisis. Hollo, Kremer and Lo Duca find that high readings go with a weakening of economic activity, which makes
        it a gauge of when financial conditions turn from a market matter into a macroeconomic one. Compare countries to
        see where stress starts and how it spreads, and read it with the excess bond premium, which measures stress in
        the US corporate bond market alone.

        The ranking against its own history makes the CISS a relative measure: a value of 0.5 means stress is high
        compared with the past of the series, not that half of a crisis has occurred, and a new extreme can only push it
        towards 1.

        For more information, see the following sources:

        - Hollo, D., Kremer, M., & Lo Duca, M. (2012). CISS - A Composite Indicator of Systemic Stress in the Financial
          System. ECB Working Paper No. 1426.
          https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1426.pdf

        Also known as: CISS, Composite Indicator of Systemic Stress, financial stress index.

        Data source:
        - European Central Bank, Composite Indicator of Systemic Stress (CISS/D..Z0Z.4F.EC.SS_CIN.IDX):
          https://data.ecb.europa.eu/data/datasets/CISS

        Args:
            countries (list[str] | str | None, optional): The areas to include, e.g. 'Euro Area'
                or ['United States', 'United Kingdom']. Defaults to None, which returns all of them.
            period (str, optional): The frequency of the data. Options are: "daily", "weekly",
                "monthly". Defaults to "daily".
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
            pd.DataFrame: The index, indexed by date with a column per area.

        Notes:
        - Weekly and monthly periods take the index on the last day of each period.
        - The CISS combines stress in five segments of the financial system: money markets, bond markets, equity
          markets, financial intermediaries and foreign exchange markets. Each segment is measured by a few market
          indicators, such as realized volatilities, spreads and the largest losses over a window, each turned into a
          number between 0 and 1 by its rank in its own history (its empirical distribution function), so that the
          indicators are comparable. The segments are then combined as in portfolio theory, weighting them by their
          correlations over time: when the segments are stressed at the same time, the index rises far more than when
          one segment is stressed alone. The result is a number between 0 (calm) and 1 (crisis).
        - The CISS measures stress in prices, not in balance sheets, so a build-up of risk in quiet markets shows as low
          stress until prices react.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(start_date='2026-04-01', end_date='2026-09-30')

        fixedincome.get_financial_stress_index(
            countries=['Euro Area', 'United States', 'United Kingdom', 'China'], period='monthly'
        )
        ```

        Which returns:

        |         |   Euro Area |   United States |   United Kingdom |   China |
        |:--------|------------:|----------------:|-----------------:|--------:|
        | 2026-04 |      0.004  |          0.0134 |           0.0222 |  0.0199 |
        | 2026-05 |      0.0058 |          0.0069 |           0.0309 |  0.0059 |
        | 2026-06 |      0.0098 |          0.0095 |           0.0072 |  0.0308 |
        | 2026-07 |      0.0129 |          0.0493 |           0.0075 |  0.0209 |
        | 2026-08 |      0.0205 |          0.0194 |           0.0011 |  0.0072 |
        | 2026-09 |      0.0133 |          0.0091 |           0.0122 |  0.0015 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "financial stress index"
        )

        stress_index = resample_to_period(
            economics_ecb_model.get_financial_stress_index(
                buffered_start_date(self._start_date, period), self._end_date
            ),
            period,
        )

        return finalize_dataset(
            dataset=stress_index,
            indicator_name="Financial Stress Index",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            countries=countries,
            dropna=True,
            transform=transform,
        )
