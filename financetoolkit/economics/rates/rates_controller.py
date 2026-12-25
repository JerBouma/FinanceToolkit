"""Interest Rates and Money Module"""

__docformat__ = "google"

import functools
import itertools
from typing import Literal

import pandas as pd
import requests

from financetoolkit import helpers
from financetoolkit.economics.helpers import (
    OVERNIGHT_RATE_DAY_COUNTS,
    buffered_start_date,
    check_period_type,
    compound_overnight_rate,
    extend_with_recent,
    normalize_requested_countries,
    resample_to_period,
    stop_at_unreachable_sources,
    validate_period,
)
from financetoolkit.economics.rates import monetary_policy_model
from financetoolkit.economics.sources import (
    bis_model,
    boe_model,
    boj_model,
    ecb_model,
    fhfa_model,
    frb_model,
    fred_model,
    freddie_mac_model,
    gmdb_model,
    mof_model,
    nyfed_model,
    oecd_model,
    treasury_model,
)
from financetoolkit.fixedincome.bonds import bond_model
from financetoolkit.fixedincome.sources import (
    boc_model,
    bundesbank_model,
    ecb_model as ecb_rates_model,
    fed_model,
    fiscaldata_model,
    rba_model,
)
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import (
    collect_sources,
    track_sources,
)
from financetoolkit.utilities.statistics_model import (
    euro_area_hint,
    finalize_dataset,
)

# ruff: noqa: E501

logger = get_logger()

# The central banks whose total assets are available, the source module whose
# get_total_assets retrieves them and the frequency they publish at: weekly (each
# Wednesday, the Eurosystem each Friday), monthly (the end of the month) or quarterly (the
# end of the quarter).
CENTRAL_BANK_BALANCE_SHEETS = {
    "United States": (frb_model, "weekly"),
    "Euro Area": (ecb_model, "weekly"),
    "Japan": (boj_model, "monthly"),
    "United Kingdom": (boe_model, "quarterly"),
    "Canada": (boc_model, "weekly"),
    "Australia": (rba_model, "weekly"),
}

# The New York Fed's natural rate estimates, by model, and the countries each covers.
NATURAL_RATE_MODELS = {
    "holston_laubach_williams": ["United States", "Canada", "Euro Area"],
    "laubach_williams": ["United States"],
}

# The New York Fed converts the 3-month bill rate to a bond-equivalent yield over 91 days.
NEW_YORK_FED_BILL_DAYS = 91

# The BIS updates its daily policy rates about once a week, so a series that stops longer ago than
# this is incomplete.
MAXIMUM_BIS_DELAY_DAYS = 21

# The year each member of the euro area adopted the euro, from which the ECB sets its policy
# rate; the BIS publishes that rate for the euro area only.
EURO_ADOPTION_YEARS = {
    **dict.fromkeys(
        [
            "Austria",
            "Belgium",
            "Finland",
            "France",
            "Germany",
            "Ireland",
            "Italy",
            "Luxembourg",
            "Netherlands",
            "Portugal",
            "Spain",
        ],
        1999,
    ),
    "Greece": 2001,
    "Slovenia": 2007,
    "Cyprus": 2008,
    "Malta": 2008,
    "Slovakia": 2009,
    "Estonia": 2011,
    "Latvia": 2014,
    "Lithuania": 2015,
    "Croatia": 2023,
}


@filter_shown_columns
@track_sources
class RatesEconomics:
    """
    Interest rates and money: policy, overnight, short and long-term and real interest rates, the natural rate of interest, the yield curve slope and the recession probability it implies, the Taylor rule, the 30-year mortgage rate, the rates of outstanding US mortgages, real yields, breakeven and expected inflation, the yield decomposition, the money supply, central bank balance sheets, US net liquidity and exchange rates.
    """

    def _get_yearly_central_bank_policy_rate(
        self,
        countries: list[str] | str | None = None,
        gmdb_forecasts: bool = False,
    ) -> pd.DataFrame:
        """
        The policy rates at the end of every year: the Global Macro Database, with the euro area and,
        from the year they adopted the euro, its members taken from the daily BIS rates, so the yearly
        rate is the same rate as the daily one. The current year holds the rate so far.

        Args:
            countries (list[str] | str | None, optional): The requested countries, so the BIS is only
                asked when one of them is in the euro area. Defaults to None, every country.
            gmdb_forecasts (bool, optional): Whether to include the Global Macro Database's projections.
                Defaults to False.

        Returns:
            pd.DataFrame: One column per country, indexed by year.
        """
        yearly_rate = gmdb_model.get_central_bank_policy_rate(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )
        euro_countries = {"Euro Area", *EURO_ADOPTION_YEARS}
        requested = normalize_requested_countries(countries, euro_countries)
        if requested and not euro_countries.intersection(requested):
            return yearly_rate

        # From the first year of the euro, so growth and rolling windows have their history.
        daily_rate = self._get_daily_central_bank_policy_rate(
            "1999-01-01", ["Euro Area"]
        )
        euro_area = (
            daily_rate["Euro Area"].dropna()
            if "Euro Area" in daily_rate
            else pd.Series(dtype=float, index=pd.PeriodIndex([], freq="D"))
        )
        if euro_area.empty:
            logger.warning(
                "The ECB policy rate could not be retrieved from the BIS, so the yearly rates of "
                "the euro area and its members are empty."
            )
        year_end = euro_area.groupby(euro_area.index.asfreq("Y")).last()
        if not euro_area.empty:
            # A series that stops well before the end of its last year (or of the requested
            # range) is incomplete, and its last value is not that year's rate.
            last_day = euro_area.index.max()
            due = min(
                pd.Timestamp(f"{last_day.year}-12-31"),
                pd.Timestamp(self._end_date),
                pd.Timestamp.today(),
            )
            if due - last_day.to_timestamp() > pd.Timedelta(
                days=MAXIMUM_BIS_DELAY_DAYS
            ):
                year_end = year_end.iloc[:-1]

        years = yearly_rate.index.union(year_end.index).astype("period[Y-DEC]")
        yearly_rate = yearly_rate.reindex(years)
        for country, adoption_year in EURO_ADOPTION_YEARS.items():
            in_euro_area = years.year >= adoption_year
            # Future years keep the Global Macro Database's projections.
            if gmdb_forecasts:
                in_euro_area = in_euro_area & (years.year <= pd.Timestamp.today().year)
            own_rate = (
                yearly_rate[country]
                if country in yearly_rate
                else pd.Series(float("nan"), index=years)
            )
            yearly_rate[country] = own_rate.where(
                ~in_euro_area, year_end.reindex(years)
            )
        if not year_end.empty:
            yearly_rate["Euro Area"] = year_end.reindex(years)

        return yearly_rate

    def _get_daily_central_bank_policy_rate(
        self, start_date: str, countries: list[str] | str | None = None
    ) -> pd.DataFrame:
        """
        Retrieves the daily policy rates of the Bank for International Settlements (BIS),
        extended with the days the Bank of England and the European Central Bank have
        published since. The BIS updates its series about once a week, so a decision of
        the last few days would otherwise be missing.

        Args:
            start_date (str): The start date (YYYY-MM-DD).
            countries (list[str] | str | None, optional): The requested countries, so the
                central banks of other countries are not retrieved. Defaults to None.

        Returns:
            pd.DataFrame: One column per country, indexed by day.
        """
        policy_rate = bis_model.get_central_bank_policy_rate(start_date, self._end_date)
        # An empty answer (the BIS unreachable or without data) has no dates to filter on.
        if policy_rate.empty:
            return policy_rate

        # The BIS lists every calendar day for some central banks (the Federal Reserve
        # and the ECB) and business days for others (the Bank of England and the Bank of
        # Japan), so weekends are left out for all, as no rate is set on them.
        policy_rate = policy_rate[~policy_rate.index.dayofweek.isin([5, 6])]

        requested = set(
            normalize_requested_countries(countries, policy_rate.columns)
            or policy_rate.columns
        )
        # Since 18 September 2024 the BIS reports the ECB's deposit facility rate for the
        # euro area (the main refinancing rate before), the rate the ECB steers with.
        central_banks = {
            "United Kingdom": lambda start: boe_model.get_bank_rate(
                start, self._end_date
            ),
            "Euro Area": lambda _: ecb_rates_model.get_deposit_facility()
            .rename("Euro Area")
            .to_frame(),
        }

        for country, fetch in central_banks.items():
            last_day = (
                policy_rate[country].last_valid_index()
                if country in policy_rate and country in requested
                else None
            )
            if last_day is None:
                continue

            # A month of overlap, on which both publishers have to agree. The ECB
            # publishes the full history, which is cut to that month as well: before 18
            # September 2024 the BIS reports another ECB rate (see above).
            first_day = last_day - 31
            # The extension only adds the last few days, so a publisher that cannot be
            # reached (a gateway timeout, a connection error) or that answers in a format
            # that cannot be read leaves the BIS series as it is instead of failing the
            # policy rates of every country.
            try:
                with collect_sources() as recent_sources:
                    recent = fetch(first_day.strftime("%Y-%m-%d"))
            except (requests.exceptions.RequestException, ValueError) as error:
                logger.info(
                    "The recent %s policy rates could not be retrieved (%s), so they "
                    "follow the BIS series, which ends on %s.",
                    country,
                    error,
                    last_day,
                )
                continue

            if recent.empty:
                continue

            recent = recent[
                (recent.index >= first_day)
                & (recent.index <= pd.Period(self._end_date, freq="D"))
                # Business days, like the BIS series above (the ECB lists every calendar day).
                & ~recent.index.dayofweek.isin([5, 6])
            ]
            policy_rate = extend_with_recent(
                policy_rate, recent, country, recent_sources
            )

        return policy_rate

    def _get_daily_long_term_interest_rate(
        self, countries: list[str] | str | None = None
    ) -> pd.DataFrame:
        """
        Combines the daily 10-year government bond yields published by the U.S.
        Department of the Treasury, the Bank of England, the Japanese Ministry of
        Finance and the European Central Bank (the euro area yield curve).

        Returns:
            pd.DataFrame: One column per country, indexed by day.
        """
        start_date = buffered_start_date(self._start_date, "daily")
        end_date = self._end_date

        return self._combine_sources_for(
            [
                (
                    lambda: treasury_model.get_long_term_interest_rate(
                        start_date, end_date
                    ),
                    "United States",
                ),
                (
                    lambda: boe_model.get_long_term_interest_rate(start_date, end_date),
                    "United Kingdom",
                ),
                # The Ministry of Finance publishes one file with the full history.
                (mof_model.get_long_term_interest_rate, "Japan"),
                (
                    lambda: ecb_model.get_long_term_interest_rate(start_date, end_date),
                    "Euro Area",
                ),
            ],
            countries,
        )

    @handle_errors
    def get_exchange_rates(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        gmdb_source: bool | None = None,
        end_of_period: bool = False,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the exchange rates of a variety of countries: the price of one US dollar in each national currency.

        An exchange rate is the price of one currency in another. Here it is the price of one US dollar in each national
        currency, the way most exchange rates are quoted. It answers how much of its own currency a country needs to buy a
        dollar, which sets the value of its trade, its foreign debt and its foreign investments.

        The OECD publishes the averages over each month, quarter or year and the Global Macro Database (GMDB) the averages
        over each year, both in national currency per US dollar. The Bank for International Settlements (BIS) publishes
        daily rates for around 80 currencies, with history back to 1945 for some, and the rates at the end of each month
        for around 130, back to the 1950s for most. Its rates give daily and weekly data and the rate at the end of each
        month, quarter or year (end of period). The United States itself has no rate against the dollar.

        A rise means the national currency weakens against the dollar, as more of it is needed to buy one dollar, and a
        fall that it strengthens. A weaker currency makes a country's exports cheaper abroad and its imports dearer at
        home, raises the burden of debt in dollars, and raises the value of foreign assets in national currency. A rate
        compares with its own history, in percentage changes, and against inflation differentials: purchasing power parity
        holds that, over long periods, exchange rates move to offset differences in inflation. Over shorter horizons
        exchange rates are hard to forecast: Meese and Rogoff (1983) find that the structural exchange rate models of the
        time did not forecast better than a random walk out of sample.

        Averages and end-of-period rates answer different questions: averages fit flows such as trade and income over a
        period, end-of-period rates fit stocks such as debt and reserves at a date, and in a period of sharp moves the two
        differ widely. A rate against the dollar mixes the country's own news with the dollar's moves against every
        currency, so a rise in all rates at once points to a stronger dollar rather than to weak economies; the real
        effective exchange rate removes both the dollar and inflation. Currency reforms that replace an old currency by a
        new one, and fixed or managed rates that jump when they are abandoned, break long histories, and official rates
        can differ from the rates paid in parallel markets under capital controls.

        Close relatives are the real effective exchange rate, the foreign exchange reserves, the terms of trade, the
        current account balance and the inflation rate.

        For more information, see the following sources:

        - OECD, Exchange rates: https://www.oecd.org/en/data/indicators/exchange-rates.html
        - Meese, R. A. and Rogoff, K. (1983). "Empirical Exchange Rate Models of the Seventies: Do They Fit Out of
          Sample?" Journal of International Economics, 14(1-2), 3-24.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: currency exchange, FX rates, foreign exchange rates.

        Data source:
        - Bank for International Settlements, US dollar exchange rates (WS_XRU):
          https://data.bis.org/topics/XRU
        - Global Macro Database, Exchange rate against the US dollar (USDfx):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, exchange rates (DSD_STES@DF_FINMARK, CC):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "daily" (daily data),
                "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data), "yearly"
                (yearly data). Defaults to None, which is quarterly when the Economics class
                was initialized with quarterly=True and otherwise the highest frequency available: daily.
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB).
                Defaults to None, which uses the GMDB for yearly data when gmdb_source is True on the Economics class (its default) and the OECD otherwise.
            end_of_period (bool, optional): Whether to return the rate at the end of each month,
                quarter or year instead of its average. Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Exchange Rates.

        Notes:
        - The OECD source omits the United States itself, since the rate is trivially 1, whereas the GMDB source
          carries it as 1.0. Only the OECD source supports monthly and quarterly frequency; the GMDB is annual only, so
          the period has no effect when it is the source.
        - The BIS rates need no API key. Weekly and quarterly or yearly end-of-period rates take the last observation
          of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2000-01-01', end_date='2010-12-31')

        economics.get_exchange_rates(countries=['Japan', 'Indonesia', "China"], period='yearly')
        ```

        Which returns:

        |      |    Japan |   Indonesia |   China |
        |:-----|---------:|------------:|--------:|
        | 2000 | 107.746  |     8401.53 |  8.2771 |
        | 2001 | 121.409  |    10252.9  |  8.277  |
        | 2002 | 125.138  |     9315.13 |  8.277  |
        | 2003 | 115.929  |     8570.07 |  8.277  |
        | 2004 | 108.158  |     8945.34 |  8.2777 |
        | 2005 | 110.181  |     9714.85 |  8.1924 |
        | 2006 | 116.307  |     9170.49 |  7.9737 |
        | 2007 | 117.774  |     9138.88 |  7.6063 |
        | 2008 | 103.444  |     9682.61 |  6.9485 |
        | 2009 |  93.5426 |    10397.6  |  6.8311 |
        | 2010 |  87.7075 |     9082.76 |  6.7678 |
        """
        check_period_type(period)

        # An unknown period is refused before a source is chosen, as it would otherwise
        # be answered with the GMDB's yearly data.
        period = validate_period(
            self._default_period(period, "daily"),
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "exchange rates",
        )
        # The GMDB is annual, so a monthly or quarterly request goes to the sources that
        # have that frequency unless the GMDB is asked for explicitly.
        gmdb_source = (
            gmdb_source
            if gmdb_source is not None
            else self._gmdb_source and period not in ("monthly", "quarterly")
        )

        if period in ("daily", "weekly"):
            exchange_rates = resample_to_period(
                bis_model.get_exchange_rates(
                    "daily",
                    buffered_start_date(self._start_date, period),
                    self._end_date,
                ),
                period,
            )
        elif end_of_period:
            monthly_rates = bis_model.get_exchange_rates(
                "monthly",
                buffered_start_date(self._start_date, "monthly"),
                self._end_date,
            )
            exchange_rates = (
                monthly_rates
                if period == "monthly"
                else monthly_rates.groupby(
                    monthly_rates.index.asfreq("Q" if period == "quarterly" else "Y")
                ).last()
            )
        elif gmdb_source:

            exchange_rates = gmdb_model.get_usd_exchange_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            exchange_rates = oecd_model.get_exchange_rates(
                period=period, start_date=self._start_date, end_date=self._end_date
            )

        return finalize_dataset(
            dataset=exchange_rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Exchange Rates",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            keep_significant=True,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=period in ("daily", "weekly") or end_of_period,
        )

    @handle_errors
    def get_real_effective_exchange_rate(
        self,
        countries: list[str] | str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Real Effective Exchange Rate (REER) of a variety of countries from the Global Macro Database (GMDB):
        the value of a currency against those of its trading partners, adjusted for inflation.

        The Real Effective Exchange Rate (REER) is the value of a currency against those of its trading partners, weighted
        by trade and adjusted for inflation. It answers whether a country's goods and services have become dearer or
        cheaper against those of its competitors, the summary measure of its price competitiveness.

        Unlike a simple bilateral exchange rate, it captures a currency's overall competitiveness. It starts from the
        nominal exchange rates against each trading partner, weights them by the partner's share in the country's trade
        (often including competition in third markets) and corrects each for the gap between the country's and the
        partner's price level, usually measured with consumer prices; Chinn (2006) sets out the construction and its
        variants, and Klau and Fung (2006) the trade weights of the Bank for International Settlements' indices. The
        Global Macro Database (GMDB) publishes it as an annual index with 2015 = 100 for every country.

        A rising REER means a country's exports become more expensive (and its imports cheaper) relative to its trading
        partners after accounting for inflation differentials, and a falling REER the opposite. A real appreciation can
        come from a stronger nominal currency or from inflation above that of trading partners, as in a country that keeps
        a fixed exchange rate while its prices rise faster. The index compares with its own history: a level far above its
        long-run average suggests a currency that is expensive in real terms, and a lasting real appreciation tends to
        weigh on exports and the trade balance with a lag.

        The level of 100 is the 2015 average of each country, so two countries' indices do not show which currency is more
        overvalued, only how each has moved since. The choice of price index changes the result: consumer prices include
        non-traded services and taxes, while unit labour costs or export prices track competitiveness in traded goods more
        closely. Trade weights from one period age as trade patterns shift, for example as a new competitor grows, and
        countries whose trade is mostly in commodities priced in US dollars are less affected by their REER than the index
        suggests. Annual averages hide large moves within the year.

        Close relatives are the exchange rates, the terms of trade, the current account balance, the exports and imports,
        the unit labour costs and the inflation rate.

        For more information, see the following sources:

        - Chinn, M. D. (2006). "A Primer on Real Effective Exchange Rates: Determinants, Overvaluation, Trade Flows and
          Competitive Devaluation." Open Economies Review, 17(1), 115-143.
        - Klau, M. and Fung, S. S. (2006). "The New BIS Effective Exchange Rate Indices." BIS Quarterly Review, March
          2006: https://www.bis.org/publ/qtrpdf/r_qt0603e.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: REER, trade-weighted exchange rate, currency competitiveness index.

        Data source:
        - Global Macro Database, Real effective exchange rate (REER):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Real Effective Exchange Rate

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date="2025-12-31")

        economics.get_real_effective_exchange_rate(countries=['United States', 'Japan', 'Netherlands'])
        ```

        Which returns:

        |      |   United States |    Japan |   Netherlands |
        |:-----|----------------:|---------:|--------------:|
        | 2018 |         103.02  | 107.295  |       104.015 |
        | 2019 |         105.92  | 110.309  |       103.969 |
        | 2020 |         107.337 | 111.285  |       106.116 |
        | 2021 |         105.222 | 101.827  |       106.389 |
        | 2022 |         115.234 |  87.8727 |       106.548 |
        | 2023 |         116.036 |  83.6944 |       107.665 |
        | 2024 |         118.848 |  79.2776 |       109.002 |
        | 2025 |         119.249 |  80.8126 |       111.404 |
        """

        real_effective_exchange_rate = gmdb_model.get_real_effective_exchange_rate(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=real_effective_exchange_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Real Effective Exchange Rate",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_money_supply(
        self,
        countries: list[str] | str | None = None,
        measure: str | None = None,
        method: Literal["level", "velocity", "excess_growth"] = "level",
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the money supply of a variety of countries: the amount of money in circulation, from cash to the broader
        aggregates.

        Money is whatever households and companies can spend directly or turn into spending quickly: cash, bank
        deposits and other liquid assets. Central banks watch how it relates to spending and prices, as the quantity
        theory of money links the growth of money to inflation.

        The Money Supply is the stock of money in circulation in a country, measured in five aggregates from the
        narrowest, M0, to the broadest, M4, each adding assets that are a little less liquid than the one before.
        Friedman and Schwartz (1963) traced the money stock of the United States over almost a century and found that
        its swings went together with those of income and prices, most dramatically when it fell by about a third in
        the contraction of 1929-1933.

        The formula for the Money Supply starts from the narrowest aggregate, $$M_0$$, the physical currency plus the
        accounts at the central bank that can be exchanged for it:

        - M_0 = Currency + Central Bank Reserves

        The narrow money, $$M_1$$, is the currency held outside the banks plus the demand deposits, the checking or
        current accounts:

        - M_1 = Currency + Demand Deposits

        The broader $$M_2$$ adds most savings accounts, money market accounts, retail money market funds and small
        time deposits:

        - M_2 = M_1 + Savings Deposits + Small Time Deposits + Retail Money Market Funds

        The broad money, $$M_3$$, adds the large time deposits, the institutional money market funds, the short-term
        repurchase agreements and other larger liquid assets. $$M_4$$, which only some countries publish, adds further
        liquid deposits such as those at building societies and other non-bank deposit takers; the United Kingdom uses
        M4 as its measure of broad money:

        - M_3 = M_2 + Large Time Deposits + Institutional Money Market Funds + Repurchase Agreements
        - M_4 = M_3 + Other Liquid Deposits

        The exact definitions differ by country. The level is in national currency, so it compares across countries
        through its growth rather than its size.

        The Velocity of Money is how many times a year the money stock turns over to buy what the economy
        produces: the nominal GDP over the money supply. Fisher (1911) wrote it into the equation of exchange,
        Money Supply * Velocity of Money = Price Level * Real GDP, and Friedman (1956) treated it as a stable
        function of a few variables, which made money growth a guide to inflation.

        The formula for the Velocity of Money is as follows:

        - Velocity of Money = Nominal GDP / Money Supply

        Where Nominal GDP is the value of the output of the year at current prices and Money Supply the aggregate
        in the same currency. A falling velocity means money is held rather than spent, so money growth passes less
        into prices; a velocity that is not stable weakens money growth as a guide to inflation.

        The Excess Money Growth is how much faster the money supply grows than nominal GDP: the money that is not
        absorbed by the growth of spending at a stable velocity. Hallman, Porter and Small (1991) build their
        P-star model on it, reading money in excess of what output at a stable velocity needs as pressure on the
        price level.

        The formula for the Excess Money Growth is as follows:

        - Excess Money Growth = Money Supply / Money Supply(t-1) - Nominal GDP / Nominal GDP(t-1)

        Where Money Supply(t-1) and Nominal GDP(t-1) are those of the year before, so both are simple annual growth
        rates, not compounded or in logs. It is close to minus the growth of the velocity. A positive value means
        money grows faster than spending, which the P-star model reads as pressure on the price level; a negative value
        means velocity rises or money tightens.

        For more information, see the following sources:

        - Money Supply: Friedman, M. and A. J. Schwartz (1963). "A Monetary History of the United States,
          1867-1960." Princeton University Press.
        - Velocity of Money: Fisher, I. (1911). "The Purchasing Power of Money." Macmillan.
        - Velocity of Money, Excess Money Growth: Friedman, M. (1956). "The Quantity Theory of Money: A
          Restatement." In Studies in the Quantity Theory of Money, University of Chicago Press.
        - Velocity of Money, Excess Money Growth: Hallman, J. J., Porter, R. D., & Small, D. H. (1991). "Is the
          Price Level Tied to the M2 Monetary Aggregate in the Long Run?" American Economic Review, 81(4),
          841-858.

        Also known as:
        - Money Supply: M0, M1, M2, M3, M4, money stock, monetary aggregate, broad money, narrow money
        - Velocity of Money: income velocity, money velocity, velocity of circulation
        - Excess Money Growth: excess money, money growth gap

        Data source:
        - Global Macro Database, Money supply and nominal GDP (M0, M1, M2, M3, M4, nGDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            measure (str | None, optional): Which single aggregate to return. Options are: "M0" (currency and central
                bank reserves), "M1" (narrow money), "M2" (M1 plus savings, money market and small time deposits),
                "M3" (broad money), "M4" (M3 plus other liquid deposits). Defaults to None, which returns all
                five with the aggregate as the first level of the column index.
            method (str, optional): What to return for each aggregate. Options are: "level" (Money Supply, in
                millions of national currency), "velocity" (Velocity of Money, nominal GDP over the money supply),
                "excess_growth" (Excess Money Growth, the growth of the money supply minus the growth of nominal
                GDP, as a decimal). Defaults to "level".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Money Supply

        Notes:
        - The aggregates are annual and expressed in millions of national currency, so levels are not
        comparable across countries with different currencies, but growth rates are. Not every country
        publishes every aggregate; the ones it does not are NaN.
        - The nominal GDP of the velocity and the excess money growth is the Global Macro Database's, in
        the same national currency, on the years of the money supply.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2010-01-01', end_date='2020-12-31')

        money_supply = economics.get_money_supply(
            countries=['Netherlands', 'Germany', 'United States'],
            measure='M2'
        )
        ```

        Which returns:

        |      |   Netherlands |    Germany |   United States |
        |:-----|--------------:|-----------:|----------------:|
        | 2010 |        701718 | 1.9878e+06 |     8.4731e+06  |
        | 2011 |        727265 | 2.1053e+06 |     8.8445e+06  |
        | 2012 |        746482 | 2.2556e+06 |     9.7533e+06  |
        | 2013 |        741372 | 2.3144e+06 |     1.05023e+07 |
        | 2014 |        743043 | 2.4272e+06 |     1.11275e+07 |
        | 2015 |        822382 | 2.6518e+06 |     1.18062e+07 |
        | 2016 |        841302 | 2.8022e+06 |     1.25222e+07 |
        | 2017 |        851237 | 2.9236e+06 |     1.33189e+07 |
        | 2018 |        846513 | 3.0562e+06 |     1.39024e+07 |
        | 2019 |        889033 | 3.1968e+06 |     1.44602e+07 |
        | 2020 |        974276 | 3.4582e+06 |     1.5425e+07  |
        """

        check_option("method", method, ("level", "velocity", "excess_growth"))
        gmdb_dataset = self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        money_supply = gmdb_model.get_money_supply(gmd_dataset=gmdb_dataset)

        if method != "level":
            # On the years of the money supply, so the growth of both compares the same years.
            nominal_gdp = gmdb_model.get_nominal_gross_domestic_product(
                gmd_dataset=gmdb_dataset
            ).reindex(money_supply.index)
            money_supply = pd.concat(
                {
                    aggregate: (
                        monetary_policy_model.get_velocity_of_money
                        if method == "velocity"
                        else monetary_policy_model.get_excess_money_growth
                    )(
                        nominal_gdp.reindex(columns=money_supply[aggregate].columns),
                        money_supply[aggregate],
                    )
                    for aggregate in money_supply.columns.get_level_values(0).unique()
                },
                axis=1,
            ).dropna(axis="columns", how="all")

        money_supply = finalize_dataset(
            dataset=money_supply,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            keep_significant=True,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
        )

        if measure:
            if measure not in money_supply.columns.get_level_values(0):
                logger.warning(
                    f"The following measure is not available for Money Supply: {measure}"
                )
            else:
                money_supply = money_supply[measure]

        if countries:
            if isinstance(countries, str):
                countries = [countries]

            full_money_supply = money_supply

            if isinstance(money_supply.columns, pd.MultiIndex):
                available_countries = money_supply.columns.get_level_values(1).unique()
                missing_countries = [
                    country
                    for country in countries
                    if country not in available_countries
                ]
                money_supply = money_supply.loc[
                    :, money_supply.columns.get_level_values(1).isin(countries)
                ]
            else:
                missing_countries = [
                    country
                    for country in countries
                    if country not in money_supply.columns
                ]
                # A set would make the column order depend on hash randomisation.
                money_supply = money_supply[
                    [
                        country
                        for country in countries
                        if country not in missing_countries
                    ]
                ]

            if missing_countries:
                logger.warning(
                    f"The following countries are not available for Money Supply: {missing_countries}"
                )

            # Euro members have no money supply of their own since 1999, only the area does.
            if not money_supply.empty and bool(money_supply.isna().all().all()):
                found = [
                    country for country in countries if country not in missing_countries
                ]
                logger.warning(
                    "There are no Money Supply observations for %s between %s and %s.%s",
                    ", ".join(found),
                    self._start_date,
                    self._end_date,
                    euro_area_hint(found, full_money_supply),
                )

        return money_supply

    @handle_errors
    def get_central_bank_policy_rate(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the central bank policy rate of a variety of countries: the rate a central bank sets to steer inflation
        and the economy.

        The central bank policy rate is the interest rate a central bank sets on its loans and advances to commercial
        banks. Monetary authorities use it to control inflation, stabilize the currency and steer the economy.

        The Bank for International Settlements (BIS) publishes the daily policy rates of around fifty central banks,
        including the Federal Reserve, the European Central Bank (as "Euro Area"), the Bank of England and the Bank of
        Japan, some back to the 1940s. For the United States it reports the midpoint of the Federal Reserve's target
        range for the federal funds rate (0.03875 for a range of 3.75% to 4.00%). For the euro area it reports the main
        refinancing rate up to 17 September 2024 and the deposit facility rate from 18 September 2024, when the ECB began
        steering money markets with it; the European Central Bank rates have either rate throughout. Yearly data comes
        from the Global Macro Database (GMDB) instead, except for the euro area and, from the year they adopted the euro,
        its members: those are the BIS rate on the last day of each year (4.50% for 2023 and 3.00% for 2024). The fall
        between these two years is partly the change from the main refinancing rate to the deposit facility rate (3.15%
        and 3.00% at the end of 2024). The current year holds the rate so far. Projections are the Global Macro
        Database's, which has none for the euro area as a whole. When the BIS cannot be reached, the euro
        area rates are empty.

        The rate is a decimal fraction per annum (0.05375 for 5.375%), like every other rate in the Finance Toolkit.

        The central bank policy rate is the rate the central bank sets for its lending to banks, so a change in it is a
        decision, and a rate that holds for long periods shows a steady stance. The yearly values for the euro area and
        its members are the rate on the last day of each year, so a move made late in a year shows up in that year. The
        euro area series switches from the main refinancing rate to the deposit facility rate in September 2024, so the
        step at that date reflects the change in the measured rate as well as in policy.

        Also known as: policy rate, benchmark rate, base rate.

        Data source:
        - Bank for International Settlements, Central bank policy rates (WS_CBPOL):
          https://data.bis.org/topics/CBPOL
        - Bank of England, Official Bank Rate (IUDBEDR):
          https://www.bankofengland.co.uk/boeapps/database/
        - European Central Bank, Deposit facility rate (FM/D.U2.EUR.4F.KR.DFR.LEV):
          https://data.ecb.europa.eu/data/datasets/FM
        - Global Macro Database, Central bank policy rate (cbrate):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "daily" (daily data),
                "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data), "yearly"
                (yearly data). Defaults to None, which is quarterly when the Economics class
                was initialized with quarterly=True and otherwise the highest frequency available: daily.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Central Bank Policy Rate

        Notes:
        - By default the rates are daily. Days are business days: the weekends some central banks list in the BIS
          data are left out for all. Weekly, monthly and quarterly data take the rate on the last business day of each
          period, so the current week, month or quarter shows the rate so far.
        - The BIS updates its series about once a week. The days since are added from the Bank of England (Bank Rate)
          and the European Central Bank, which publish their rates the same day, when both publishers agree on the
          month before; other countries end at the latest BIS update.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2021-01-01', end_date='2025-12-31')

        economics.get_central_bank_policy_rate(countries=['Netherlands', 'Germany', 'United States'], period='yearly')
        ```

        Which returns:

        |      |   Netherlands |   Germany |   United States |
        |:-----|--------------:|----------:|----------------:|
        | 2021 |         0     |     0     |          0.0012 |
        | 2022 |         0.025 |     0.025 |          0.0438 |
        | 2023 |         0.045 |     0.045 |          0.0538 |
        | 2024 |         0.03  |     0.03  |          0.0438 |
        | 2025 |         0.02  |     0.02  |          0.0362 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "daily"),
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "central bank policy rate",
        )

        if period == "yearly":
            central_bank_policy_rate = self._get_yearly_central_bank_policy_rate(
                countries, gmdb_forecasts
            )
        else:
            # Weeks, months and quarters are taken from the daily rates, which the BIS
            # updates sooner than its own end-of-month series.
            central_bank_policy_rate = resample_to_period(
                self._get_daily_central_bank_policy_rate(
                    buffered_start_date(self._start_date, period), countries
                ),
                period,
            )

        return finalize_dataset(
            dataset=central_bank_policy_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Central Bank Policy Rate",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=period != "yearly",
        )

    @handle_errors
    def get_short_term_interest_rate(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        gmdb_source: bool | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the short-term interest rate of a variety of countries: the 3-month rate at which banks lend to each other
        or governments borrow.

        The short-term interest rate is the interest rate on money lent for three months: in most countries the
        three-month interbank offered rate, such as EURIBOR for the euro area, and where a country has none, a
        three-month money market or Treasury bill rate. It answers what money costs over the next few months, which
        closely follows the central bank's policy rate and the market's expectation of it.

        The OECD publishes the rates as averages of daily rates, monthly, quarterly or yearly, and the Global Macro
        Database (GMDB) is an alternative source with yearly data. Both give the rate as a decimal fraction per annum
        (0.0513 for 5.13%), so the two are directly interchangeable.

        The three-month rate rises when the central bank raises its policy rate or when markets expect it to, so it moves
        ahead of policy decisions that are well signalled. It is the short end of the yield curve and the benchmark for
        many variable-rate loans, and with the long-term interest rate it gives the slope of the yield curve. Taking
        inflation out gives the real interest rate, which says more about how tight policy is than the nominal rate. The
        rate compares with its own history, with the policy rate and with the rates of countries with a similar inflation
        record.

        An interbank rate includes a premium for the credit risk of banks and for the three-month term, so in a banking
        crisis it can rise while the central bank cuts its rate, and it then says more about stress in banks than about
        policy. Several currencies have replaced their interbank offered rates with overnight rates on transactions, which
        changes the definitions behind national series. Euro area members share one short-term rate, so their rates differ
        only before they joined. Under capital controls or administered rates the series can stay flat for years without
        reflecting market conditions.

        Close relatives are the central bank policy rate, the overnight rate, the long-term interest rate, the yield curve
        slope, the real interest rate and the Taylor rule.

        For more information, see the following sources:

        - OECD, Short-term interest rates: https://www.oecd.org/en/data/indicators/short-term-interest-rates.html
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: 3-month rate, money market rate, short-term yield.

        Data source:
        - Global Macro Database, Short-term interest rate (strate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, 3-month interbank rate (DSD_STES@DF_FINMARK, IR3TIB):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB).
                Defaults to None, which uses the GMDB for yearly data when gmdb_source is True on the Economics class (its default) and the OECD otherwise.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Short Term Interest Rate.

        Notes:
        - Only the OECD source supports monthly and quarterly frequency; the GMDB is annual only, so the period has no
          effect when it is the source.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2023-05-01', end_date="2025-12-31")

        economics.get_short_term_interest_rate(
            countries=['Japan', 'United States', 'China'],
            gmdb_source=False,
            period='quarterly'
        )
        ```

        Which returns:

        |        |   Japan |   United States |   China |
        |:-------|--------:|----------------:|--------:|
        | 2023Q2 | -0.0001 |          0.0513 |  0.0289 |
        | 2023Q3 |  0.0001 |          0.0543 |  0.0261 |
        | 2023Q4 |  0.0002 |          0.054  |  0.0288 |
        | 2024Q1 |  0.0005 |          0.0526 |  0.0267 |
        | 2024Q2 |  0.0013 |          0.0531 |  0.0235 |
        | 2024Q3 |  0.0023 |          0.051  |  0.021  |
        | 2024Q4 |  0.0033 |          0.0454 |  0.0205 |
        | 2025Q1 |  0.0079 |          0.0432 |  0.0202 |
        | 2025Q2 |  0.0078 |          0.0431 |  0.0188 |
        | 2025Q3 |  0.0079 |          0.042  |  0.0171 |
        | 2025Q4 |  0.009  |          0.0386 |  0.0168 |
        """
        check_period_type(period)

        # An unknown period is refused before a source is chosen, as it would otherwise
        # be answered with the GMDB's yearly data.
        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "interest rate",
        )

        # The GMDB is annual, so a monthly or quarterly request goes to the sources that
        # have that frequency unless the GMDB is asked for explicitly.
        gmdb_source = (
            gmdb_source
            if gmdb_source is not None
            else self._gmdb_source and period not in ("monthly", "quarterly")
        )

        if gmdb_source:

            short_term_interest_rate = gmdb_model.get_short_term_interest_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            short_term_interest_rate = oecd_model.get_short_term_interest_rate(
                period=period,
                start_date=self._start_date,
                end_date=self._end_date,
            )

        return finalize_dataset(
            dataset=short_term_interest_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Short Term Interest Rate",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_long_term_interest_rate(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        gmdb_source: bool | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the long-term interest rate of a variety of countries: the yield on 10-year government bonds.

        The long-term interest rate is the yield on government bonds with ten years to maturity, as priced in the market
        rather than the coupon at which they were issued. It sets the cost of long-term borrowing in a country: it holds
        the expected path of short-term rates over the decade, a term premium for lending that long and, for some
        governments, a premium for credit risk. Lower long-term rates make investment in new equipment and buildings
        cheaper to finance and higher rates make it dearer.

        The OECD publishes the rates as averages of daily rates, and the Global Macro Database (GMDB) is an alternative
        source. Both give the rate as a decimal fraction per annum (0.0357 for 3.57%), so the two are directly
        interchangeable. A few countries report a national long-term rate to the OECD that is not a 10-year government
        bond yield, such as Brazil, whose series is the TJLP (Taxa de Juros de Longo Prazo), the long-term lending rate
        of the national development bank BNDES.

        Daily and weekly 10-year yields come from the issuers themselves: the U.S. Department of the Treasury (par yield,
        from 1990), the Bank of England (nominal par yield of gilts, from 1993), the Japanese Ministry of Finance (JGBs,
        from 1974) and the European Central Bank (the euro area yield curve of all central government bonds, from 2004).
        The euro area rate is the 10-year zero-coupon rate of the ECB's Svensson curve, converted from continuous to
        annual compounding, while the other three are par yields of bonds paying coupons twice a year, quoted with
        semi-annual (bond-equivalent) compounding. Other countries have no daily source.

        The long-term interest rate is the market yield on 10-year government bonds, a decimal per annum, so a higher
        yield means a higher cost of long-term government borrowing and of the long loans that depend on it. Compare it
        with the central bank policy rate: a long rate above the policy rate means the market expects higher short rates
        or asks a premium for holding long bonds. Some countries report a national rate that is not a 10-year government
        bond, such as Brazil's long-term lending rate, so check the definition before comparing levels across countries.

        For more information, see the following source:

        - OECD, Long-term interest rates: https://www.oecd.org/en/data/indicators/long-term-interest-rates.html

        Also known as: 10-year yield, government bond rate, long-term yield.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - Bank of England, 10 year nominal par yield (IUDMNPY):
          https://www.bankofengland.co.uk/boeapps/database/
        - Japan Ministry of Finance, Interest Rate of Japanese Government Bonds, 10-year (jgbcme):
          https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/
        - European Central Bank, Euro area yield curve, 10-year spot rate of all central government bonds
          (YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y):
          https://data.ecb.europa.eu/data/datasets/YC
        - Global Macro Database, Long-term interest rate (ltrate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, long-term government bond yield (DSD_STES@DF_FINMARK, IRLT):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "daily" (daily data),
                "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data), "yearly"
                (yearly data). Defaults to None, which is quarterly when the Economics class
                was initialized with quarterly=True and otherwise the highest frequency available: daily
                when only the United States, the United Kingdom, Japan and the Euro Area are requested,
                and the monthly OECD data when other countries are requested or countries is None.
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB).
                Not used for daily and weekly data.
                Defaults to None, which uses the GMDB for yearly data when gmdb_source is True on the Economics class (its default) and the OECD otherwise.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Long Term Interest Rate.

        Notes:
        - Only the OECD source supports monthly and quarterly frequency; the GMDB is annual only, so the period has no
          effect when it is the source.
        - Weekly data takes the yield on the last trading day of each week. Countries without a daily source are not
          included in daily or weekly data.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2023-05-01', end_date='2023-12-31')

        economics.get_long_term_interest_rate(
            countries=['Japan', 'United States', 'Germany'],
            gmdb_source=False,
            period='monthly'
        )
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
        check_period_type(period)

        # Daily 10-year yields exist for the United States, the United Kingdom, Japan and
        # the euro area; any other country is published monthly at most.
        daily_countries = {"United States", "United Kingdom", "Japan", "Euro Area"}
        requested = normalize_requested_countries(countries, daily_countries)
        # An unknown period is refused before a source is chosen, as it would otherwise
        # be answered with the GMDB's yearly data.
        period = validate_period(
            self._default_period(
                period,
                (
                    "daily"
                    if requested and set(requested) <= daily_countries
                    else "monthly"
                ),
            ),
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "long-term interest rate",
        )

        # The GMDB is annual, so a monthly or quarterly request goes to the sources that
        # have that frequency unless the GMDB is asked for explicitly.
        gmdb_source = (
            gmdb_source
            if gmdb_source is not None
            else self._gmdb_source and period not in ("monthly", "quarterly")
        )

        if period in ("daily", "weekly"):
            long_term_interest_rate = resample_to_period(
                self._get_daily_long_term_interest_rate(countries), period
            )
        elif gmdb_source:

            long_term_interest_rate = gmdb_model.get_long_term_interest_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            long_term_interest_rate = oecd_model.get_long_term_interest_rate(
                period=period,
                start_date=self._start_date,
                end_date=self._end_date,
            )

        return finalize_dataset(
            dataset=long_term_interest_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Long Term Interest Rate",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=period in ("daily", "weekly"),
        )

    @handle_errors
    def get_overnight_rate(
        self,
        countries: list[str] | str | None = None,
        period: str = "daily",
        cumulative: bool = False,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the overnight rate of a variety of countries: the rate at which banks and other institutions borrow money
        for a single day.

        The overnight rate is the interest rate on money borrowed for a single day, the shortest rate of a money market
        and the rate central banks steer with their policy rate. Three of the benchmarks below are unsecured: they
        measure what banks pay to borrow overnight from other banks and financial institutions. SOFR is secured instead:
        it is the cost of borrowing cash overnight against US Treasury securities in the repo market.

        Each currency has its own benchmark, published by its central bank:

        - Euro Area: the euro short-term rate (€STR) from the European Central Bank, since
          October 2019.
        - United Kingdom: the Sterling Overnight Index Average (SONIA) from the Bank of
          England, since 1997.
        - Japan: the uncollateralized overnight call rate, the Tokyo Overnight Average
          Rate (TONA), from the Bank of Japan, since 1985.
        - United States: the Secured Overnight Financing Rate (SOFR) from the Federal
          Reserve Bank of New York, since April 2018.

        The rates are decimal fractions per annum (0.0244 for 2.44%).

        Compounded day by day, the rates give the growth of 1 deposited on the first day of the date range: the cash
        return of money deposited at the overnight rate, before costs and taxes. This is the method of the compounded
        €STR index of the European Central Bank and the SOFR Index of the New York Fed. The formula is as follows:

        - Growth = Growth(t-1) * (1 + Overnight Rate(t-1) * Days(t-1) / Day Count)

        Days(t-1) is the number of calendar days the previous rate applies to (three over a weekend) and the Day Count is
        that of each money market: 360 for €STR and SOFR (ACT/360) and 365 for SONIA and TONA (ACT/365). The value on a
        day includes the interest up to that day, so the first day is 1.

        The overnight rate is the cost of one day's money as a decimal per annum, so 0.0244 is 2.44% a year, and the
        compounded growth of one unit shows what money deposited at it earned, which is the figure to set against
        inflation. Three of the benchmarks are unsecured interbank rates and SOFR is secured by Treasuries, so a gap
        between two countries' overnight rates partly reflects which benchmark is measured rather than a difference in
        policy. The overnight rate follows the policy rate that the central bank steers.

        Also known as: €STR, ESTR, SONIA, TONA, SOFR, overnight risk-free rate.

        Data source:
        - European Central Bank, Euro short-term rate (€STR) (EST/B.EU000A2X2A25.WT):
          https://data.ecb.europa.eu/data/datasets/EST
        - Bank of England, Sterling Overnight Index Average (SONIA) (IUDSOIA):
          https://www.bankofengland.co.uk/boeapps/database/
        - Bank of Japan, Uncollateralized overnight call rate (TONA) (FM01, STRDCLUCON):
          https://www.stat-search.boj.or.jp/index_en.html
        - Federal Reserve Bank of New York, Secured Overnight Financing Rate (SOFR):
          https://www.newyorkfed.org/markets/reference-rates/sofr

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str, optional): The frequency of the data. Options are: "daily" (daily data), "weekly" (weekly
                data), "monthly" (monthly data). Defaults to "daily".
            cumulative (bool, optional): Whether to return the growth of 1 deposited at the
                overnight rate on the first day of the date range instead of the rate.
                Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the overnight rate per country.

        Notes:
        - Weekly and monthly periods take the rate, or the cumulative value, on the last day of each period (weeks
          end on Friday).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        economics.get_overnight_rate(period='monthly')
        ```

        Which returns:

        |         |   Euro Area |   Japan |   United Kingdom |   United States |
        |:--------|------------:|--------:|-----------------:|----------------:|
        | 2026-04 |      0.0193 |  0.0073 |           0.0373 |          0.0366 |
        | 2026-05 |      0.0193 |  0.0073 |           0.0373 |          0.0363 |
        | 2026-06 |      0.0218 |  0.0098 |           0.0373 |          0.0368 |
        | 2026-07 |      0.0218 |  0.0098 |           0.0373 |          0.0366 |
        | 2026-08 |      0.0218 |  0.0098 |           0.0373 |          0.0368 |
        | 2026-09 |      0.0244 |  0.0123 |           0.0373 |          0.039  |
        """
        check_period_type(period)

        period = validate_period(
            period, ["daily", "weekly", "monthly"], "overnight rate"
        )

        overnight_rate = self._get_overnight_rate(countries, period)

        if cumulative:
            # Compounded only after slicing to the date range, so the growth starts at 1
            # on the first day of the range.
            overnight_rate = compound_overnight_rate(
                overnight_rate.loc[self._start_date : self._end_date],
                OVERNIGHT_RATE_DAY_COUNTS,
            )

        return finalize_dataset(
            dataset=resample_to_period(overnight_rate, period),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Overnight Rate",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    def _get_natural_rate_gap(
        self, real_interest_rate: pd.DataFrame, countries: list[str] | str | None
    ) -> pd.DataFrame:
        """
        The real interest rate minus the Holston-Laubach-Williams natural rate of interest, at the frequency of the
        real rate: a month takes the estimate of its quarter and a year the average of its quarters (complete years
        only).

        Args:
            real_interest_rate (pd.DataFrame): The real interest rate, a column per country.
            countries (list[str] | str | None): The requested countries, to name the ones without an estimate.

        Returns:
            pd.DataFrame: The gap, a column per country the model covers.
        """
        covered = NATURAL_RATE_MODELS["holston_laubach_williams"]
        requested = normalize_requested_countries(countries, dict.fromkeys(covered))
        if unavailable := [
            country for country in requested or [] if country not in covered
        ]:
            # Worded as missing data, so the MCP server reports it as a note.
            logger.warning(
                "No natural rate of interest data is available for %s, so its real interest rate gap is left out. "
                "The Holston-Laubach-Williams estimates cover %s.",
                ", ".join(unavailable),
                ", ".join(covered),
            )

        natural_rate = nyfed_model.get_natural_rate_of_interest(
            "holston_laubach_williams"
        ).xs("Natural Rate", axis=1, level="Component")
        shared = [
            country for country in covered if country in real_interest_rate.columns
        ]

        if real_interest_rate.index.freqstr.startswith("Y"):
            quarters = natural_rate.groupby(natural_rate.index.asfreq("Y"))
            natural_rate = quarters.mean().where(quarters.count() == 4)  # noqa: PLR2004
        else:
            natural_rate = natural_rate.reindex(real_interest_rate.index.asfreq("Q"))
            natural_rate.index = real_interest_rate.index

        return real_interest_rate[shared] - natural_rate.reindex(
            index=real_interest_rate.index, columns=shared
        )

    @handle_errors
    def get_real_interest_rate(
        self,
        countries: list[str] | str | None = None,
        rate_type: str = "long_term",
        period: str | None = None,
        natural_rate_gap: bool = False,
        gmdb_source: bool | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the real interest rate of a variety of countries: the nominal interest rate minus inflation, the true cost
        of borrowing or return on savings.

        The real interest rate is the nominal interest rate minus inflation: the true cost of borrowing or return on
        savings. A negative real interest rate means that, after inflation, savers lose purchasing power and borrowers
        are subsidized in real terms, as in many countries during the 2021-2022 inflation surge.

        The formula is as follows (the Fisher equation, approximation):

        - Real Interest Rate = Nominal Interest Rate - Inflation Rate

        The nominal rate is the long-term interest rate (the 10-year government bond yield, the default), the short-term
        interest rate (the 3-month money market rate) or the central bank policy rate, and the inflation rate the
        year-over-year change in consumer prices. Both are decimal fractions (0.05 for 5%), so the result is one as well
        (-0.0016 for a real rate of -0.16%).

        Monthly, the year-over-year inflation rate (of national statistical offices, Eurostat for the
        euro area and the BIS) is subtracted from the OECD's monthly long or short-term rate, the monthly average of the
        daily rates, or from the policy rate at the end of the month (see the central bank policy rate). For the euro
        area these are the OECD's euro area 10-year yield and 3-month EURIBOR, or the ECB's policy rate (the main
        refinancing rate up to 17 September 2024 and the deposit facility rate from 18 September 2024), minus euro area
        inflation (Eurostat's HICP). Yearly, the annual inflation rate of the Global Macro Database (GMDB) is
        subtracted from its annual long or short-term rate (or the OECD's as the source) or the end-of-year policy rate
        (from the BIS for the euro area and its members).

        This is the ex post real rate: the nominal rate minus the inflation realised in the same year, not the inflation
        investors expected when the rate was set. It shows how savers and borrowers actually fared; the ex ante real
        rate subtracts the expected inflation instead, such as the yield on inflation-linked bonds (the real yield curve)
        or the nominal rate minus survey or breakeven inflation expectations (the inflation expectations,
        the breakeven inflation expectations).

        The gap to the natural rate of interest (r-star) shows the stance of monetary policy: a real policy rate above
        the natural rate restrains the economy, one below it stimulates (Holston, Laubach and Williams, 2017). The
        natural rate is the New York Fed's one-sided Holston-Laubach-Williams estimate (the natural rate of interest) for
        the United States, Canada and the euro area. Their own real rate is the policy rate minus expected inflation (a
        moving average of past core inflation), where this one subtracts the inflation of the same year, so the two
        differ when inflation turns.

        The formula for the gap to the natural rate is as follows:

        - Real Interest Rate Gap = Real Interest Rate - Natural Rate of Interest

        The real interest rate is the nominal rate minus the year-over-year inflation rate, as a decimal, so -0.0016 is
        a real rate of -0.16%. A negative value means the nominal rate did not keep up with inflation, so savers lose
        purchasing power and borrowers gain in real terms, and a positive value means the rate beat inflation. Its level
        depends on which nominal rate is chosen, so compare the same measure over time, and remember that the monthly
        figure moves with the inflation of its own month.

        The real interest rate gap is the real rate minus the natural rate of interest, so a positive gap means the real
        rate restrains the economy and a negative one stimulates it. The gap is only as good as the natural rate
        estimate, which is revised as data arrive, so read it as a trend rather than a precise position.

        For more information, see the following source:

        - Holston, K., Laubach, T., & Williams, J. C. (2017). Measuring the Natural Rate of Interest: International
          Trends and Determinants. Journal of International Economics, 108, S59-S75.

        Also known as: inflation-adjusted interest rate, ex post real rate.

        Data source:
        - Bank for International Settlements, Central bank policy rates (WS_CBPOL):
          https://data.bis.org/topics/CBPOL
        - Bank of England, Official Bank Rate (IUDBEDR):
          https://www.bankofengland.co.uk/boeapps/database/
        - European Central Bank, Deposit facility rate (FM/D.U2.EUR.4F.KR.DFR.LEV):
          https://data.ecb.europa.eu/data/datasets/FM
        - Global Macro Database, Short-term interest rate (strate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, 3-month interbank rate (DSD_STES@DF_FINMARK, IR3TIB):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES
        - Global Macro Database, Long-term interest rate (ltrate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, long-term government bond yield (DSD_STES@DF_FINMARK, IRLT):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES
        - Global Macro Database, Central bank policy rate and inflation rate (cbrate, infl):
          https://www.globalmacrodata.com/documentation.html
        - Eurostat, HICP, monthly data (annual rate of change) (`prc_hicp_minr`):
          https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table
        - Office for National Statistics, CPI annual rate 00: all items (D7G7):
          https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7g7/mm23
        - Statistics Bureau of Japan, Consumer Price Index, all items (zmiYYYYaa):
          https://www.stat.go.jp/data/cpi/
        - Bank for International Settlements, Consumer prices (WS_LONG_CPI):
          https://data.bis.org/topics/CPI
        - International Monetary Fund, Consumer Price Index, year-over-year change (CPI, YOY_PCH_PA_PT):
          https://data.imf.org/en/datasets/IMF.STA:CPI
        - U.S. Bureau of Labor Statistics, CPI-U, all items and components, not seasonally adjusted (CUUR0000SA0,
          CUUR0000SA0L1E, CUUR0000SA0E, CUUR0000SAF1, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://data.bls.gov/timeseries/CUUR0000SA0
        - FRED (Federal Reserve Bank of St. Louis), CPI-U, all items and components, not seasonally adjusted (CPIAUCNS,
          CPILFENS, CPIENGNS, CPIUFDNS, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://fred.stlouisfed.org/series/CPIAUCNS
        - Federal Reserve Bank of New York, Holston-Laubach-Williams and Laubach-Williams estimates of the natural rate of
          interest (Holston_Laubach_Williams_current_estimates, Laubach_Williams_current_estimates):
          https://www.newyorkfed.org/research/policy/rstar

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            rate_type (str, optional): Which nominal interest rate to use. Options are: "long_term" (10-year
                government bond yield), "short_term" (3-month money market rate), "policy" (central bank policy
                rate). Defaults to "long_term".
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data), "yearly"
                (yearly data). Defaults to None, which is the monthly data.
            natural_rate_gap (bool, optional): Whether to return the real interest rate minus the natural rate of
                interest of Holston, Laubach and Williams, for the United States, Canada and the euro area. Defaults
                to False.
            gmdb_source (bool | None, optional): Whether to get the yearly long or short-term
                rate from the Global Macro Database (GMDB) instead of the OECD. Defaults to
                None, which falls back to the gmdb_source set on the Economics class (True by
                default).
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Real Interest Rate

        Notes:
        - By default the data is monthly. A month the inflation rate is not published yet is empty.
        - The natural rate is quarterly, so a month takes the estimate of its quarter and a year the average of its
          quarters; the months after the latest estimate are empty.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-01-01', end_date='2026-09-30')

        economics.get_real_interest_rate(
            countries=['United States', 'Euro Area', 'Japan'], rate_type='policy'
        )
        ```

        Which returns:

        |         |   United States |   Euro Area |   Japan |
        |:--------|----------------:|------------:|--------:|
        | 2026-01 |          0.0124 |      0.003  | -0.0079 |
        | 2026-02 |          0.0121 |      0.001  | -0.0054 |
        | 2026-03 |          0.0037 |     -0.006  | -0.0073 |
        | 2026-04 |         -0.0019 |     -0.01   | -0.006  |
        | 2026-05 |         -0.0062 |     -0.012  | -0.0074 |
        | 2026-06 |          0.0009 |     -0.0055 | -0.0064 |
        | 2026-07 |          0.0026 |     -0.0065 | -0.0095 |
        | 2026-08 |          0.0023 |     -0.0095 | -0.0089 |
        | 2026-09 |          0.0014 |     -0.013  | -0.009  |
        """
        check_period_type(period)

        rate_type = rate_type.lower()

        check_option("rate_type", rate_type, ("long_term", "short_term", "policy"))

        # The inflation rate is monthly or yearly, so the real rate is as well.
        period = validate_period(
            self._default_period(period, "monthly", quarterly_available=False),
            ["monthly", "yearly"],
            "real interest rate",
        )

        if period == "monthly":
            if rate_type == "policy":
                nominal_interest_rate = resample_to_period(
                    self._get_daily_central_bank_policy_rate(
                        buffered_start_date(self._start_date, "monthly"), countries
                    ),
                    "monthly",
                )
            else:
                nominal_interest_rate = (
                    oecd_model.get_long_term_interest_rate
                    if rate_type == "long_term"
                    else oecd_model.get_short_term_interest_rate
                )(
                    period="monthly",
                    start_date=self._start_date,
                    end_date=self._end_date,
                )

            inflation_rate = self._get_monthly_price_data("inflation_rate", countries)

            # Only the countries both legs have, so a country without one is reported as
            # unavailable rather than shown as an empty column.
            shared_countries = nominal_interest_rate.columns.intersection(
                inflation_rate.columns
            )
            nominal_interest_rate = nominal_interest_rate[shared_countries]
            inflation_rate = inflation_rate[shared_countries]
        else:
            gmdb_dataset = self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            gmdb_source = gmdb_source if gmdb_source is not None else self._gmdb_source

            if rate_type == "policy":
                nominal_interest_rate = self._get_yearly_central_bank_policy_rate(
                    countries, gmdb_forecasts
                )
            elif gmdb_source:
                nominal_interest_rate = (
                    gmdb_model.get_long_term_interest_rate(gmd_dataset=gmdb_dataset)
                    if rate_type == "long_term"
                    else gmdb_model.get_short_term_interest_rate(
                        gmd_dataset=gmdb_dataset
                    )
                )
            else:
                nominal_interest_rate = (
                    oecd_model.get_long_term_interest_rate
                    if rate_type == "long_term"
                    else oecd_model.get_short_term_interest_rate
                )(
                    period="yearly",
                    start_date=self._start_date,
                    end_date=self._end_date,
                )

            inflation_rate = gmdb_model.get_inflation_rate(gmd_dataset=gmdb_dataset)
            if rate_type == "policy" and not inflation_rate.empty:
                # The BIS adds the euro area and the current year, which have no real rate
                # without an inflation rate.
                if "Euro Area" not in inflation_rate:
                    nominal_interest_rate = nominal_interest_rate.drop(
                        columns="Euro Area", errors="ignore"
                    )
                nominal_interest_rate = nominal_interest_rate[
                    nominal_interest_rate.index <= inflation_rate.index.max()
                ]

        real_interest_rate = nominal_interest_rate - inflation_rate

        if natural_rate_gap:
            real_interest_rate = self._get_natural_rate_gap(
                real_interest_rate, countries
            )

        return finalize_dataset(
            dataset=real_interest_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name=(
                "Real Interest Rate Gap" if natural_rate_gap else "Real Interest Rate"
            ),
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=period == "monthly",
        )

    @handle_errors
    def get_yield_curve_slope(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        gmdb_source: bool | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the yield curve slope of a variety of countries: the 10-year government bond yield minus the 3-month money
        market rate, the shape of the yield curve in one number.

        The yield curve slope is the 10-year government bond yield minus the 3-month money market rate: the shape of the
        yield curve in one number. It answers whether markets price interest rates to rise or fall over the coming years
        and how tight monetary policy is against that path, and it is one of the most studied recession signals.

        The formula for the yield curve slope is as follows:

        - Yield Curve Slope = Long Term Interest Rate - Short Term Interest Rate

        Where the long-term interest rate is the yield on 10-year government bonds and the short-term interest rate the
        3-month interbank rate. Both rates are the OECD's, monthly, quarterly or yearly averages of daily rates, or both
        the Global Macro Database's annual rates. Both are decimal fractions (0.05 for 5%) whichever source is used, so
        the slope is one as well (-0.0122 for an inversion of 1.22 percentage points), as with the Misery Index and the
        real interest rate.

        A positive slope means long-term rates exceed short-term rates, the usual shape, as investors want a premium for
        lending longer. A negative, inverted curve, where short-term rates exceed long-term rates, means policy is tight
        against what markets expect for later years, and it has preceded US recessions: Estrella and Hardouvelis (1991)
        find that the spread predicts US output growth, and Estrella and Mishkin (1998) that the term spread predicts
        recessions two to six quarters ahead better than other financial and macroeconomic indicators. The slope compares
        with its own history and, translated into a probability, with the yield curve recession probability.

        The slope here uses the 3-month interbank rate, which carries a premium for bank credit risk, so it is lower than
        a slope against Treasury bills and inverts sooner in banking stress. For euro area members the short rate is
        common while the 10-year yields differ, so a member's slope includes its sovereign credit spread. The 10-year
        yield contains a term premium that has varied over time, so the same slope can reflect different expectations;
        quantitative easing, which lowers long yields directly, can flatten the curve without a weaker outlook. The
        evidence comes mostly from the United States, the lead time varies from one cycle to the next, and an inversion
        does not say when a recession starts.

        Close relatives are the yield curve recession probability, the long-term and short-term interest rates, the term
        premium within the yield decomposition, the recession indicator and the Sahm rule.

        For more information, see the following sources:

        - Estrella, A. and Hardouvelis, G. A. (1991). "The Term Structure as a Predictor of Real Economic Activity." The
          Journal of Finance, 46(2), 555-576.
        - Estrella, A. and Mishkin, F. S. (1998). "Predicting U.S. Recessions: Financial Variables as Leading Indicators."
          Review of Economics and Statistics, 80(1), 45-61.

        Also known as: term spread, 10Y-3M spread, curve inversion, inverted yield curve.

        Data source:
        - Global Macro Database, Long-term interest rate (ltrate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, long-term government bond yield (DSD_STES@DF_FINMARK, IRLT):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES
        - Global Macro Database, Short-term interest rate (strate):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Financial market statistics, 3-month interbank rate (DSD_STES@DF_FINMARK, IR3TIB):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB),
                which is annual. Defaults to None, which uses the GMDB only for yearly data and only when the
                gmdb_source set on the Economics class is True (its default); monthly and quarterly data, or
                gmdb_source=False on the class, come from the OECD. True uses the GMDB whatever the period,
                False always the OECD.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods (e.g. a trailing-4-quarter sum). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            gmdb_forecasts (bool, optional): Whether to include the years the Global Macro
                Database projects, from the IMF's World Economic Outlook, up to five years
                ahead. Only applies to data from the Global Macro Database. Defaults to
                False, which ends a series with its last observation.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Yield Curve Slope

        Notes:
        - The OECD rates are at the requested frequency, monthly by default.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2021-01-01', end_date='2023-12-31')

        economics.get_yield_curve_slope(
            countries=['United States', 'Germany', 'Japan'],
            period='yearly'
        )
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |
        |:-----|----------------:|----------:|--------:|
        | 2021 |          0.0139 |    0.0018 | -0      |
        | 2022 |          0.0071 |    0.008  |  0.0016 |
        | 2023 |         -0.0122 |   -0.01   |  0.0049 |
        """
        check_period_type(period)

        # An unknown period is refused before a source is chosen, as it would otherwise
        # be answered with the GMDB's yearly data.
        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "interest rate",
        )
        # The GMDB is annual, so a monthly or quarterly request goes to the sources that
        # have that frequency unless the GMDB is asked for explicitly.
        gmdb_source = (
            gmdb_source
            if gmdb_source is not None
            else self._gmdb_source and period not in ("monthly", "quarterly")
        )

        if gmdb_source:

            long_term_interest_rate = gmdb_model.get_long_term_interest_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
            short_term_interest_rate = gmdb_model.get_short_term_interest_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            long_term_interest_rate = oecd_model.get_long_term_interest_rate(
                period=period,
                start_date=self._start_date,
                end_date=self._end_date,
            )
            short_term_interest_rate = oecd_model.get_short_term_interest_rate(
                period=period,
                start_date=self._start_date,
                end_date=self._end_date,
            )

        yield_curve_slope = long_term_interest_rate - short_term_interest_rate

        return finalize_dataset(
            dataset=yield_curve_slope,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Yield Curve Slope",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_taylor_rule(
        self,
        countries: list[str] | str | None = None,
        method: Literal["original", "balanced", "inertial"] = "original",
        neutral_rate: float = 0.02,
        inflation_target: float = 0.02,
        smoothing: float = 0.85,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Taylor rule rate of a variety of countries: the policy rate that inflation and the output gap call
        for, next to the policy rate the central bank set.

        A monetary policy rule sets the short-term policy rate from a few observable figures, mainly inflation and
        the output gap, the gap between what the economy produces and what it could produce at full employment
        without raising inflation. Central banks do not follow such rules mechanically, but they use them as a
        benchmark: comparing the rate a rule calls for with the policy rate the central bank set shows whether
        policy is looser or tighter than the rule. Once fully adjusted, the rules raise the policy rate by more than
        one for one with inflation, so that the real rate rises when inflation does, and lower it when output falls
        below its potential. They have no lower bound, so they can call for a negative policy rate.

        The Taylor Rule of Taylor (1993) sets the nominal policy rate at the neutral real rate plus inflation,
        raised by half of the gap of inflation to its target and by half of the output gap. Taylor showed that this
        simple rule described the federal funds rate from 1987 to 1992 closely.

        The formula for the Taylor Rule is as follows:

        - Taylor Rule Rate = Neutral Rate + Inflation Rate + 0.5 * (Inflation Rate - Inflation Target) + 0.5 *
          Output Gap

        Where the Neutral Rate is the real policy rate that neither stimulates nor restrains the economy, the
        Inflation Rate the inflation over the year, the Inflation Target the central bank's target and the Output
        Gap the output gap as a fraction of potential output, all as annual rates. Taylor used a Neutral Rate and an
        Inflation Target of 2% and the inflation of the GDP deflator over the previous four quarters. With
        inflation at target and a closed output gap, the rule calls for a nominal rate of 4%; a policy rate below
        the rule's rate means policy is looser than the rule.

        The Balanced Approach Rule weighs the output gap fully, with a weight of 1.0 instead of 0.5, so that it
        responds as strongly to a shortfall of output, and so of employment, as to inflation above target. Yellen
        (2012, 2017) used it to describe the Federal Reserve's balanced approach to its dual mandate of maximum
        employment and stable prices.

        The formula for the Balanced Approach Rule is as follows:

        - Balanced Approach Rate = Neutral Rate + Inflation Rate + 0.5 * (Inflation Rate - Inflation Target) +
          1.0 * Output Gap

        Where the Neutral Rate is the real policy rate that neither stimulates nor restrains the economy, the
        Inflation Rate the inflation over the year, the Inflation Target the central bank's target and the Output
        Gap the output gap as a fraction of potential output, all as annual rates. In a recession it calls for a
        lower rate than the Taylor Rule, and in a boom for a higher one.

        The Inertial Taylor Rule moves the policy rate only part of the way from where it was to the rate of the
        Balanced Approach Rule, as central banks adjust their rates in small steps. Clarida, Galí and Gertler
        (1999) describe this interest rate smoothing, and the Federal Reserve Board shows the inertial rule with a
        weight of 0.85 on the previous quarter's policy rate.

        The formula for the Inertial Taylor Rule starts from the rate of the Balanced Approach Rule, with the
        Neutral Rate the real policy rate that neither stimulates nor restrains the economy, the Inflation Rate the
        inflation over the year, the Inflation Target the central bank's target and the Output Gap the output gap
        as a fraction of potential output, all as annual rates:

        - Balanced Approach Rate = Neutral Rate + Inflation Rate + 0.5 * (Inflation Rate - Inflation Target) +
          1.0 * Output Gap

        It then weighs that rate against Policy Rate(t-1), the policy rate a year earlier. With $$rho$$ the weight each
        quarterly adjustment puts on the rate of the quarter before, four adjustments in a year put $$rho^4$$ on the rate
        of a year earlier (0.52 at 0.85):

        - Inertial Taylor Rule Rate = rho^4 * Policy Rate(t-1) + (1 - rho^4) * Balanced Approach Rate

        It stays close to the actual policy rate and follows the other rules with a delay, so a large gap between
        it and the policy rate means the central bank moved much faster or slower than its usual pace.

        For more information, see the following sources:

        - Taylor Rule: Taylor, J. B. (1993). "Discretion versus Policy Rules in Practice." Carnegie-Rochester
          Conference Series on Public Policy, 39, 195-214.
        - Balanced Approach Rule: Yellen, J. L. (2012). "Perspectives on Monetary Policy." Speech at the Boston
          Economic Club, 6 June 2012.
        - Balanced Approach Rule: Yellen, J. L. (2017). "The Economic Outlook and the Conduct of Monetary Policy."
          Speech at the Stanford Institute for Economic Policy Research, 19 January 2017.
        - Inertial Taylor Rule: Clarida, R., J. Galí and M. Gertler (1999). "The Science of Monetary Policy: A New
          Keynesian Perspective." Journal of Economic Literature, 37(4), 1661-1707.
        - Balanced Approach Rule, Inertial Taylor Rule: Board of Governors of the Federal Reserve System. "Policy
          Rules and How Policymakers Use Them."
          https://www.federalreserve.gov/monetarypolicy/policy-rules-and-how-policymakers-use-them.htm

        Also known as:
        - Taylor Rule: Taylor rule rate, Taylor (1993) rule, monetary policy rule, rule-implied policy rate
        - Balanced Approach Rule: balanced-approach rule, Taylor (1999) rule
        - Inertial Taylor Rule: inertial rule, interest rate smoothing rule, smoothed Taylor rule

        Data source:
        - Global Macro Database, Inflation rate (infl):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Economic Outlook, output gap of the total economy (DSD_EO@DF_EO, GAP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_EO%40DF_EO&df[ag]=OECD.ECO.MAD
        - Bank for International Settlements, Central bank policy rates (WS_CBPOL):
          https://data.bis.org/topics/CBPOL
        - Bank of England, Official Bank Rate (IUDBEDR):
          https://www.bankofengland.co.uk/boeapps/database/
        - European Central Bank, Deposit facility rate (FM/D.U2.EUR.4F.KR.DFR.LEV):
          https://data.ecb.europa.eu/data/datasets/FM

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None,
                which includes every country with an inflation rate and an output gap.
            method (str, optional): The rule. Options are: "original" (Taylor Rule, Taylor's 1993 rule),
                "balanced" (Balanced Approach Rule, the full weight on the output gap), "inertial" (Inertial
                Taylor Rule, the balanced approach rule adjusted gradually). Defaults to "original".
            neutral_rate (float, optional): The neutral real policy rate, as a decimal. Defaults to 0.02.
            inflation_target (float, optional): The inflation target, as a decimal. Defaults to 0.02.
            smoothing (float, optional): The weight of the previous quarter's policy rate in the inertial rule,
                between 0 and 1. Only applies to the inertial rule. Defaults to 0.85.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "pct_change", "yoy", "zscore:60" or "hp_cycle" (Hodrick-Prescott),
                before growth and the date range, on the history before the start date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int | list[int], optional): The number of periods to lag the growth data by. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Inflation Rate, Output Gap, Policy Rate, Taylor Rule Rate and Policy Rate Gap per
            country and year.

        Notes:
        - The inputs are yearly, as the output gap is: the inflation rate is the annual CPI inflation of
        the Global Macro Database, the output gap the OECD Economic Outlook's estimate (as a fraction of
        potential GDP, with the OECD's projection for the current year) and the policy rate the average
        over the year of the daily central bank policy rates of the Bank for International Settlements
        (the year to date for the current year), with the ECB's rate for the members of the euro area
        from the year they adopted the euro.
        - The smoothing is a weight per quarter, so the inertial rule puts smoothing ^ 4 on the previous
        year's policy rate. The Taylor Rule Rate column holds the rate of the chosen rule.
        - The Policy Rate Gap is the policy rate minus the Taylor rule rate: negative when policy is
        looser than the rule. Every value is a decimal (0.05 for 5%).
        - The Federal Reserve Board uses core PCE inflation and estimates of the neutral rate below 2%.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date='2025-12-31')

        economics.get_taylor_rule(countries=['United States', 'Germany'])['United States']
        ```

        Which returns:

        |      |   Inflation Rate |   Output Gap |   Policy Rate |   Taylor Rule Rate |   Policy Rate Gap |
        |:-----|-----------------:|-------------:|--------------:|-------------------:|------------------:|
        | 2018 |           0.0244 |       0.0002 |        0.0178 |             0.0467 |           -0.0289 |
        | 2019 |           0.0181 |       0.0015 |        0.0216 |             0.038  |           -0.0164 |
        | 2020 |           0.0125 |      -0.0422 |        0.0041 |             0.0077 |           -0.0035 |
        | 2021 |           0.0468 |      -0.0073 |        0.0012 |             0.0766 |           -0.0753 |
        | 2022 |           0.0799 |      -0.0066 |        0.0174 |             0.1266 |           -0.1092 |
        | 2023 |           0.0413 |      -0.002  |        0.0507 |             0.0709 |           -0.0202 |
        | 2024 |           0.0295 |       0.0014 |        0.0519 |             0.055  |           -0.0031 |
        | 2025 |           0.0271 |      -0.0006 |        0.0425 |             0.0503 |           -0.0078 |
        """
        check_option("method", method, ("original", "balanced", "inertial"))

        if not 0 <= smoothing <= 1:
            raise InvalidArgumentError(
                f"smoothing is a weight between 0 and 1, not {smoothing}: pass 0.85 for the "
                "weight the Federal Reserve Board uses."
            )

        inflation_rate = gmdb_model.get_inflation_rate(
            gmd_dataset=self._get_gmdb_dataset()
        )
        output_gap = oecd_model.get_output_gap(
            start_date=self._start_date, end_date=self._end_date
        )
        # A year before the start, for the previous policy rate of the inertial rule.
        daily_policy_rate = self._get_daily_central_bank_policy_rate(
            f"{int(self._start_date[:4]) - 1}-01-01", countries
        )

        if inflation_rate.empty or output_gap.empty:
            raise ValueError(
                "The inflation rate or the output gap could not be retrieved, so there is no "
                "Taylor rule rate."
            )

        years = pd.period_range(
            min(inflation_rate.index.min(), output_gap.index.min()),
            max(inflation_rate.index.max(), output_gap.index.max()),
            freq="Y",
        )
        policy_rate = (
            daily_policy_rate.groupby(daily_policy_rate.index.asfreq("Y")).mean()
            if not daily_policy_rate.empty
            else pd.DataFrame(index=years)
        ).reindex(years)

        if "Euro Area" in policy_rate:
            for country, year in EURO_ADOPTION_YEARS.items():
                in_euro_area = policy_rate.index.year >= year
                own_rate = (
                    policy_rate[country]
                    if country in policy_rate
                    else pd.Series(float("nan"), index=policy_rate.index)
                )
                policy_rate[country] = own_rate.where(
                    ~in_euro_area, policy_rate["Euro Area"]
                )

        output_gap_weight = 0.5 if method == "original" else 1.0
        rules = {}
        for country in inflation_rate.columns.intersection(output_gap.columns):
            inputs = pd.DataFrame(
                {
                    "Inflation Rate": inflation_rate[country],
                    "Output Gap": output_gap[country],
                    "Policy Rate": (
                        policy_rate[country] if country in policy_rate else float("nan")
                    ),
                },
                index=years,
            )
            taylor_rule_rate = monetary_policy_model.get_taylor_rule(
                inputs["Inflation Rate"],
                inputs["Output Gap"],
                neutral_rate=neutral_rate,
                inflation_target=inflation_target,
                output_gap_weight=output_gap_weight,
            )

            if method == "inertial":
                # Four quarterly adjustments in a year.
                taylor_rule_rate = monetary_policy_model.get_inertial_taylor_rule(
                    taylor_rule_rate,
                    inputs["Policy Rate"].shift(1),
                    smoothing=smoothing**4,
                )

            inputs["Taylor Rule Rate"] = taylor_rule_rate
            inputs["Policy Rate Gap"] = inputs["Policy Rate"] - taylor_rule_rate
            rules[country] = inputs

        if not rules:
            raise ValueError(
                "No country has both an inflation rate and an output gap, so there is no "
                "Taylor rule rate."
            )

        taylor_rule = pd.concat(rules, axis=1)
        taylor_rule.columns.names = ["Country", None]

        return finalize_dataset(
            dataset=taylor_rule,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Taylor Rule",
            countries=countries,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_yield_curve_recession_probability(
        self,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the yield curve recession probability: the chance of a US recession twelve months ahead that the spread
        of the 10-year Treasury yield over the 3-month Treasury bill implies, as the New York Fed calculates it.

        The yield curve recession probability is the chance of a US recession twelve months ahead that the spread of the
        10-year Treasury yield over the 3-month Treasury bill implies. Estrella and Mishkin (1996, 1998) showed that this
        term spread predicts US recessions two to six quarters ahead better than other financial and macroeconomic
        indicators. The Federal Reserve Bank of New York publishes the probability each month from a probit fitted on the
        monthly average spread, the form Estrella and Trubin (2006) use, with an intercept of -0.5333 and a slope of
        -0.6330 on the spread in percentage points. These are the New York Fed's coefficients: they reproduce every
        probability of its published file (allmonth.xls). Estrella and Trubin's own estimate on 1959-2005 Treasury data
        is -0.6045 and -0.7374.

        The 3-month yield is the bond-equivalent yield of the 3-month bill, both yields are monthly averages and the term
        spread is in percentage points. N is the standard normal cumulative distribution function, Bill Yield and Bill
        Discount Rate are those of the 3-month bill and Bond Yield the 10-year yield. The formula is as follows:

        - Bill Yield = 365 * Bill Discount Rate / (360 - 91 * Bill Discount Rate)
        - Term Spread = Bond Yield - Bill Yield
        - Recession Probability(t+12) = N(-0.5333 - 0.6330 * Term Spread)

        The probability of a month is that of a recession twelve months later (the New York Fed dates it in the month it
        forecasts), between 0 and 1. Yields and the spread are decimals (0.01 for 1%).

        For more information, see the following sources:

        - Estrella, A. and Mishkin, F. S. (1996). "The Yield Curve as a Predictor of U.S. Recessions." Current
          Issues in Economics and Finance, 2(7), Federal Reserve Bank of New York.
        - Estrella, A. and Mishkin, F. S. (1998). "Predicting U.S. Recessions: Financial Variables as Leading
          Indicators." Review of Economics and Statistics, 80(1), 45-61.
        - Estrella, A. and Trubin, M. R. (2006). "The Yield Curve as a Leading Indicator: Some Practical Issues."
          Current Issues in Economics and Finance, 12(5), Federal Reserve Bank of New York.
        - Federal Reserve Bank of New York. Recession probability file (allmonth.xls), the source of the coefficients.
        - Federal Reserve Bank of New York. "The Yield Curve as a Leading Indicator."
          https://www.newyorkfed.org/research/capital_markets/ycfaq

        Also known as: recession probability, yield curve model, term spread probit, New York Fed recession
        probability.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity
          (GS10):
          https://fred.stlouisfed.org/series/GS10
        - FRED (Federal Reserve Bank of St. Louis), 3-Month Treasury Bill Secondary Market Rate, Discount Basis (TB3MS):
          https://fred.stlouisfed.org/series/TB3MS
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "pct_change", "yoy", "zscore:60" or "hp_cycle" (Hodrick-Prescott),
                before growth and the date range, on the history before the start date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int | list[int], optional): The number of periods to lag the growth data by. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The 10-Year Yield, 3-Month Yield, Term Spread and Recession Probability per month.

        Notes:
        - With a FRED API key the rates are the New York Fed's own: the monthly average 10-year constant maturity
          yield (GS10) and the 3-month bill secondary market rate (TB3MS), converted from its discount basis, from
          1934. Without one they are the monthly averages of the U.S. Department of the Treasury's daily par yield
          curve from 1990, whose 3-month yield is already bond-equivalent and runs up to about 0.07 percentage points
          above the converted secondary market rate, about 0.01 of probability.
        - The current month is the average of its days so far.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2026-01-01',
            end_date='2026-10-31',
            fred_api_key='FRED_API_KEY',
        )

        economics.get_yield_curve_recession_probability()
        ```

        Which returns:

        |         |   10-Year Yield |   3-Month Yield |   Term Spread |   Recession Probability |
        |:--------|----------------:|----------------:|--------------:|------------------------:|
        | 2026-01 |          0.0421 |          0.0365 |        0.0056 |                  0.1878 |
        | 2026-02 |          0.0413 |          0.0368 |        0.0045 |                  0.2073 |
        | 2026-03 |          0.0425 |          0.0369 |        0.0056 |                  0.188  |
        | 2026-04 |          0.0432 |          0.0369 |        0.0063 |                  0.1763 |
        | 2026-05 |          0.0448 |          0.0368 |        0.008  |                  0.1498 |
        | 2026-06 |          0.0447 |          0.0375 |        0.0072 |                  0.1606 |
        | 2026-07 |          0.046  |          0.0382 |        0.0078 |                  0.1519 |
        | 2026-08 |          0.0468 |          0.0381 |        0.0087 |                  0.1388 |
        | 2026-09 |          0.0499 |          0.0403 |        0.0096 |                  0.1276 |
        | 2026-10 |          0.0513 |          0.0415 |        0.0098 |                  0.1242 |
        """
        # Growth, lag and transform steps need the months before the start date.
        history_start = buffered_start_date(self._start_date, "monthly")

        if self._fred_api_key:
            rates = fred_model.get_term_spread_yields(
                history_start, self._end_date, self._fred_api_key
            )

            if rates.empty:
                raise ValueError(
                    "The 10-year Treasury yield and 3-month Treasury bill rate could not be "
                    "retrieved from FRED."
                )

            rates["3-Month Yield"] = rates.pop("3-Month Discount Rate").map(
                lambda discount_rate: bond_model.get_bond_equivalent_yield(
                    discount_rate, NEW_YORK_FED_BILL_DAYS
                )
            )
        else:
            yield_curve = treasury_model.get_yield_curve(
                "nominal", history_start, self._end_date
            )

            if yield_curve.empty:
                raise ValueError(
                    "The Treasury par yield curve could not be retrieved, so there is no term spread."
                )

            rates = (
                yield_curve[["10 Yr", "3 Mo"]]
                .rename(columns={"10 Yr": "10-Year Yield", "3 Mo": "3-Month Yield"})
                .groupby(yield_curve.index.asfreq("M"))
                .mean()
            )

        rates["Term Spread"] = rates["10-Year Yield"] - rates["3-Month Yield"]
        rates["Recession Probability"] = (
            monetary_policy_model.get_yield_curve_recession_probability(
                rates["Term Spread"]
            )
        )
        rates.index.name = None

        return finalize_dataset(
            dataset=rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_mortgage_rate_30_year(
        self,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the weekly average 30-year fixed mortgage rate in the United States (Freddie Mac's Primary Mortgage Market
        Survey): what new home buyers pay to borrow.

        The 30-year fixed mortgage rate is the rate US households borrow at to buy a home, and one of the clearest single
        transmission points from Federal Reserve policy to the real economy. It answers what a new home buyer pays to
        borrow, which drives housing affordability and demand.

        Freddie Mac publishes it weekly in its Primary Mortgage Market Survey, on Thursdays, as the average of the rates
        on loans offered from the previous Thursday through Wednesday, not seasonally adjusted, and FRED republishes it.
        The rates come from the applications lenders submit to Freddie Mac for conventional, conforming, fixed-rate loans
        to buy an owner-occupied single-family home, for borrowers with good to excellent credit and a 20% down payment.
        The rate is a decimal fraction per annum (0.0648 for 6.48%).

        It moves with, but is not identical to, the 10-year Treasury yield plus a credit and prepayment spread, since most
        30-year mortgages are repaid or refinanced long before they mature. That spread widens when rates are volatile, as
        the prepayment option borrowers hold is worth more, and when demand for mortgage-backed securities weakens. A
        higher rate raises the monthly payment of a new loan and prices marginal buyers out of the market before builders
        scale back new projects, so it is the interest-rate complement to housing starts. It compares with its own
        history, with the 10-year Treasury yield and with the outstanding mortgage rates households actually pay.

        The rate applies to new loans only: most households hold fixed-rate mortgages taken out earlier, so a rise reaches
        their payments only when they move or refinance, and the gap between the new and the outstanding rate can lock
        owners into their homes. It is the rate for a well-qualified borrower; others pay more, and the points and fees
        paid upfront to lower the rate are not in it. Freddie Mac moved the survey from a weekly poll of lenders to the
        rates in loan applications, so the long history joins two methods. Weekly figures move with single days of bond
        market volatility.

        Close relatives are the outstanding mortgage rates, the housing starts, the house prices, the long-term interest
        rate and the central bank policy rate.

        For more information, see the following source:

        - Freddie Mac, About the Primary Mortgage Market Survey: https://www.freddiemac.com/pmms/about-pmms

        Also known as: 30-year mortgage rate, Freddie Mac PMMS rate.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), 30-Year Fixed Rate Mortgage Average in the United States
          (MORTGAGE30US):
          https://fred.stlouisfed.org/series/MORTGAGE30US
        - Freddie Mac, Primary Mortgage Market Survey, 30-year fixed rate (PMMS_history):
          https://www.freddiemac.com/pmms/docs/PMMS_history.csv

        Args:
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
            moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over
            trailing periods. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A single-column ("United States") DataFrame of the weekly
            average 30-year fixed mortgage rate, as a decimal fraction per annum.

        Notes:
        - FRED publishes the rate in percentage points; it is rescaled so that every rate the Finance Toolkit returns
          is a decimal fraction.
        - The data comes from Freddie Mac's Primary Mortgage Market Survey directly without a FRED API key, and from
          FRED when a FRED API key is set on the Economics class; both give the same figures.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date="2025-12-31")

        economics.get_mortgage_rate_30_year()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-12-04 |          0.0619 |
        | 2025-12-11 |          0.0622 |
        | 2025-12-18 |          0.0621 |
        | 2025-12-24 |          0.0618 |
        | 2025-12-31 |          0.0615 |
        """
        # FRED republishes these figures, so it is used when a key is set and
        # Freddie Mac otherwise.
        mortgage_rate_30_year = (
            fred_model.get_mortgage_rate_30_year(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else freddie_mac_model.get_mortgage_rate_30_year()
        )

        return finalize_dataset(
            dataset=mortgage_rate_30_year,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_outstanding_mortgage_rates(
        self,
        market: str = "all",
        region: str = "United States",
        weighting: str = "loans",
        cumulative: bool = False,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the distribution of the interest rates US homeowners pay on the mortgages they already have, from the
        National Mortgage Database of the FHFA.

        The outstanding mortgage rates are the interest rates US homeowners pay on the mortgages they already have. The
        National Mortgage Database (NMDB) of the FHFA gives the share of the mortgages outstanding at the end of each
        quarter with a contract interest rate below 3%, between 3% and 4%, 4% and 5%, 5% and 6%, and at or above 6%, next
        to their average rate.

        This is the measure of the mortgage rate "lock-in": a homeowner with a rate well below the rate on a new mortgage
        (see the 30-year mortgage rate) gives that rate up when moving, so the further the outstanding rates lie below
        the market rate, the fewer existing homes come up for sale. The share of mortgages below 3%, 4%, 5% and 6%
        (cumulative) is to be compared with the rate on a new mortgage.

        The Market Rate Gap makes that comparison: the 30-year fixed rate on a new mortgage (the quarterly average of
        Freddie Mac's weekly Primary Mortgage Market Survey, the 30-year mortgage rate) minus the average
        rate of the outstanding mortgages. A positive gap means the average homeowner would pay more on a new mortgage.
        Batzer, Coste, Doerner and Seiler (2024) measure the lock-in of a mortgage as the points by which the market rate
        exceeds its origination rate (each point lowers the probability of a sale by 18.1%); Fonseca and Liu (2024) use
        the same difference with the opposite sign, the mortgage rate delta.

        The cumulative share below X% (4, 5 or 6) adds up the published buckets below it, with $$Share Below_3$$ the share
        below 3% and $$Share_k$$ the share from k% up to ($$k + 1$$)%. The Market Rate is the average of the weekly
        30-year fixed mortgage rates $$Rate_w$$ surveyed in the quarter. The formula is as follows:

        - Share Below_X = Share Below_3 + sum(k=3..X-1, Share_k)
        - Market Rate = mean(Rate_w)
        - Market Rate Gap = Market Rate - Average Rate

        The NMDB is a 1-in-20 sample of the closed-end first-lien residential mortgages reported to one of the three
        national credit bureaus, quarterly from 2013 Q1 and published about three months after the quarter ends. The rate
        is the contract interest rate at origination, a nominal annual rate (compounded monthly for the usual monthly
        payments), so an adjustable rate mortgage counts at its initial rate. Each market is a subset of all mortgages,
        as the FHFA defines them:
        - All Mortgages: every closed-end first-lien single-family mortgage in the NMDB.
        - Enterprise: the mortgages acquired by Fannie Mae and Freddie Mac (that are not
          guaranteed by a government agency).
        - Government: the government insured, guaranteed or direct mortgages (FHA, VA,
          USDA).
        - Other Conventional: the remaining conventional mortgages (jumbo mortgages, bank
          portfolios, private label pools, credit unions and the Federal Home Loan Bank
          programs).

        The shares come in two weightings, as the FHFA publishes them: by the number of mortgages ("loans", VALUE1 in the
        NMDB files, "weighted by the number of mortgages at the end of the quarter") and by the unpaid principal balance
        ("balance", VALUE2, "weighted by the value of the unpaid principal balance (UPB) of the mortgage as of the end of
        the quarter"), see the NMDB Aggregate Statistics Data Dictionary.

        See the data: https://www.fhfa.gov/data/national-mortgage-database-aggregate-statistics

        The outstanding mortgage rates show the share of existing mortgages below each rate bucket, so the cumulative
        shares say how many homeowners hold a loan below 3%, 4%, 5% or 6%. The Market Rate Gap is the 30-year rate on a
        new mortgage minus the average rate on outstanding loans, so a positive gap means the average homeowner would
        pay more to move, and the larger the gap the more homeowners are locked into their current loan. Read the gap
        beside the shares below the market rate, since a gap of the same size means little if few homeowners hold loans
        below it.

        For more information, see the following sources:

        - Batzer, R.M., Coste, J.R., Doerner, W.M., & Seiler, M.J. (2024). "The Lock-In
          Effect of Rising Mortgage Rates." FHFA Working Paper 24-03.
        - Fonseca, J., & Liu, L. (2024). "Mortgage Lock-In, Mobility, and Labor
          Reallocation." The Journal of Finance, 79(6), 3729-3772.

        Also known as: mortgage rate lock-in, outstanding mortgage rate distribution.

        Args:
            market (str, optional): The market of the mortgages. Options are: "all" (every mortgage),
                "enterprise" (Fannie Mae and Freddie Mac), "government" (government-backed mortgages),
                "other conventional" (other conventional mortgages).
                Defaults to "all".
            region (str, optional): The area. Options are: "United States" (the country), "Northeast",
                "Midwest", "South", "West" (the census regions), "New England", "Middle Atlantic", "East North
                Central", "West North Central", "South Atlantic", "East South Central", "West South Central",
                "Mountain", "Pacific" (the census divisions), "United States Rural" (rural areas), "United
                States Non-Rural" (non-rural areas). Defaults to "United States".
            weighting (str, optional): How the shares and the average rate are weighted. Options are: "loans"
                (by the number of mortgages), "balance" (by their unpaid principal balance). Defaults to
                "loans".
            cumulative (bool, optional): Whether to return the share of mortgages below 3%,
                4%, 5% and 6% instead of the share per bucket. Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The quarterly shares of the outstanding mortgages per rate bucket
            ("Below 3%", "3% to 4%", "4% to 5%", "5% to 6%" and "6% and Above", or "Below 3%"
            to "Below 6%" cumulatively), their "Average Rate", the "Market Rate" of a
            new 30-year fixed mortgage and the "Market Rate Gap" between the two, all as
            decimals (0.192 for 19.2%).

        Notes:
        - The FHFA publishes the shares in percent with one decimal and the average rate
          with one decimal (4.4%), so the buckets add up to 100% within rounding (100.1%
          for example) and a cumulative share is the sum of the rounded buckets below it.
          The average rate moves in steps of 0.1 point, so it can stay the same for several
          quarters, and the NMDB has no finer measure of it; the shares, such as the share
          below 4%, show the slower drift within such a step. The Market Rate Gap carries the
          same rounding of up to 0.05 point.
        - The Market Rate is the average of the weekly surveys dated (on a Thursday) in the
          quarter, 12 to 14 of them, and the Average Rate is that of the mortgages
          outstanding at the end of the quarter, so both belong to the same quarter. The
          Market Rate is that of a conventional conforming 30-year fixed mortgage for
          every market, region and weighting.
        - The NMDB is published about three months after a quarter ends, so the table, the
          Market Rate included, ends at the latest quarter of the NMDB.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date="2026-06-30")

        economics.get_outstanding_mortgage_rates(cumulative=True)[
            ["Below 3%", "Below 4%", "Average Rate", "Market Rate", "Market Rate Gap"]
        ]
        ```

        Which returns:

        | Date   |   Below 3% |   Below 4% |   Average Rate |   Market Rate |   Market Rate Gap |
        |:-------|-----------:|-----------:|---------------:|--------------:|------------------:|
        | 2025Q1 |      0.205 |      0.531 |          0.043 |        0.0683 |            0.0253 |
        | 2025Q2 |      0.202 |      0.521 |          0.043 |        0.0679 |            0.0249 |
        | 2025Q3 |      0.198 |      0.51  |          0.044 |        0.0657 |            0.0217 |
        | 2025Q4 |      0.195 |      0.501 |          0.044 |        0.0623 |            0.0183 |
        | 2026Q1 |      0.193 |      0.494 |          0.044 |        0.0611 |            0.0171 |
        | 2026Q2 |      0.192 |      0.491 |          0.044 |        0.0641 |            0.0201 |
        """
        markets = {
            "all": "All Mortgages",
            "enterprise": "Enterprise Acquisitions",
            "government": "Government / Non-Conventional",
            "other conventional": "Other Conventional Market",
        }
        # The FHFA's own names of the markets are accepted as well.
        markets.update({name.lower(): name for name in markets.values()})
        weightings = {"loans": "Loans", "balance": "Balance"}

        if market.lower().strip() not in markets:
            raise InvalidArgumentError(
                f"Please choose 'all', 'enterprise', 'government' or 'other conventional' "
                f"for the market parameter, not '{market}'."
            )
        if weighting.lower().strip() not in weightings:
            raise InvalidArgumentError(
                f"Please choose 'loans' or 'balance' for the weighting parameter, not "
                f"'{weighting}'."
            )

        interest_rates = fhfa_model.get_outstanding_mortgage_interest_rates()

        # The FHFA unreachable (logged as such) leaves nothing to select from.
        if interest_rates.empty:
            return interest_rates

        regions = {
            name.lower(): name for name in interest_rates.columns.unique(level="Region")
        }
        if region.lower().strip() not in regions:
            raise InvalidArgumentError(
                f"The FHFA has no outstanding mortgage statistics for '{region}'. Please "
                f"choose one of {', '.join(sorted(regions.values()))}."
            )

        buckets = list(fhfa_model.INTEREST_RATE_SERIES.values())[1:]
        selection = interest_rates[
            (
                regions[region.lower().strip()],
                markets[market.lower().strip()],
                weightings[weighting.lower().strip()],
            )
        ]
        shares = selection[buckets]

        if cumulative:
            # The share below each threshold, the buckets below it added up; the share
            # at or above 6% is what remains, so it has no cumulative column.
            shares = shares.iloc[:, :-1].cumsum(axis=1, skipna=False)
            shares.columns = ["Below 3%", "Below 4%", "Below 5%", "Below 6%"]

        # The rate on a new mortgage per quarter: the average of the weekly surveys dated in the quarter, as FRED averages MORTGAGE30US to a quarter. The FRED request starts at the start of the quarter of the start date, so the first quarter is averaged over all its weeks.  # noqa: E501
        weekly_market_rate = (
            fred_model.get_mortgage_rate_30_year(
                str(pd.Period(self._start_date, freq="Q").start_time.date()),
                self._end_date,
                self._fred_api_key,
            )
            if self._fred_api_key
            else freddie_mac_model.get_mortgage_rate_30_year()
        )["United States"].dropna()
        market_rate = weekly_market_rate.groupby(
            weekly_market_rate.index.asfreq("Q")
        ).mean()

        outstanding_mortgage_rates = pd.concat(
            [shares, selection[["Average Rate"]]], axis=1
        )
        outstanding_mortgage_rates["Market Rate"] = market_rate.reindex(
            outstanding_mortgage_rates.index
        )
        outstanding_mortgage_rates["Market Rate Gap"] = (
            outstanding_mortgage_rates["Market Rate"]
            - outstanding_mortgage_rates["Average Rate"]
        )
        outstanding_mortgage_rates.columns.name = None

        return finalize_dataset(
            dataset=outstanding_mortgage_rates,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    def _get_united_states_inflation_curve(
        self, curve: str, start_date: str
    ) -> pd.DataFrame:
        """
        Retrieves the US real yield curve or breakeven inflation curve from the U.S.
        Department of the Treasury, with the maturities labelled as elsewhere ("5Y" and
        "5Y5Y" for the 5-year, 5-year forward rate).

        Args:
            curve (str): "real" or "breakeven".
            start_date (str): The start date (YYYY-MM-DD).

        Returns:
            pd.DataFrame: The curve, indexed by day with a column per maturity.
        """
        # The Treasury publishes the TIPS yields at the end of each business day; FRED
        # republishes them (DFII) a day later, so the latest day would be missing.
        values = (
            treasury_model.get_real_yield_curve(start_date, self._end_date)
            if curve == "real"
            else treasury_model.get_breakeven_inflation_expectations(
                start_date, self._end_date
            )
        )

        return values.rename(
            columns=lambda column: (
                "5Y5Y"
                if column == "5 Year, 5 Year Forward"
                else column.replace(" Year", "Y")
            )
        )

    def _get_bank_of_england_curve(self, curve: str, start_date: str) -> pd.DataFrame:
        """
        Retrieves a Bank of England spot curve at whole-year maturities.

        Args:
            curve (str): "real" or "inflation".
            start_date (str): The start date (YYYY-MM-DD).

        Returns:
            pd.DataFrame: The curve, indexed by day with a column per whole-year maturity.
        """
        values = boe_model.get_spot_curve(curve, start_date, self._end_date)

        # The Bank of England estimates the curve in steps of half a year; the whole years
        # keep the columns comparable with the other countries.
        return values[
            [column for column in values.columns if float(column[:-1]).is_integer()]
        ]

    @handle_errors
    @stop_at_unreachable_sources()
    def get_real_yield_curve(
        self,
        countries: list[str] | str | None = None,
        period: str = "daily",
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the real yield curve of a variety of countries: the yields of inflation-linked government bonds, which pay
        a return on top of inflation, by maturity.

        The real yield curve is the yields of inflation-linked government bonds by maturity: bonds that pay a return on
        top of inflation. Together with the nominal curve (see the government bond yield curve) it gives the
        inflation the bond market expects (see the breakeven inflation expectations).

        Every curve comes from the official source:
        - United States: the U.S. Department of the Treasury's real par yield curve of
          Treasury Inflation-Protected Securities (TIPS), 5, 7, 10, 20 and 30 years, from
          2003, the figures FRED republishes a day later as DFII.
        - United Kingdom: the Bank of England's real spot curve of index-linked gilts, 3 to
          40 years, from 1985. Index-linked gilts pay the Retail Prices Index (RPI).
        - Germany: the real yields of the inflation-linked German federal securities the
          Bundesbank publishes, interpolated to constant maturities between 3 and 30 years
          from 2014. Germany has four to six of these bonds outstanding at a time, so only
          the maturities between its shortest (at least two years) and longest bond are
          filled. The bonds are indexed to euro area inflation (HICP excluding tobacco).

        Yields are decimal fractions per annum (0.0174 for 1.74%).

        Each point on the real yield curve is the real return on an inflation-linked government bond at that maturity,
        as a decimal per annum, so 0.02 is a yield of 2% above inflation. Read the real curve together with the nominal
        curve, since the gap between the two is the inflation the bond market expects, and a change in one without the
        other says the expectation moved. The index and the maturities differ by country, such as the retail price index
        for the United Kingdom and euro area inflation excluding tobacco for Germany, so compare the shape of each
        country's curve over time rather than its level against another country.

        Also known as: TIPS yield curve, real Treasury yield curve, index-linked gilt curve,
        Bund linker real yields, inflation-linked bond yields.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Real Yield Curve Rates (par-real-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve
        - Bank of England, UK real and implied inflation spot curves (yield curve archive):
          https://www.bankofengland.co.uk/statistics/yield-curves
        - Deutsche Bundesbank, yields of inflation-linked federal securities and the term structure (BBSIS, BBSSY):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from
                "United States", "United Kingdom" and "Germany". Defaults to None, which
                retrieves every country.
            period (str, optional): The frequency of the data. Options are: "daily" (daily data), "weekly" (weekly
                data), "monthly" (monthly data). Defaults to "daily".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
            moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over
            trailing periods. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The real yields as decimals, indexed by date with a column per
            country and maturity.

        Notes:
        - There is one column per country and maturity. Weekly and monthly periods take the curve on the last trading
          day of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        real_yield_curve = economics.get_real_yield_curve(period='monthly')

        real_yield_curve.xs('10Y', axis=1, level='Maturity')
        ```

        Which returns:

        |         |   United States |   United Kingdom |   Germany |
        |:--------|----------------:|-----------------:|----------:|
        | 2026-04 |          0.0194 |           0.0154 |    0.0075 |
        | 2026-05 |          0.0207 |           0.0155 |    0.0084 |
        | 2026-06 |          0.022  |           0.0172 |    0.0095 |
        | 2026-07 |          0.0247 |           0.0188 |    0.0106 |
        | 2026-08 |          0.0244 |           0.0184 |    0.0108 |
        | 2026-09 |          0.0293 |           0.02   |    0.0132 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "real yield curve"
        )

        real_yield_curve = self._collect_country_curves(
            {
                "United States": lambda start: self._get_united_states_inflation_curve(
                    "real", start
                ),
                "United Kingdom": lambda start: self._get_bank_of_england_curve(
                    "real", start
                ),
                "Germany": lambda start: bundesbank_model.get_real_yield_curve(
                    start, self._end_date
                ),
            },
            countries,
            period,
            "real yield curve",
        )

        return finalize_dataset(
            dataset=real_yield_curve,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    @stop_at_unreachable_sources()
    def get_breakeven_inflation_expectations(
        self,
        countries: list[str] | str | None = None,
        period: str = "daily",
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the market-implied (Q-measure) breakeven inflation of a variety of countries by maturity: the inflation at
        which nominal and inflation-linked government bonds earn the same.

        Breakeven inflation is the inflation at which nominal and inflation-linked government bonds of the same maturity
        earn the same. It is the inflation the bond market implies (under the Q-measure), including an
        inflation risk premium; see the inflation expectations for the expectations of professional forecasters instead.

        Every curve comes from the official source:
        - United States: the U.S. Department of the Treasury's nominal minus real (TIPS) par
          yields, 5, 7, 10, 20 and 30 years from 2003, plus the 5-year, 5-year forward rate
          ("5Y5Y"), the average inflation expected over the five years starting five years
          from now, with the formulas FRED uses for T5YIE, T10YIE and T5YIFR.
        - United Kingdom: the Bank of England's implied inflation spot curve, 3 to 40 years,
          from 1985. It is measured against the Retail Prices Index (RPI), which index-linked
          gilts pay and which has run above CPI inflation.
        - Germany: the nominal term structure of German federal securities at the remaining
          maturity of each inflation-linked federal security minus its real yield,
          interpolated to constant maturities between 3 and 30 years from 2014. The bonds are
          indexed to euro area inflation (HICP excluding tobacco), which makes this the
          euro area's market-implied inflation expectation, priced off its benchmark issuer,
          and a free proxy for euro area inflation swaps, which are licensed data. Only the
          maturities between the shortest (at least two years) and longest bond are filled.

        Rates are decimal fractions per annum (0.0221 for 2.21%).

        Investors compare breakeven inflation with their own inflation view to choose between nominal and
        inflation-linked bonds. Besides the inflation risk premium, it holds a liquidity premium: inflation-linked bonds
        trade less easily than nominal bonds, which lowers breakevens, most visibly in market stress (2008, March 2020),
        when they fell further than inflation expectations did.

        Also known as: breakeven inflation rate, market-implied inflation expectations, UK
        implied inflation, euro area breakeven inflation, Bund linker breakeven.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - U.S. Department of the Treasury, Daily Treasury Par Real Yield Curve Rates (par-real-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve
        - Bank of England, UK real and implied inflation spot curves (yield curve archive):
          https://www.bankofengland.co.uk/statistics/yield-curves
        - Deutsche Bundesbank, yields of inflation-linked federal securities and the term structure (BBSIS, BBSSY):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from
                "United States", "United Kingdom" and "Germany". Defaults to None, which
                retrieves every country.
            period (str, optional): The frequency of the data. Options are: "daily" (daily data), "weekly" (weekly
                data), "monthly" (monthly data). Defaults to "daily".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
            moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over
            trailing periods. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The breakeven inflation as decimals, indexed by date with a column
            per country and maturity.

        Notes:
        - There is one column per country and maturity. Weekly and monthly periods take the curve on the last trading
          day of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        breakeven_inflation = economics.get_breakeven_inflation_expectations(period='monthly')

        breakeven_inflation.xs('10Y', axis=1, level='Maturity')
        ```

        Which returns:

        |         |   United States |   United Kingdom |   Germany |
        |:--------|----------------:|-----------------:|----------:|
        | 2026-04 |          0.0246 |           0.0352 |    0.0234 |
        | 2026-05 |          0.0238 |           0.0331 |    0.0211 |
        | 2026-06 |          0.0224 |           0.0311 |    0.019  |
        | 2026-07 |          0.0228 |           0.0322 |    0.0208 |
        | 2026-08 |          0.0231 |           0.033  |    0.0221 |
        | 2026-09 |          0.0236 |           0.0341 |    0.0224 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "breakeven inflation"
        )

        breakeven_inflation = self._collect_country_curves(
            {
                "United States": lambda start: self._get_united_states_inflation_curve(
                    "breakeven", start
                ),
                "United Kingdom": lambda start: self._get_bank_of_england_curve(
                    "inflation", start
                ),
                "Germany": lambda start: bundesbank_model.get_breakeven_inflation(
                    start, self._end_date
                ),
            },
            countries,
            period,
            "breakeven inflation",
        )

        return finalize_dataset(
            dataset=breakeven_inflation,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    @stop_at_unreachable_sources()
    def get_yield_decomposition(
        self,
        countries: list[str] | str | None = None,
        maturities: list[str] | str = "10Y",
        period: str = "daily",
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Decompose the nominal government bond yield into the real yield and the breakeven inflation: how much of the
        yield pays for expected inflation.

        A nominal government bond yield consists of two parts: the real yield of the inflation-linked bond of the same
        maturity and the breakeven inflation, the part the market demands for inflation.

        - Nominal Yield = Real Yield + Breakeven Inflation

        A rise of the nominal yield is either a rise of real rates (tighter monetary policy, stronger growth, more supply
        of bonds) or of inflation compensation (a higher expectation of inflation or a larger inflation risk premium),
        and the split says which: a 5-year US yield up 0.14 with an unchanged breakeven rose on real rates alone. Next to
        each part comes its change since the previous period.

        The curves are those of the real yield curve and the breakeven inflation expectations, from the official sources:
        the U.S. Department of the Treasury (par yields, 5 to 30 years), the Bank of England (spot rates, 3 to 40 years)
        and, for Germany, the Bundesbank (constant maturities between 3 and 30 years). Each source's breakeven is its
        nominal yield minus its real yield, so the parts add up to the nominal yield in that source's own compounding. UK
        breakevens are measured against the Retail Prices Index (RPI) and German ones against euro area inflation (HICP
        excluding tobacco).

        Also known as: nominal yield decomposition, inflation compensation.

        Data source:
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve
        - U.S. Department of the Treasury, Daily Treasury Par Real Yield Curve Rates (par-real-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve
        - Bank of England, UK real and implied inflation spot curves (yield curve archive):
          https://www.bankofengland.co.uk/statistics/yield-curves
        - Deutsche Bundesbank, yields of inflation-linked federal securities and the term structure (BBSIS, BBSSY):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets

        Args:
            countries (list[str] | str | None, optional): The countries, from the United
                States, the United Kingdom and Germany. Defaults to None, which is all three.
            maturities (list[str] | str, optional): The maturities, such as "5Y" or
                ["5Y", "10Y"], each one both curves of a country have. Defaults to "10Y".
            period (str, optional): The frequency of the data: the                 curve on the last trading day of
                each week or month. Options are: "daily" (daily data), "weekly" (weekly data), "monthly" (monthly
                data). Defaults to "daily".
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "pct_change", "yoy", "zscore:60" or "hp_cycle" (Hodrick-Prescott),
                before growth and the date range, on the history before the start date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int | list[int], optional): The number of periods to lag the growth data by. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Nominal Yield, Real Yield, Breakeven Inflation and their Nominal
            Change, Real Change and Breakeven Change per country and maturity, with the dates
            as the index.

        Notes:
        - The changes are the difference with the previous period the country has a curve for, in decimals (0.0014
          for 14 basis points), so a market holiday is not a change. The first period of the date range has no change.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-11-02', end_date='2026-11-10')

        economics.get_yield_decomposition(
            countries=['United States', 'Germany'], maturities='5Y'
        ).xs(('United States', '5Y'), axis=1)
        ```

        Which returns:

        |            |   Nominal Yield |   Real Yield |   Breakeven Inflation |   Nominal Change |   Real Change |   Breakeven Change |
        |:-----------|----------------:|-------------:|----------------------:|-----------------:|--------------:|-------------------:|
        | 2026-11-02 |          0.047  |       0.0231 |                0.0239 |                  |               |                    |
        | 2026-11-03 |          0.0474 |       0.0235 |                0.0239 |           0.0004 |        0.0004 |             0      |
        | 2026-11-04 |          0.0469 |       0.0239 |                0.023  |          -0.0005 |        0.0004 |            -0.0009 |
        | 2026-11-05 |          0.0459 |       0.0233 |                0.0226 |          -0.001  |       -0.0006 |            -0.0004 |
        | 2026-11-06 |          0.0464 |       0.0235 |                0.0229 |           0.0005 |        0.0002 |             0.0003 |
        | 2026-11-09 |          0.0467 |       0.0242 |                0.0225 |           0.0003 |        0.0007 |            -0.0004 |
        | 2026-11-10 |          0.0481 |       0.0256 |                0.0225 |           0.0014 |        0.0014 |             0      |
        """
        maturities = [
            str(maturity).strip().upper()
            for maturity in helpers.split_values(maturities)
        ]
        # Unrounded, so the parts add up and the changes are exact; rounded once at the end.
        unrounded = 12
        real_yield = self.get_real_yield_curve(
            countries=countries, period=period, rounding=unrounded
        )

        # Either part failing (logged by its own method) leaves nothing to decompose, so
        # the breakeven inflation is not asked for without a real yield.
        if real_yield.empty:
            return pd.DataFrame()

        breakeven_inflation = self.get_breakeven_inflation_expectations(
            countries=countries, period=period, rounding=unrounded
        )

        if breakeven_inflation.empty:
            return pd.DataFrame()

        decompositions = {}
        for country, maturity in itertools.product(
            dict.fromkeys(real_yield.columns.get_level_values(0)), maturities
        ):
            if (country, maturity) not in real_yield.columns or (
                country,
                maturity,
            ) not in breakeven_inflation.columns:
                logger.warning(
                    "%s has no %s real yield and breakeven inflation, so it is left out.",
                    country,
                    maturity,
                )
                continue

            parts = pd.DataFrame(
                {
                    "Real Yield": real_yield[(country, maturity)],
                    "Breakeven Inflation": breakeven_inflation[(country, maturity)],
                }
            ).dropna()
            parts.insert(
                0, "Nominal Yield", parts["Real Yield"] + parts["Breakeven Inflation"]
            )
            changes = parts.diff()
            changes.columns = ["Nominal Change", "Real Change", "Breakeven Change"]
            decompositions[(country, maturity)] = pd.concat([parts, changes], axis=1)

        if not decompositions:
            raise ValueError(
                f"No country has a {', '.join(maturities)} real yield and breakeven inflation; the "
                "maturities run from 5 to 30 years for the United States and from 3 years "
                "for the United Kingdom and Germany."
            )

        decomposition = pd.concat(decompositions, axis=1)
        decomposition.columns.names = ["Country", "Maturity", None]

        return finalize_dataset(
            dataset=decomposition,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            axis="rows",
            apply_slice=False,
        )

    @handle_errors
    def get_model_inflation_expectations(
        self,
        maturity_years: list[int] | str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the US inflation expected over the next 1 to 30 years by the model of the Federal Reserve Bank of
        Cleveland, which combines Treasury yields, inflation data, inflation swaps and survey forecasts, monthly from
        1982.

        Model-based inflation expectations are the inflation expected over the next 1 to 30 years as a model of the
        Federal Reserve Bank of Cleveland estimates them, monthly from 1982, from Treasury yields, inflation data,
        inflation swaps and survey forecasts. Breakeven inflation (see the breakeven inflation expectations) is the gap
        between nominal and real Treasury yields, which also holds an inflation risk premium and the liquidity premium of
        TIPS; survey forecasts (see the inflation expectations) hold neither but come from a few forecasters a few times
        a year. The Cleveland Fed's model splits the nominal Treasury yields into the expected inflation, the inflation
        risk premium, the real risk premium and the real interest rate.

        The expected inflation of each horizon is the average yearly CPI inflation over the next 1 to 30 years, a decimal
        fraction (0.0304 for 3.04%).

        The model inflation expectations are the average CPI inflation the model expects over each horizon from 1 to 30
        years, as a decimal, so 0.0304 is 3.04% a year. Reading the horizons against each other shows the expected path
        of inflation, and a long horizon above a short one says the model expects inflation to pick up. Because the
        model splits the Treasury yields into expected inflation and premia from estimated inputs, compare it with the
        breakeven and survey measures, since the three can disagree when the premia change.

        For more information, see the following sources:

        - Haubrich, J., Pennacchi, G., & Ritchken, P. (2012). Inflation Expectations, Real Rates, and Risk Premia:
          Evidence from Inflation Swaps. The Review of Financial Studies, 25(5), 1588-1629.
          https://doi.org/10.1093/rfs/hhs003

        Also known as: Cleveland Fed inflation expectations, model-based inflation expectations, expected inflation
        term structure.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Expected Inflation, 1 to 30 years (Federal Reserve Bank of Cleveland)
          (EXPINF1YR to EXPINF30YR):
          https://fred.stlouisfed.org/series/EXPINF1YR

        Args:
            maturity_years (list[int] | str | None, optional): The horizons in years, from 1 to 30, e.g. [1, 5, 10]
                (or "1,5,10"). Defaults to None, which retrieves 1, 2, 5, 10, 20 and 30 years.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 1982, so any window fits. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The expected inflation as decimals, indexed by month with a column per horizon ("1Y" to
            "30Y").

        Notes:
        - The data is the Federal Reserve Bank of Cleveland's, retrieved from FRED, one series per horizon; it
          requires a FRED API key.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2026-05-01', end_date='2026-11-30', fred_api_key="your_fred_api_key"
        )

        economics.get_model_inflation_expectations()
        ```

        Which returns:

        |         |     1Y |     2Y |     5Y |    10Y |    20Y |    30Y |
        |:--------|-------:|-------:|-------:|-------:|-------:|-------:|
        | 2026-05 | 0.0354 | 0.0298 | 0.026  | 0.0249 | 0.0249 | 0.0252 |
        | 2026-06 | 0.0304 | 0.0276 | 0.0253 | 0.0247 | 0.0249 | 0.0252 |
        | 2026-07 | 0.0239 | 0.0244 | 0.0243 | 0.0244 | 0.0249 | 0.0253 |
        | 2026-08 | 0.024  | 0.0247 | 0.0249 | 0.025  | 0.0254 | 0.0257 |
        | 2026-09 | 0.0266 | 0.0264 | 0.026  | 0.0258 | 0.026  | 0.0261 |
        | 2026-10 | 0.0298 | 0.0288 | 0.0278 | 0.0274 | 0.0271 | 0.027  |
        | 2026-11 | 0.0304 | 0.0287 | 0.0272 | 0.0267 | 0.0265 | 0.0266 |
        """
        if maturity_years is None:
            maturity_years = list(fred_model.EXPECTED_INFLATION_YEARS)
        elif isinstance(maturity_years, str):
            maturity_years = [
                int(float(years))
                for years in maturity_years.split(",")
                if years.strip()
            ]
        else:
            maturity_years = [int(years) for years in maturity_years]

        unknown = [
            years
            for years in maturity_years
            if years not in fred_model.EXPECTED_INFLATION_HORIZONS
        ]
        if unknown:
            raise InvalidArgumentError(
                f"The horizons {unknown} are not available: the Cleveland Fed publishes expected inflation for 1 to "
                "30 years, so pass maturity_years from 1 to 30, such as [1, 5, 10]."
            )
        helpers.require_fred_api_key(
            self._fred_api_key, "the Cleveland Fed's inflation expectations"
        )

        # Asked for in full, so the windows of the first rows shown do not depend on the start
        # date.
        expected_inflation = fred_model.get_expected_inflation(
            maturity_years, "1982-01-01", self._end_date, self._fred_api_key
        )

        return finalize_dataset(
            dataset=expected_inflation,
            indicator_name="Model Inflation Expectations",
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_inflation_expectations(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the inflation professional forecasters expect over the longer term, from surveys.

        Survey-based inflation expectations are the inflation professional forecasters expect over the longer term. Where
        breakeven inflation (see the breakeven inflation expectations) is the bond market's expectation, priced daily and
        including risk premia, these are the forecasters' own expectations, with no inflation risk or liquidity premium
        in them and a longer history.

        Every series comes from the official source:
        - Germany: the inflation Consensus Economics' forecasters expect over 5 and 10 years,
          monthly from 1989. The Bundesbank publishes the expected real interest rate, the
          yield on debt securities outstanding issued by German residents with a residual
          maturity of 5 to 6 (or 9 to 10) years minus the expected inflation, so adding that
          yield back gives the expected inflation.
        - Euro Area: the average longer-term (five years ahead) HICP inflation forecast of the
          ECB's quarterly Survey of Professional Forecasters, from 1999.

        Rates are decimal fractions (0.0223 for 2.23%).

        The survey inflation expectations are the longer-term inflation forecasts of professional forecasters, with no
        inflation risk or liquidity premium in them, so a move in them is a change in the forecasters' view. The gap
        between them and the breakeven inflation expectations is the premium and liquidity effects of the bond market,
        and the two measures are compared on the same horizon only. Germany and the euro area come from different
        surveys with different horizons, five and ten years for Germany and five years ahead for the euro area, so read
        each series on its own.

        For more information, see the following source:

        - European Central Bank, Survey of Professional Forecasters:
          https://www.ecb.europa.eu/stats/ecb_surveys/survey_of_professional_forecasters/html/index.en.html

        Also known as: survey-based inflation expectations, long-term inflation expectations,
        Consensus Economics inflation forecasts, Survey of Professional Forecasters.

        Data source:
        - Deutsche Bundesbank, survey-based inflation expectations (BBSEI):
          https://www.bundesbank.de/en/statistics/money-and-capital-markets
        - European Central Bank, Survey of Professional Forecasters, longer-term HICP inflation expectations
          (SPF/Q.U2.HICP.POINT.LT.Q.AVG):
          https://data.ecb.europa.eu/data/datasets/SPF

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from
                "Germany" and "Euro Area". Defaults to None, which retrieves every country.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data). Quarterly data takes the last month of each quarter. Defaults to None,
                which is quarterly when the Economics class was initialized with quarterly=True and otherwise the
                highest frequency available: monthly.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
            moving average). Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over
            trailing periods. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The expected inflation as decimals, indexed by month or quarter with
            a column per country and horizon.

        Notes:
        - There is one column per country and horizon. With monthly data each survey round of the ECB is shown from
          the first month of its quarter until the next round.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        economics.get_inflation_expectations().xs('5Y', axis=1, level='Maturity')
        ```

        Which returns:

        |         |   Germany |   Euro Area |
        |:--------|----------:|------------:|
        | 2026-04 |    0.0218 |      0.0203 |
        | 2026-05 |    0.0216 |      0.0203 |
        | 2026-06 |    0.0212 |      0.0203 |
        | 2026-07 |    0.0218 |      0.0204 |
        | 2026-08 |    0.0219 |      0.0204 |
        | 2026-09 |    0.0223 |      0.0204 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly"],
            "inflation expectations",
        )
        start_date = buffered_start_date(self._start_date, "monthly")

        sources = {
            "Germany": functools.partial(
                bundesbank_model.get_period_survey_inflation_expectations,
                start_date,
                self._end_date,
                period,
            ),
            "Euro Area": functools.partial(
                ecb_model.get_period_survey_inflation_expectations,
                start_date,
                self._end_date,
                period,
            ),
        }

        if countries is not None and not isinstance(countries, str | list | tuple):
            raise TypeError(
                "The countries must be a country name or a list of country names, such as "
                f"'Germany' or ['Germany', 'Euro Area'], not a {type(countries).__name__} ({countries!r})."
            )

        requested = normalize_requested_countries(countries, sources) or list(sources)

        if unavailable := [country for country in requested if country not in sources]:
            # Worded as missing data, so the MCP server reports it as a note.
            logger.warning(
                "No inflation expectations data is available for %s. They cover %s.",
                ", ".join(unavailable),
                ", ".join(sources),
            )

        expectations = {
            country: values
            for country in requested
            if country in sources and not (values := sources[country]()).empty
        }

        if not expectations:
            return pd.DataFrame()

        inflation_expectations = pd.concat(expectations, axis=1).sort_index()
        inflation_expectations.index.name = None
        inflation_expectations.columns.names = ["Country", "Maturity"]

        return finalize_dataset(
            dataset=inflation_expectations,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_central_bank_balance_sheet(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the total assets of the central banks: how large the balance sheets are that they expanded with asset
        purchases and lending, and shrink with quantitative tightening.

        A central bank's balance sheet grows when it buys assets or lends to banks, as in quantitative easing, and
        shrinks when it lets them run off, as in quantitative tightening. Its total assets show how large that footprint
        is. Each balance sheet comes from the central bank's own publication, in millions of its currency, at the
        frequency it publishes:
        - United States: the Federal Reserve's total assets on Wednesday of every week, from the consolidated
          statement of condition of all Federal Reserve Banks in the H.4.1 release, from December 2002.
        - Euro Area: the total assets of the Eurosystem (the ECB and the national central banks of the euro area) in
          its weekly consolidated financial statement, drawn up each Friday, from 1999.
        - Japan: the Bank of Japan's total assets at the end of every month, from the Bank of Japan Accounts, from
          April 1998.
        - United Kingdom: the total assets of the Bank of England's consolidated balance sheet at the end of every
          quarter from September 2013, published about five quarters after the quarter ends.
        - Canada: the Bank of Canada's total assets on Wednesday of every week, from December 1980.
        - Australia: the Reserve Bank of Australia's total assets on Wednesday of every week (statistical table
          A1), from July 2013.

        The levels are in different currencies, so compare countries through their growth.

        Also known as: central bank assets, Fed balance sheet, WALCL, H.4.1, Eurosystem balance sheet.

        Data source:
        - Federal Reserve Board, H.4.1 Factors Affecting Reserve Balances, total assets (`RESPPMA_N.WW`):
          https://www.federalreserve.gov/releases/h41/
        - European Central Bank, Eurosystem weekly financial statement, total assets (ILM/W.U2.C.T000000.Z5.Z01):
          https://data.ecb.europa.eu/data/datasets/ILM
        - Bank of Japan, Bank of Japan Accounts, total assets (BS01, MABJMTA):
          https://www.stat-search.boj.or.jp/index_en.html
        - Bank of England, Bank of England balance sheet, total assets (RPQB75A):
          https://www.bankofengland.co.uk/boeapps/database/
        - Bank of Canada, Assets and liabilities, total assets (V36610):
          https://www.bankofcanada.ca/valet/observations/V36610/json
        - Reserve Bank of Australia, Reserve Bank of Australia Liabilities and Assets, total assets (A1, ARBAATAW):
          https://www.rba.gov.au/statistics/tables/csv/a1-data.csv

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from "United States", "Euro Area",
                "Japan", "United Kingdom", "Canada" and "Australia". Defaults to None, which retrieves every country.
            period (str | None, optional): The frequency of the data. Options are: "weekly" (weekly data), "monthly"
                (monthly data), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is
                weekly when every country asked for publishes weekly and monthly otherwise, or quarterly when the
                Economics class was initialized with quarterly=True.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history of each balance sheet, so any window fits. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The total assets in millions of each country's currency, indexed by week, month, quarter or
            year with a column per country.

        Notes:
        - Longer periods take the balance sheet at the end of each period: the last week, month or quarter published
          in it.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2025-06-30')

        economics.get_central_bank_balance_sheet(period='quarterly')
        ```

        Which returns:

        |        |   United States |   Euro Area |     Japan |   United Kingdom |   Canada |   Australia |
        |:-------|----------------:|------------:|----------:|-----------------:|---------:|------------:|
        | 2024Q1 |         7484739 |     6619689 | 756423100 |           939418 |   306791 |      531303 |
        | 2024Q2 |         7231163 |     6522003 | 753670900 |           933372 |   272975 |      425914 |
        | 2024Q3 |         7080059 |     6398397 | 753299200 |           903340 |   278711 |      428716 |
        | 2024Q4 |         6885963 |     6357247 | 747992000 |           855095 |   280744 |      418331 |
        | 2025Q1 |         6740253 |     6246998 | 729766900 |           861868 |   250021 |      423310 |
        | 2025Q2 |         6662200 |     6232169 | 717494200 |           855389 |   245352 |      401165 |
        """
        check_period_type(period)

        if countries is not None and not isinstance(countries, str | list | tuple):
            raise TypeError(
                "The countries must be a country name or a list of country names, such as "
                f"'Japan' or ['Japan', 'United States'], not a {type(countries).__name__} ({countries!r})."
            )

        requested = normalize_requested_countries(
            countries, CENTRAL_BANK_BALANCE_SHEETS
        ) or list(CENTRAL_BANK_BALANCE_SHEETS)
        weekly = all(
            CENTRAL_BANK_BALANCE_SHEETS[country][1] == "weekly"
            for country in requested
            if country in CENTRAL_BANK_BALANCE_SHEETS
        )
        period = validate_period(
            self._default_period(period, "weekly" if weekly else "monthly"),
            ["weekly", "monthly", "quarterly", "yearly"],
            "central bank balance sheet",
        )

        if unavailable := [
            country
            for country in requested
            if country not in CENTRAL_BANK_BALANCE_SHEETS
        ]:
            # Worded as missing data, so the MCP server reports it as a note.
            logger.warning(
                "No central bank balance sheet data is available for %s. It covers %s.",
                ", ".join(unavailable),
                ", ".join(CENTRAL_BANK_BALANCE_SHEETS),
            )

        balance_sheets = {}

        for country in requested:
            if country not in CENTRAL_BANK_BALANCE_SHEETS:
                continue

            total_assets = CENTRAL_BANK_BALANCE_SHEETS[country][0].get_total_assets()

            if total_assets.empty:
                continue

            # A month or quarter is dated on its last day, so every balance sheet can be
            # taken at the end of the same periods.
            total_assets = total_assets.copy()
            total_assets.index = total_assets.index.asfreq("D", how="end")
            balance_sheets[country] = resample_to_period(total_assets, period)[country]

        if not balance_sheets:
            return pd.DataFrame()

        balance_sheet = pd.DataFrame(balance_sheets).sort_index()
        balance_sheet.index.name = None

        return finalize_dataset(
            dataset=balance_sheet,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Central Bank Balance Sheet",
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_net_liquidity(
        self,
        period: str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get US net liquidity: the Federal Reserve's total assets less the Treasury General Account and the overnight
        reverse repo, the part of the Fed's balance sheet that reaches banks and markets, daily with each component.

        US net liquidity is the part of the Federal Reserve's balance sheet that reaches banks and markets: its total
        assets less the Treasury General Account and the overnight reverse repo. The Federal Reserve's assets are matched
        on the liability side mainly by bank reserves, currency, the Treasury General Account (TGA, the Treasury's cash
        account at the Fed) and overnight reverse repurchase agreements (ON RRP, cash money market funds and others place
        with the Fed overnight). Money in the TGA and the ON RRP facility is drained from the banking system, so a rising
        TGA or ON RRP lowers bank reserves even when the balance sheet does not change, as the H.4.1 release's factors
        supplying and absorbing reserve balances show.

        The difference is a market convention for the dollar liquidity available to markets, not an official statistic.
        In 2021-2022 the TGA and the ON RRP facility each swung by more than a trillion dollars while the Fed's assets
        grew and then shrank.

        Board of Governors of the Federal Reserve System. Factors Affecting Reserve Balances (H.4.1), table 1.

        The formula is as follows:

        - Net Liquidity = Federal Reserve Total Assets - Treasury General Account - Overnight Reverse Repo

        Every component comes from its publisher, daily from October 2005, when the Daily Treasury Statement starts:
        - Federal Reserve Total Assets: the Wednesday level of the consolidated statement of condition of all Federal
          Reserve Banks in the weekly H.4.1 release (the series FRED republishes as WALCL), held from each Wednesday
          until the next. The release follows on Thursday, so the latest days use the last Wednesday published.
        - Treasury General Account: the closing balance of the Treasury's account at the Federal Reserve in the Daily
          Treasury Statement, published the next business day.
        - Overnight Reverse Repo: the amount accepted in the New York Fed's overnight reverse repo operations of the
          day, published the same afternoon; zero before the facility opened in 2013.

        Net liquidity is the Federal Reserve's assets less the Treasury General Account and the overnight reverse repo,
        so a rise means more of the Fed's balance sheet is left for banks and markets and a fall means cash has been
        drained into the Treasury's account or the money funds. A change can come from the Treasury's cash or the money
        funds' parking rather than from the Fed's asset purchases, so split it into its components before reading a
        policy effect. The measure is a market convention and not an official statistic, so compare it with its own
        history.

        Also known as: Fed net liquidity, dollar liquidity.

        Data source:
        - Federal Reserve Board, H.4.1 Factors Affecting Reserve Balances, total assets (`RESPPMA_N.WW`):
          https://www.federalreserve.gov/releases/h41/
        - U.S. Department of the Treasury, Daily Treasury Statement, Treasury General Account closing balance
          (`operating_cash_balance`):
          https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/
        - Federal Reserve Bank of New York, Overnight reverse repurchase agreements, amount accepted (rp/results):
          https://www.newyorkfed.org/markets/desk-operations/reverse-repo

        Args:
            period (str | None, optional): The frequency of the data. Options are: "daily" (daily data), "weekly"
                (weekly data), "monthly" (monthly data), "quarterly" (quarterly data), "yearly" (yearly data).
                Defaults to None, which is daily, or quarterly when the Economics class was initialized with
                quarterly=True.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 2005, so any window fits. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Federal Reserve's total assets ("Fed Total Assets"), the "Treasury General Account", the
            "Overnight Reverse Repo" and the "Net Liquidity" in millions of US dollars, indexed by business day (or
            period).

        Notes:
        - The data ends on the last business day every component is published for. Weekly, monthly, quarterly and
          yearly periods take the last business day of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-11-16', end_date='2026-11-30')

        economics.get_net_liquidity()
        ```

        Which returns:

        |            |   Fed Total Assets |   Treasury General Account |   Overnight Reverse Repo |   Net Liquidity |
        |:-----------|-------------------:|---------------------------:|-------------------------:|----------------:|
        | 2026-11-16 |            6758867 |                     895774 |                      182 |         5862911 |
        | 2026-11-17 |            6758867 |                     921222 |                      351 |         5837294 |
        | 2026-11-18 |            6741452 |                     892310 |                      331 |         5848811 |
        | 2026-11-19 |            6741452 |                     891223 |                      405 |         5849824 |
        | 2026-11-20 |            6741452 |                     880764 |                      401 |         5860287 |
        | 2026-11-23 |            6741452 |                     898796 |                      350 |         5842306 |
        | 2026-11-24 |            6741452 |                     958390 |                      301 |         5782761 |
        | 2026-11-25 |            6732044 |                     923563 |                      300 |         5808181 |
        | 2026-11-27 |            6732044 |                     965602 |                      350 |         5766092 |
        | 2026-11-30 |            6732044 |                    1031763 |                      242 |         5700039 |
        """
        period = validate_period(
            self._default_period(period, "daily"),
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "net liquidity",
        )

        total_assets = frb_model.get_total_assets()
        treasury_general_account = fiscaldata_model.get_treasury_general_account()
        overnight_reverse_repo = fed_model.get_overnight_reverse_repo()

        if (
            total_assets.empty
            or treasury_general_account.empty
            or overnight_reverse_repo.empty
        ):
            # Worded as missing data, so the MCP server reports it as a note.
            logger.warning(
                "No net liquidity data is available, as the %s could not be retrieved.",
                " and the ".join(
                    name
                    for name, data in [
                        ("Federal Reserve's total assets", total_assets),
                        ("Treasury General Account", treasury_general_account),
                        ("overnight reverse repo", overnight_reverse_repo),
                    ]
                    if data.empty
                ),
            )
            return pd.DataFrame()

        net_liquidity = monetary_policy_model.get_net_liquidity(
            total_assets.iloc[:, 0],
            treasury_general_account.iloc[:, 0],
            overnight_reverse_repo["Amount Accepted"],
        )

        return finalize_dataset(
            dataset=resample_to_period(net_liquidity, period),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Net Liquidity",
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_natural_rate_of_interest(
        self,
        countries: list[str] | str | None = None,
        model: str = "holston_laubach_williams",
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the natural rate of interest (r-star): the real short-term interest rate that neither stimulates nor
        restrains the economy once it grows at its potential with stable inflation, as the New York Fed estimates it
        every quarter.

        The natural rate of interest cannot be observed, so it is estimated from what it does: a real rate above the
        natural rate pushes output below its potential, and output below potential lowers inflation. It is the
        neutral level of the policy rate, as in the Taylor rule. The estimates are uncertain
        and are revised as data arrive, so they are better read as a broad trend than as a precise level. The New
        York Fed publishes the one-sided estimates, which use only the data up to each quarter, and re-estimates the
        whole history with every quarter's data, so past values are revised.

        The Laubach-Williams Natural Rate of Laubach and Williams (2003) is estimated with a Kalman filter together
        with potential output and its trend growth, from an IS curve, in which a real rate above the natural rate
        lowers output relative to potential, and a Phillips curve, in which output above potential raises
        inflation. The natural rate follows the trend growth of the economy and other determinants, such as
        savings and the demand for safe assets, which follow a random walk.

        The formula for the Laubach-Williams Natural Rate defines the Output Gap as the gap between the log of real
        GDP and the log of potential real GDP:

        - Output Gap = Log Real GDP - Log Potential Real GDP

        The natural rate moves with the Trend Growth of potential output, at an annual rate and with an estimated
        weight c, and with the Other Determinants:

        - Natural Rate = c * Trend Growth + Other Determinants

        Laubach and Williams found that the natural rate of the United States varied considerably over time and
        moved with the trend growth rate of output. It covers the United States only.

        The Holston-Laubach-Williams Natural Rate of Holston, Laubach and Williams (2017) applies the Laubach-Williams
        model to the United States, Canada and the euro area, with the trend growth entering one for one. Since 2023 it
        accounts for the COVID-19 pandemic with a time-varying volatility and a supply shock indicator.

        The formula for the Holston-Laubach-Williams Natural Rate defines the Output Gap as the gap between the log
        of real GDP and the log of potential real GDP:

        - Output Gap = Log Real GDP - Log Potential Real GDP

        The natural rate is the Trend Growth of potential output, at an annual rate, plus the Other Determinants:

        - Natural Rate = Trend Growth + Other Determinants

        Holston, Laubach and Williams find that the natural rate fell to historically low levels in all three
        economies in the decades before the pandemic, partly with a slower trend growth, and that the declines
        resemble each other, which points to global forces.

        The natural rate of interest is the estimated real short-term rate that neither stimulates nor restrains the
        economy, as a decimal per annum. A real short rate above the estimate restrains output and one below it
        stimulates it, so compare the real rate with this estimate to read the stance of policy. The estimates are
        uncertain and are revised as each quarter's data arrive, so read the trend rather than the level, and expect a
        value for an earlier date to differ from the one first published.

        The output gap is the log of real GDP minus the log of potential real GDP, so a positive value means output
        above potential and a negative one output below it. It enters the estimate through the IS and Phillips
        relations, so read it with the natural rate rather than alone.

        For more information, see the following sources:

        - Laubach-Williams Natural Rate: Laubach, T., & Williams, J. C. (2003). "Measuring the Natural Rate of
          Interest." Review of Economics and Statistics, 85(4), 1063-1070.
        - Holston-Laubach-Williams Natural Rate: Holston, K., Laubach, T., & Williams, J. C. (2017). "Measuring the
          Natural Rate of Interest: International Trends and Determinants." Journal of International Economics,
          108, S59-S75.
        - Holston-Laubach-Williams Natural Rate: Holston, K., Laubach, T., & Williams, J. C. (2023). "Measuring the
          Natural Rate of Interest after COVID-19." Federal Reserve Bank of New York Staff Reports, no. 1063.

        Also known as:
        - Laubach-Williams Natural Rate: LW, Laubach-Williams r-star, r*, neutral real rate
        - Holston-Laubach-Williams Natural Rate: HLW, r-star, r*, neutral rate of interest, equilibrium real
          interest rate

        Data source:
        - Federal Reserve Bank of New York, Holston-Laubach-Williams and Laubach-Williams estimates of the natural rate of
          interest (Holston_Laubach_Williams_current_estimates, Laubach_Williams_current_estimates):
          https://www.newyorkfed.org/research/policy/rstar

        Args:
            countries (list[str] | str | None, optional): The countries to retrieve, from "United States", "Canada"
                and "Euro Area" (only the United States for the Laubach-Williams model). Defaults to None, which
                retrieves every country the model covers.
            model (str, optional): The model of the estimates. Options are: "holston_laubach_williams"
                (Holston-Laubach-Williams Natural Rate, for the United States, Canada and the euro area),
                "laubach_williams" (Laubach-Williams Natural Rate, for the United States). Defaults to
                "holston_laubach_williams".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 1961, so any window fits. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The natural rate, trend growth, other determinants and output gap as decimals, indexed by
            quarter with a (Country, Component) column each.

        Notes:
        - The estimates are the Federal Reserve Bank of New York's (Measuring the Natural Rate of
        Interest, https://www.newyorkfed.org/research/policy/rstar), not official forecasts of the New
        York Fed. Trend growth is annualized; every component is a decimal (0.01 for 1%).
        - With growth=True the change is the relative change of each component, which a rate near zero
        makes large: lag-differences are often more telling (transform="diff").

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date='2026-06-30')

        economics.get_natural_rate_of_interest().xs('Natural Rate', axis=1, level='Component')
        ```

        Which returns:

        |        |   United States |   Canada |   Euro Area |
        |:-------|----------------:|---------:|------------:|
        | 2025Q1 |          0.0079 |   0.0203 |      0.0027 |
        | 2025Q2 |          0.0091 |   0.0191 |      0.0017 |
        | 2025Q3 |          0.0105 |   0.0192 |      0.0021 |
        | 2025Q4 |          0.0089 |   0.0181 |      0.0008 |
        | 2026Q1 |          0.0109 |   0.0172 |      0      |
        | 2026Q2 |          0.0101 |   0.0176 |      0.0009 |
        """
        check_option("model", model, tuple(NATURAL_RATE_MODELS))

        if countries is not None and not isinstance(countries, str | list | tuple):
            raise TypeError(
                "The countries must be a country name or a list of country names, such as "
                f"'Canada' or ['Canada', 'United States'], not a {type(countries).__name__} ({countries!r})."
            )

        covered = NATURAL_RATE_MODELS[model]
        requested = normalize_requested_countries(
            countries, dict.fromkeys(covered)
        ) or list(covered)

        if unavailable := [country for country in requested if country not in covered]:
            # Worded as missing data, so the MCP server reports it as a note.
            logger.warning(
                "No natural rate of interest data is available for %s in this model. It covers %s.",
                ", ".join(unavailable),
                ", ".join(covered),
            )

        natural_rate = nyfed_model.get_natural_rate_of_interest(model)

        if natural_rate.empty:
            return natural_rate

        natural_rate = natural_rate.loc[
            :,
            natural_rate.columns.get_level_values("Country").isin(
                [country for country in requested if country in covered]
            ),
        ]

        return finalize_dataset(
            dataset=natural_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Natural Rate of Interest",
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_consumer_inflation_expectations(
        self,
        period: str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the inflation US households expect one, three and five years ahead, monthly from the New York Fed's Survey
        of Consumer Expectations: the median, the spread of the expectations and the typical point prediction.

        Consumer inflation expectations are the inflation US households expect one, three and five years ahead. The New
        York Fed's Survey of Consumer Expectations asks a rotating panel of about 1,300 US household heads every month
        how likely they think each range of inflation is over the next twelve months and over the twelve months starting
        two (and, from 2022, four) years from now. The three-year-ahead expectation is therefore the inflation over the
        twelve months two years from now, and the five-year-ahead one over the twelve months four years from now, not the
        average over the years until then.

        The New York Fed fits a distribution to each respondent's probabilities and reports the median across respondents
        of the mean of those distributions, with the 25th and 75th percentile across respondents as a measure of
        disagreement; the point prediction is the single number a respondent gives when asked directly.

        Household expectations run above those of professional forecasters (see the inflation expectations) and of the
        bond market (see the breakeven inflation expectations), and react more to the prices households pay often, such
        as gasoline (Coibion and Gorodnichenko, 2015) and groceries (D'Acunto, Malmendier, Ospina and Weber, 2021).

        The consumer inflation expectations are the typical household's view of inflation, as the median across
        respondents, with the 25th to 75th percentile range as the measure of disagreement among them. A widening range
        means households are less certain about inflation, which is a different signal from the median moving up or
        down. The three-year-ahead figure is the inflation over the twelve months starting two years from now, not an
        average of the years until then, so read the horizons as separate expectations.

        For more information, see the following sources:

        - Armantier, O., Topa, G., van der Klaauw, W., & Zafar, B. (2017). "An Overview of the Survey of Consumer
          Expectations." Federal Reserve Bank of New York Economic Policy Review, 23(2), 51-72.
        - Coibion, O., & Gorodnichenko, Y. (2015). "Is the Phillips Curve Alive and Well after All? Inflation
          Expectations and the Missing Disinflation." American Economic Journal: Macroeconomics, 7(1), 197-232.
        - D'Acunto, F., Malmendier, U., Ospina, J., & Weber, M. (2021). "Exposure to Grocery Prices and Inflation
          Expectations." Journal of Political Economy, 129(5), 1615-1639.

        Also known as: SCE, household inflation expectations, New York Fed survey.

        Data source:
        - Survey of Consumer Expectations, New York Fed, one, three and five-year-ahead inflation expectations
          (frbny-sce-data):
          https://www.newyorkfed.org/microeconomics/sce

        Args:
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is monthly, or quarterly
                when the Economics class was initialized with quarterly=True.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 2013, so any window fits. Defaults to None.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The expected inflation as decimals, indexed by month (or period) with a (Statistic, Horizon)
            column each: the "Median", "25th Percentile" and "75th Percentile" across respondents and the "Median
            Point Prediction", one, three and five years ahead ("1Y", "3Y", "5Y").

        Notes:
        - Quarterly and yearly periods take the last month of each period.
        - Source: Survey of Consumer Expectations, © 2013-2026 Federal Reserve Bank of New York (FRBNY). The SCE data
          are available without charge at http://www.newyorkfed.org/microeconomics/sce and may be used subject to
          license terms posted there. FRBNY disclaims any responsibility for this analysis and interpretation of
          Survey of Consumer Expectations data.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-05-01', end_date='2026-10-31')

        economics.get_consumer_inflation_expectations(show_columns='Median')
        ```

        Which returns:

        |         |     1Y |     3Y |     5Y |
        |:--------|-------:|-------:|-------:|
        | 2026-05 | 0.0346 | 0.0313 | 0.0302 |
        | 2026-06 | 0.0367 | 0.0334 | 0.03   |
        | 2026-07 | 0.0363 | 0.0326 | 0.0302 |
        | 2026-08 | 0.0358 | 0.0319 | 0.0301 |
        | 2026-09 | 0.039  | 0.0325 | 0.03   |
        | 2026-10 | 0.0391 | 0.0329 | 0.03   |
        """
        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "consumer inflation expectations",
        )

        expectations = nyfed_model.get_consumer_inflation_expectations()

        if not expectations.empty and period != "monthly":
            expectations = expectations.copy()
            expectations.index = expectations.index.asfreq("D", how="end")
            expectations = resample_to_period(expectations, period)

        return finalize_dataset(
            dataset=expectations,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Consumer Inflation Expectations",
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )
