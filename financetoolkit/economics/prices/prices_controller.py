"""Prices Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit import helpers
from financetoolkit.economics.helpers import (
    OVERNIGHT_RATE_DAY_COUNTS,
    average_monthly_index,
    buffered_start_date,
    change_over_periods,
    check_period_type,
    compound_overnight_rate,
    normalize_requested_countries,
    rebase_to_first,
    resample_to_period,
    validate_consumer_price_measure,
    validate_period,
    warn_about_long_run_prices,
)
from financetoolkit.economics.prices import inflation_model
from financetoolkit.economics.sources import (
    bea_model,
    bis_model,
    bls_model,
    boj_model,
    eurostat_model,
    fred_model,
    gmdb_model,
    oecd_model,
    world_bank_model,
)
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    EURO_AREA_MEMBERS,
    finalize_dataset,
)

# ruff: noqa: E501

logger = get_logger()

# The price indices of personal consumption expenditures, published by the Bureau of Economic Analysis.
PERSONAL_CONSUMPTION_MEASURES = ("pce", "core_pce")


@filter_shown_columns
@track_sources
class PricesEconomics:
    """
    Prices: consumer prices and inflation (including PCE), purchasing power, the terms of trade, producer, export and import prices, house, rent and commercial real estate prices, and commodity prices.
    """

    def _get_monthly_industrial_prices(
        self, measure: str, countries: list[str] | str | None = None
    ) -> pd.DataFrame:
        """
        Combines a monthly industrial price index of every country from its official
        publisher: Eurostat (the euro area, the European
        Union and around 35 European countries), the Bureau of Labor Statistics (United
        States, through FRED when a FRED API key is set) and the Bank of Japan (Japan).

        Args:
            measure (str): "producer" for the producer price index, "export" for the
                export price index or "import" for the import price index.
            countries (list[str] | str | None, optional): The requested countries, so the
                sources of other countries are not retrieved. Defaults to None.

        Returns:
            pd.DataFrame: One column per country, indexed by month.
        """
        # Only the requested months are asked for, with room for growth and rolling.
        start_date = buffered_start_date(self._start_date, "monthly")
        end_date = self._end_date

        # FRED republishes the BLS series in full, so it is used when a key is set; the
        # keyless BLS API returns about the last three years.
        united_states = (
            (
                lambda: fred_model.get_price_index(
                    measure, start_date, end_date, self._fred_api_key
                )
            )
            if self._fred_api_key
            else (lambda: bls_model.get_price_index(measure))
        )

        prices = self._combine_sources_for(
            [
                (
                    lambda: eurostat_model.get_industrial_price_index(
                        measure, start_date, end_date
                    ),
                    None,
                ),
                (united_states, "United States"),
                (lambda: boj_model.collect_price_index(measure), "Japan"),
            ],
            countries,
        )

        if (
            not self._fred_api_key
            and "United States" in prices.columns
            and prices["United States"].first_valid_index()
            > pd.Period(self._start_date, freq="M")
        ):
            logger.warning(
                "Without a FRED API key, the US %s price index starts in %s: the keyless BLS "
                "API only returns about the last three years. Set a FRED API key for the "
                "full history.",
                measure,
                prices["United States"].first_valid_index().strftime("%Y-%m"),
            )

        return prices

    def _get_consumer_price_index(
        self,
        countries: list[str] | str | None,
        period: str,
        oecd_source: bool = False,
        gmdb_forecasts: bool = False,
        measure: str = "all",
    ) -> pd.DataFrame:
        """
        Retrieves the consumer price index, unrounded and for the full history retrieved,
        from the source the period and `oecd_source` select.

        Args:
            countries (list[str] | str | None): The requested countries, so the sources of
                other countries are not retrieved.
            period (str): "monthly", "quarterly" or "yearly", already validated.
            oecd_source (bool, optional): Whether to retrieve the data from the OECD.
                Defaults to False.
            gmdb_forecasts (bool, optional): Whether to include the projections of the
                Global Macro Database. Defaults to False.
            measure (str, optional): All items, core or a component, already validated
                (monthly only). Defaults to "all".

        Returns:
            pd.DataFrame: The consumer price index, a column per country.
        """
        if oecd_source:
            return oecd_model.get_consumer_price_index(
                period=period, start_date=self._start_date, end_date=self._end_date
            )

        if period.lower() == "monthly":
            return self._get_monthly_price_data(
                "consumer_price_index", countries, measure
            )

        return gmdb_model.get_consumer_price_index(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

    @handle_errors
    def get_consumer_price_index(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        oecd_source: bool = False,
        measure: str = "all",
        cumulative: bool = False,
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
        Get the Consumer Price Index (CPI) of a variety of countries: the average change in the prices consumers pay
        for goods and services, the measure of inflation.

        The Consumer Price Index (CPI) measures the average change in the prices consumers pay for a basket of goods and
        services. Its change is the inflation rate: when the index rises, the same money buys less.

        The national statistics offices publish it, and every country comes from its most current source. Eurostat
        publishes the harmonised index (HICP, 2015 = 100) for the euro area and the European Economic Area, the Office
        for National Statistics the CPI of the United Kingdom (2015 = 100) and the Statistics Bureau of Japan that of
        Japan (from 2015, on its latest base). The Bank for International Settlements (BIS) republishes the national
        indices of every other country (2010 = 100). Its US index is the CPI-U of the Bureau of Labor Statistics (BLS)
        rebased to 2010 = 100, which the BIS publishes a few days after the BLS; the months the BLS has published since
        are added to it, so a release appears the same day.

        The OECD is an alternative source for monthly or quarterly data, with a base year that varies per country. Yearly
        data comes from the Global Macro Database (GMDB), with 2015 = 100. Its yearly index is chained across currency
        reforms and redenominations, in today's currency.

        Next to all items, the basket can be the core index (all items less energy and food; Eurostat also leaves out
        alcohol and tobacco) or a component: energy, food (Eurostat includes alcohol and tobacco, the BLS does not),
        goods, services and, for the United States, shelter. These are monthly, from Eurostat for the euro area and the
        European Economic Area and from the BLS for the United States (the CPI-U, not seasonally adjusted, 1982-84 = 100,
        with the full history through FRED). Other countries have all items only.

        The base year differs between countries, so compare the changes rather than the levels. The cumulative index
        divides every country's index by its value in the first period of the date range: the growth of 1 in prices since
        the start date (1.3460 for prices 34.60% higher), which compares countries regardless of their base year. The
        purchasing power of money is its inverse.

        Also known as: CPI, cost of living index, core CPI, CPI components, energy prices,
        food prices, shelter costs.

        Data source:
        - Eurostat, HICP, monthly data (index) (`prc_hicp_minr`):
          https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table
        - Office for National Statistics, CPI index 00: all items (D7BT):
          https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23
        - Statistics Bureau of Japan, Consumer Price Index, all items (zmiYYYYaa):
          https://www.stat.go.jp/data/cpi/
        - Bank for International Settlements, Consumer prices (WS_LONG_CPI):
          https://data.bis.org/topics/CPI
        - U.S. Bureau of Labor Statistics, CPI-U, all items and components, not seasonally adjusted (CUUR0000SA0,
          CUUR0000SA0L1E, CUUR0000SA0E, CUUR0000SAF1, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://data.bls.gov/timeseries/CUUR0000SA0
        - FRED (Federal Reserve Bank of St. Louis), CPI-U, all items and components, not seasonally adjusted (CPIAUCNS,
          CPILFENS, CPIENGNS, CPIUFDNS, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://fred.stlouisfed.org/series/CPIAUCNS
        - OECD, Key economic indicators, consumer price index (DSD_KEI@DF_KEI, CP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_KEI%40DF_KEI&df[ag]=OECD.SDD.STES
        - Global Macro Database, Consumer price index (CPI):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Without `oecd_source=True`, "monthly" uses the
                monthly sources described above and the annual data comes from the GMDB. Defaults to None, which is
                the monthly data (quarterly with `oecd_source=True` when the Economics class was initialized with
                quarterly=True).
            oecd_source (bool, optional): Whether to get the data from the OECD instead of the
                Global Macro Database (GMDB). Defaults to False.
            measure (str, optional): The basket of the index. Options are: "all" (all items), "core" (all
                items less food and energy), "energy" (energy), "food" (food), "goods" (goods), "services"
                (services), "shelter" (shelter, United States only). Other measures than "all" are monthly, without
                oecd_source. Defaults to "all".
            cumulative (bool, optional): Whether to return the growth of 1 in prices since the
                first period of the date range instead of the index. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Consumer Price Index.

        Notes:
        - By default the data is monthly. Countries that publish their consumer prices quarterly, such as Australia
          and New Zealand, have a value in the last month of each quarter only.
        - The BLS components cover the last three years without a FRED API key; with one, the full history comes
          through FRED.
        - On yearly data a warning names the years in the date range where the index repeats the value of the year
          before (carried forward by the source, such as Germany's 1913 and 1914, so their inflation is 0 by
          construction) and the hyperinflations (prices rising more than tenfold in a year), after which the yearly
          average still rises sharply even when a currency reform ended them within the year.
        - In the cumulative index, a country without data in the first period starts from its own first period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2008-09-01', end_date='2020-03-01')

        economics.get_consumer_price_index(countries=['Germany', 'France', 'Portugal'], period='yearly')
        ```

        Which returns:

        |      |   Germany |   France |   Portugal |
        |:-----|----------:|---------:|-----------:|
        | 2008 |   91.9238 |  93.2046 |    92.9047 |
        | 2009 |   92.2236 |  93.2862 |    92.1285 |
        | 2010 |   93.2552 |  94.7165 |    93.4207 |
        | 2011 |   95.1772 |  96.7132 |    96.8332 |
        | 2012 |   97.064  |  98.604  |    99.5189 |
        | 2013 |   98.5364 |  99.4547 |    99.7919 |
        | 2014 |   99.4445 |  99.9597 |    99.5142 |
        | 2015 |  100      | 100      |   100      |
        | 2016 |  100.467  | 100.184  |   100.608  |
        | 2017 |  101.975  | 101.216  |   101.984  |
        | 2018 |  103.765  | 103.09   |   102.998  |
        | 2019 |  105.237  | 104.231  |   103.346  |
        | 2020 |  105.801  | 104.729  |   103.333  |
        """
        check_period_type(period)

        period = self._default_period(
            period, "monthly", quarterly_available=oecd_source
        )
        if not oecd_source:
            period = validate_period(
                period,
                ["monthly", "yearly"],
                "consumer price index (quarterly data needs oecd_source=True)",
            )

        measure = validate_consumer_price_measure(measure, period, oecd_source)
        consumer_price_index = self._get_consumer_price_index(
            countries, period, oecd_source, gmdb_forecasts, measure
        )

        if period == "yearly" and not oecd_source:
            warn_about_long_run_prices(
                consumer_price_index, countries, self._start_date, self._end_date
            )

        if cumulative:
            # Rebased only after slicing to the date range, so the growth starts at 1 in
            # the first period of the range.
            consumer_price_index = rebase_to_first(
                consumer_price_index.loc[self._start_date : self._end_date]
            )

        return finalize_dataset(
            dataset=consumer_price_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Consumer Price Index",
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
            dropna=not oecd_source
            and period is not None
            and period.lower() == "monthly",
        )

    def _get_seasonally_adjusted_price_index(
        self, measure: str, countries: list[str] | str | None
    ) -> pd.DataFrame:
        """
        The seasonally adjusted US price index of a measure: the PCE price index of the Bureau of Economic Analysis
        or the seasonally adjusted CPI-U (from FRED with a FRED API key, the last three years from the BLS
        otherwise). The other requested countries are named in a warning, as their indices are not seasonally
        adjusted.

        Args:
            measure (str): "all", "core", "pce" or "core_pce".
            countries (list[str] | str | None): The requested countries.

        Returns:
            pd.DataFrame: A single "United States" column indexed by month.
        """
        requested = normalize_requested_countries(countries, ["United States"])
        if requested and (
            other := [country for country in requested if country != "United States"]
        ):
            logger.warning(
                "The %s is published seasonally adjusted for the United States only, so %s left out.",
                (
                    "PCE price index"
                    if measure in PERSONAL_CONSUMPTION_MEASURES
                    else "consumer price index a horizon below 12 months needs"
                ),
                (
                    "the other countries are"
                    if requested is None
                    else f"{', '.join(other)} is"
                ),
            )
        if requested is not None and "United States" not in requested:
            return pd.DataFrame()

        if measure in PERSONAL_CONSUMPTION_MEASURES:
            index = bea_model.get_personal_consumption_price_index()[[measure]]
        elif self._fred_api_key:
            index = fred_model.get_price_index(
                f"consumer_adjusted_{measure}",
                buffered_start_date(self._start_date, "monthly"),
                self._end_date,
                self._fred_api_key,
            )
        else:
            index = bls_model.get_seasonally_adjusted_consumer_price_index()[[measure]]

        return index.set_axis(["United States"], axis="columns")

    @handle_errors
    def get_inflation_rate(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        measure: str = "all",
        horizon: int = 12,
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
        Get the inflation rate of a variety of countries: the percentage change in the Consumer Price Index (CPI), how
        fast prices rise.

        The inflation rate is the percentage change in the Consumer Price Index (CPI): how fast the prices consumers pay
        for goods and services rise. Statistical offices publish it monthly as the annual rate of change, the change in
        prices over the last twelve months.

        Every country comes from its most current source, each republishing the national consumer price index. Eurostat
        publishes the harmonised index (HICP) for the euro area and the European Economic Area, including the flash
        estimate at the end of the month itself. The Office for National Statistics publishes the CPI of the United
        Kingdom and the Statistics Bureau of Japan that of Japan (from 2016). The Bank for International Settlements
        (BIS) covers around sixty other countries, including the United States, China, India and Brazil, and the IMF
        around a hundred more. The US index of the BIS is the CPI-U of the Bureau of Labor Statistics (BLS) rebased to
        2010 = 100, which the BIS publishes a few days after the BLS; the months the BLS has published since are added to
        it, so a release appears the same day. Yearly data comes from the Global Macro Database (GMDB), whose yearly
        index is chained across currency reforms and redenominations, in today's currency.

        Next to all items, the inflation can be that of the core index (all items less energy and food; Eurostat also
        leaves out alcohol and tobacco) or of a component: energy, food (Eurostat includes alcohol and tobacco, the BLS
        does not), goods, services and, for the United States, shelter. These are monthly, from Eurostat for the euro
        area and the European Economic Area and from the BLS for the United States (the CPI-U, not seasonally adjusted,
        1982-84 = 100, with the full history through FRED). Other countries have all items only.

        For the United States the inflation can also be that of the price index of personal consumption expenditures
        (PCE), the measure the Federal Reserve's 2% target refers to, and of PCE excluding food and energy (core PCE).
        They come from the Bureau of Economic Analysis (NIPA table 2.8.4, chain-type, seasonally adjusted, 2017 = 100,
        monthly from 1959). PCE covers what households and the non-profits serving them buy and what is bought on their
        behalf (such as medical care paid by insurers and the government), with weights that follow spending each month,
        so it usually runs a few tenths of a percentage point below CPI inflation (U.S. Bureau of Economic Analysis, NIPA
        Handbook, chapter 5, "Personal Consumption Expenditures").

        A horizon annualizes the inflation over fewer months, such as the three and six-month annualized rates of the
        inflation momentum. It needs seasonally adjusted indices: the PCE indices
        and, for all items and the core index, the seasonally adjusted US CPI-U of the BLS (with the full history through
        FRED). Other countries publish indices that are not seasonally adjusted, whose seasonal pattern the annualization
        would compound, so they are left out with a warning.

        The monthly rate is the annual rate of change for every month, the yearly rate the Global Macro Database's annual
        figure and the annualized rate the change over a horizon of h months. The formula is as follows:

        - Monthly Inflation Rate = CPI / CPI(t-12) - 1
        - Yearly Inflation Rate = CPI / CPI(t-1) - 1
        - Annualized Inflation Rate = (Price Index / Price Index(t-h))^(12 / h) - 1

        Where CPI(t-12) is the index 12 months earlier, CPI(t-1) the index a year earlier on yearly data and
        Price Index(t-h) the index h months earlier.

        The rate is a decimal fraction (0.041166 for 4.1166%), like every other rate in the Finance Toolkit.

        Core inflation leaves out the prices of energy and food. Year-on-year rates react to base
        effects: a large price jump a year earlier lowers today's rate once it drops out of the comparison. The Eurostat
        figures are the harmonised index (HICP), which differs from national CPIs, for example in leaving out the costs
        of owner-occupied housing.

        For more information, see the following source:

        - Federal Open Market Committee, Statement on Longer-Run Goals and Monetary Policy Strategy:
          https://www.federalreserve.gov/monetarypolicy/files/FOMC_LongerRunGoals.pdf

        Also known as: CPI inflation, headline inflation, core inflation, PCE inflation, core PCE, PCE deflator.

        Data source:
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
        - FRED (Federal Reserve Bank of St. Louis), CPI-U, all items and core, seasonally adjusted (CPIAUCSL, CPILFESL):
          https://fred.stlouisfed.org/series/CPIAUCSL
        - U.S. Bureau of Labor Statistics, CPI-U, all items and core, seasonally adjusted (CUSR0000SA0, CUSR0000SA0L1E):
          https://data.bls.gov/timeseries/CUSR0000SA0
        - U.S. Bureau of Economic Analysis, PCE and core PCE price indices (DPCERG, DPCCRG):
          https://apps.bea.gov/national/Release/TXT/NipaDataM.txt
        - Global Macro Database, Inflation rate (infl):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data), "yearly"
                (yearly data). Defaults to None, which is the monthly data.
            measure (str, optional): The basket of the index. Options are: "all" (all items), "core" (all items less
                food and energy), "energy" (energy), "food" (food), "goods" (goods), "services" (services), "shelter"
                (shelter, United States only), "pce" (the PCE price index, United States only), "core_pce" (the PCE
                price index excluding food and energy, United States only). Other measures than "all" are monthly.
                Defaults to "all".
            horizon (int, optional): The number of months the inflation is measured over and annualized, from 1 to
                12. A horizon below 12 is monthly and for the United States (the measures "all", "core", "pce" and
                "core_pce"), as it needs a seasonally adjusted index. Defaults to 12, the year-over-year rate.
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
            pd.DataFrame: A DataFrame containing the Inflation Rate.

        Notes:
        - By default the data is monthly. Countries that publish their consumer prices quarterly, such as Australia
          and New Zealand, have a value in the last month of each quarter only.
        - The rates are the sources' own figures (published in percent and divided by 100 here), except for Japan,
          which is calculated from the Statistics Bureau of Japan's CPI, and the US months the BLS has published after
          the BIS, which are calculated from the BLS's CPI-U.
        - The BLS series, not seasonally adjusted and seasonally adjusted, cover the last three years without a FRED
          API key; with one, the full history comes through FRED.
        - The years of the Global Macro Database that are IMF World Economic Outlook projections are only included on
          request; by default a series ends with its last observation.
        - On yearly data a warning names the years in the date range where the index repeats the value of the year
          before (carried forward by the source, such as Germany's 1913 and 1914, so their inflation is 0 by
          construction) and the hyperinflations (prices rising more than tenfold in a year), after which the yearly
          average still rises sharply even when a currency reform ended them within the year.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2003-01-01', end_date='2009-03-01')

        economics.get_inflation_rate(countries=['Germany', 'France', 'Portugal'], period='yearly')
        ```

        Which returns:

        |      |   Germany |   France |   Portugal |
        |:-----|----------:|---------:|-----------:|
        | 2003 |    0.0107 |   0.0217 |     0.0324 |
        | 2004 |    0.0177 |   0.0234 |     0.0251 |
        | 2005 |    0.0195 |   0.0189 |     0.0213 |
        | 2006 |    0.0177 |   0.0189 |     0.0305 |
        | 2007 |    0.0229 |   0.016  |     0.0242 |
        | 2008 |    0.0275 |   0.0316 |     0.0265 |
        | 2009 |    0.0023 |   0.001  |    -0.009  |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly", quarterly_available=False),
            ["monthly", "yearly"],
            "inflation rate",
        )
        measure = validate_consumer_price_measure(
            measure, period, extra_measures=PERSONAL_CONSUMPTION_MEASURES
        )
        if not 1 <= horizon <= 12 or (  # noqa: PLR2004
            horizon != 12  # noqa: PLR2004
            and (
                period != "monthly" or measure not in ("all", "core", "pce", "core_pce")
            )
        ):
            raise InvalidArgumentError(
                f"The horizon of the inflation rate is a number of months from 1 to 12, not {horizon}; a horizon "
                "below 12 is monthly, for the measures 'all', 'core', 'pce' and 'core_pce'."
            )

        if measure in PERSONAL_CONSUMPTION_MEASURES or horizon != 12:  # noqa: PLR2004
            inflation_rate = inflation_model.get_annualized_inflation_rate(
                self._get_seasonally_adjusted_price_index(measure, countries),
                horizon,
            )
        elif period == "monthly":
            inflation_rate = self._get_monthly_price_data(
                "inflation_rate", countries, measure
            )
        else:
            gmdb_dataset = self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            inflation_rate = gmdb_model.get_inflation_rate(gmd_dataset=gmdb_dataset)
            warn_about_long_run_prices(
                gmdb_model.get_consumer_price_index(gmd_dataset=gmdb_dataset),
                countries,
                self._start_date,
                self._end_date,
            )

        return finalize_dataset(
            dataset=inflation_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Inflation Rate",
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
    def get_underlying_inflation(
        self,
        change: str = "year_over_year",
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the median CPI and the 16% trimmed-mean CPI of the Federal Reserve Bank of Cleveland: how fast US prices
        rise once the components with the most extreme price changes of the month are set aside, monthly from 1983.

        Underlying inflation is how fast prices rise once the price changes that are most extreme in a month are set
        aside. Core inflation leaves out food and energy by decision; the median CPI and the 16% trimmed-mean CPI of the
        Federal Reserve Bank of Cleveland leave out whatever moved most in the month. They cover US consumer prices,
        monthly from 1983.

        Every month the Cleveland Fed ranks the monthly price changes of the components of the Consumer Price Index by
        size, each with its expenditure weight in the CPI. The median CPI is the price change of the component at the
        middle of the weights, and the 16% trimmed-mean CPI the weighted average of the components left after the 8% of
        the weights with the smallest changes and the 8% with the largest are cut off. Bryan and Cecchetti found such
        measures to track the trend of inflation better than the CPI and core CPI, as single prices with large moves
        (weather, oil, tax changes) no longer drive them.

        The Cleveland Fed publishes each measure as a seasonally adjusted index (December 1982 = 100), from which the
        changes are calculated. The formula for each change of the index I in month t is as follows:

        - Year over Year = I(t) / I(t - 12) - 1
        - Monthly = I(t) / I(t - 1) - 1
        - Annualized = (I(t) / I(t - 1))^12 - 1

        The median CPI and the 16% trimmed-mean CPI are the monthly price changes of the components that sit in the
        middle of the distribution, so they move less than the headline CPI when a few large price changes drive it. A
        trimmed mean below the headline CPI points to large increases, such as in energy or food, having lifted the
        headline, and one above it points to large decreases having pulled it down. The annualized change compounds one
        month's move over twelve months and is very sensitive to a single month, so read the year over year change for
        the trend.

        The monthly change is the move of one month, so it is more volatile than the year over year change and is read
        beside it rather than alone.

        For more information, see the following sources:

        - Bryan, M. F., & Cecchetti, S. G. (1994). Measuring Core Inflation. In N. G. Mankiw (Ed.), Monetary Policy (pp.
          195-219). University of Chicago Press. https://www.nber.org/papers/w4303

        Also known as: median CPI, trimmed-mean CPI, Cleveland Fed median CPI, underlying inflation, trend inflation.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Median Consumer Price Index (Federal Reserve Bank of Cleveland)
          (MEDCPIM094SFRBCLE):
          https://fred.stlouisfed.org/series/MEDCPIM094SFRBCLE
        - FRED (Federal Reserve Bank of St. Louis), 16% Trimmed-Mean Consumer Price Index (Federal Reserve Bank of
          Cleveland) (TRMMEANCPIM094SFRBCLE):
          https://fred.stlouisfed.org/series/TRMMEANCPIM094SFRBCLE

        Args:
            change (str, optional): The change of the index. Options are: "year_over_year" (the change on the same
                month a year earlier), "monthly" (the change on the month before, the figure the Cleveland Fed leads
                with), "annualized" (the change on the month before at an annual rate). Defaults to "year_over_year".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 1983, so any window fits. Defaults to None.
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
            pd.DataFrame: The inflation as decimals, indexed by month with the columns "Median CPI" and "16%
            Trimmed-Mean CPI".

        Notes:
        - The data is the Federal Reserve Bank of Cleveland's, retrieved from FRED, which republishes it with
          attribution to the Cleveland Fed; it requires a FRED API key.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2026-05-01', end_date='2026-10-31', fred_api_key="your_fred_api_key"
        )

        economics.get_underlying_inflation()
        ```

        Which returns:

        |         |   Median CPI |   16% Trimmed-Mean CPI |
        |:--------|-------------:|-----------------------:|
        | 2026-05 |       0.0285 |                 0.0291 |
        | 2026-06 |       0.0271 |                 0.0263 |
        | 2026-07 |       0.0269 |                 0.026  |
        | 2026-08 |       0.0258 |                 0.0257 |
        | 2026-09 |       0.0261 |                 0.0266 |
        | 2026-10 |       0.028  |                 0.0289 |
        """
        check_option("change", change, ("year_over_year", "monthly", "annualized"))
        helpers.require_fred_api_key(
            self._fred_api_key, "the median and trimmed-mean CPI"
        )

        # Asked for in full, so the first changes and the windows of the first rows shown do
        # not depend on the start date.
        index = fred_model.get_underlying_inflation_index(
            "1982-12-01", self._end_date, self._fred_api_key
        )
        underlying_inflation = change_over_periods(
            index, 12 if change == "year_over_year" else 1
        )

        if change == "annualized":
            underlying_inflation = (1 + underlying_inflation) ** 12 - 1

        return finalize_dataset(
            dataset=underlying_inflation,
            indicator_name="Underlying Inflation",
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
    def get_purchasing_power(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        overnight_rate: bool = False,
        growth: bool = False,
        lag: int = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the purchasing power of the currencies of a variety of countries: what 100 units of money at the start of
        the date range buy in every later period.

        Purchasing power is what 100 units of a currency at the start of the date range buy in every later period, in the
        prices of the start. It falls as consumer prices rise, so 74.29 means that the money has lost a quarter of its
        value. It is the inverse of the growth in the Consumer Price Index since the first period of the range (see the
        cumulative consumer price index), on the same monthly sources by default and on the Global Macro Database's
        annual averages for yearly data.

        Money is rarely held as banknotes alone. Deposited at the overnight rate of its currency, compounded day by day
        (see the cumulative overnight rate), the 100 earns €STR for the Euro Area and its members, SONIA for the
        United Kingdom, TONA for Japan and SOFR for the United States. The result is the real value of cash, which stays
        above 100 only when the interest outpaced inflation.

        The formula is as follows, with $$CPI_Start$$ the index in the first period of the date range:

        - Purchasing Power = 100 * CPI_Start / CPI
        - Purchasing Power of Cash = 100 * Overnight Rate Growth * CPI_Start / CPI

        Purchasing power is what 100 units of a currency at the start of the date range buy in the prices of the later
        period, so a value below 100 means the money has lost that share of its value, and the value of the cash version
        shows what the overnight rate on the same money offsets. Reading the two together shows how much of the loss the
        deposit rate recovered: the cash line stays above 100 only when the interest outpaced inflation. The series is a
        ratio to the start, so compare it across dates within one range, since two ranges with different start dates are
        not on the same base.

        Also known as: real value of money, value of money, real value of cash, real return
        on cash, inflation erosion.

        Data source:
        - Eurostat, HICP, monthly data (index) (`prc_hicp_minr`):
          https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table
        - Office for National Statistics, CPI index 00: all items (D7BT):
          https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23
        - Statistics Bureau of Japan, Consumer Price Index, all items (zmiYYYYaa):
          https://www.stat.go.jp/data/cpi/
        - Bank for International Settlements, Consumer prices (WS_LONG_CPI):
          https://data.bis.org/topics/CPI
        - U.S. Bureau of Labor Statistics, CPI-U, all items and components, not seasonally adjusted (CUUR0000SA0,
          CUUR0000SA0L1E, CUUR0000SA0E, CUUR0000SAF1, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://data.bls.gov/timeseries/CUUR0000SA0
        - FRED (Federal Reserve Bank of St. Louis), CPI-U, all items and components, not seasonally adjusted (CPIAUCNS,
          CPILFENS, CPIENGNS, CPIUFDNS, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://fred.stlouisfed.org/series/CPIAUCNS
        - Global Macro Database, Consumer price index (CPI):
          https://www.globalmacrodata.com/documentation.html
        - European Central Bank, Euro short-term rate (€STR) (EST/B.EU000A2X2A25.WT):
          https://data.ecb.europa.eu/data/datasets/EST
        - Bank of England, Sterling Overnight Index Average (SONIA) (IUDSOIA):
          https://www.bankofengland.co.uk/boeapps/database/
        - Bank of Japan, Uncollateralized overnight call rate (TONA) (FM01, STRDCLUCON):
          https://www.stat-search.boj.or.jp/index_en.html
        - Federal Reserve Bank of New York, Secured Overnight Financing Rate (SOFR):
          https://www.newyorkfed.org/markets/reference-rates/sofr

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data.
                Defaults to None, which is every country with a consumer price index, or the
                Euro Area, Japan, the United Kingdom and the United States with
                overnight_rate=True.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data), "yearly"
                (yearly data). Defaults to None, which is the monthly data. The overnight rate is only combined with
                the monthly data.
            overnight_rate (bool, optional): Whether the 100 earns the overnight rate of its
                currency instead of being held as banknotes. Defaults to False.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the data by. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The purchasing power of 100 per country.

        Notes:
        - $$CPI_Start$$ is each country's index in the first period of the date range (its own first period when it
          starts later).
        - The cash growth starts at 1 on the first day of the range and every month takes it on the last day of the
          month, next to the index of that same month (the reference month). The index of a month is published some
          weeks after it ends, so the latest months of the cash growth are left out until their index is published
          rather than paired with older prices.
        - Countries without an overnight rate are left out with a note. A euro member earns €STR over the whole range,
          also before it adopted the euro.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date='2026-09-30')

        economics.get_purchasing_power(
            countries=['Euro Area', 'Netherlands', 'United States'], overnight_rate=True
        ).iloc[::12]
        ```

        Which returns:

        |         |   Euro Area |   Netherlands |   United States |
        |:--------|------------:|--------------:|----------------:|
        | 2020-01 |     99.9567 |       99.9567 |        100.124  |
        | 2021-01 |     98.5071 |       97.8545 |         98.9891 |
        | 2022-01 |     93.1777 |       90.4128 |         92.1353 |
        | 2023-01 |     85.9347 |       83.578  |         88.3553 |
        | 2024-01 |     86.5277 |       83.8851 |         90.2447 |
        | 2025-01 |     87.5091 |       84.4527 |         92.2405 |
        | 2026-01 |     87.9163 |       84.4219 |         93.9886 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly", quarterly_available=False),
            ["monthly", "yearly"],
            "purchasing power",
        )

        if overnight_rate and period != "monthly":
            raise InvalidArgumentError(
                "The purchasing power of cash at the overnight rate is only available with "
                "period='monthly', as the interest is compounded to the end of every month."
            )

        purchasing_power = 100 / rebase_to_first(
            self._get_consumer_price_index(countries, period).loc[
                self._start_date : self._end_date
            ]
        )

        if overnight_rate:
            cash = resample_to_period(
                compound_overnight_rate(
                    self._get_overnight_rate(None).loc[
                        self._start_date : self._end_date
                    ],
                    OVERNIGHT_RATE_DAY_COUNTS,
                ),
                "monthly",
            )

            # The euro members hold euros, which earn €STR; they are only included when
            # asked for, so the default is one column per currency.
            areas = {
                country: country if country in cash.columns else "Euro Area"
                for country in purchasing_power.columns
                if country in cash.columns
                or (
                    countries is not None
                    and country in EURO_AREA_MEMBERS
                    and "Euro Area" in cash.columns
                )
            }
            purchasing_power = pd.DataFrame(
                {
                    country: purchasing_power[country]
                    * cash[area].reindex(purchasing_power.index)
                    for country, area in areas.items()
                },
                index=purchasing_power.index,
            )

        return finalize_dataset(
            dataset=purchasing_power,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name=(
                "Purchasing Power of Cash" if overnight_rate else "Purchasing Power"
            ),
            countries=countries,
            growth=growth,
            lag=lag,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_producer_price_index(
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
    ):
        """
        Get the Producer Price Index (PPI) of a variety of countries: the average change in the prices domestic
        producers receive for their output.

        The Producer Price Index (PPI) measures the average change in the prices domestic producers receive for their
        output. It measures cost pressure upstream of the Consumer Price Index (CPI), as far as producers pass rising
        input costs on to their customers.

        Each country's headline index comes monthly from its official publisher:

        - Eurostat for the euro area, the European Union and around 35 European countries:
          the industrial producer prices on the domestic market (industry except
          construction, sewerage and waste management), indexed to 100 in 2021.
        - The Bureau of Labor Statistics for the United States: the PPI for final demand,
          indexed to 100 in November 2009, with the full history through FRED, which republishes it.
        - The Bank of Japan for Japan: the Corporate Goods Price Index (domestic), indexed
          to 100 in 2020, from 1960.

        China is not included: the National Bureau of Statistics of China publishes its producer prices as changes rather
        than as an index, and its database refuses automated requests. Its monthly year-on-year figure is in
        the economic calendar.

        None of the indices is seasonally adjusted, so changes are best taken year over year (the growth over a lag of 12
        on monthly data), as decimals (0.057 for 5.7%). The base year differs per country, so compare growth rather than
        levels.

        The producer price index measures the price changes that domestic producers receive for their output, so it
        shows cost pressure upstream and reaches consumers only as far as producers pass it on. Set a producer rise
        against the consumer index's change over the same months: a rise in producer prices that the consumer index has
        not shown has either not been passed on yet or has not reached the shops.

        For more information, see the following source:

        - Eurostat, Short-term business statistics (sts), metadata:
          https://ec.europa.eu/eurostat/cache/metadata/en/sts_esms.htm

        Also known as: PPI, wholesale prices, factory gate prices, upstream inflation.

        Data source:
        - Eurostat, Producer prices in industry, domestic market, monthly data (`sts_inppd_m`):
          https://ec.europa.eu/eurostat/databrowser/view/sts_inppd_m/default/table
        - FRED (Federal Reserve Bank of St. Louis), Producer price index, United States (PPIFID):
          https://fred.stlouisfed.org/series/PPIFID
        - U.S. Bureau of Labor Statistics, Producer price index, United States (WPUFD4):
          https://data.bls.gov/timeseries/WPUFD4
        - Bank of Japan, Corporate Goods Price Index, producer price index (PR01, PRCG20_2200000000):
          https://www.stat-search.boj.or.jp/index_en.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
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
            pd.DataFrame: A DataFrame containing the Producer Price Index per country.

        Notes:
        - The BLS API returns about the last three years; with a FRED API key the full history comes from FRED.
        - Quarterly and yearly values are the average of the months, for complete periods only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-10-01', end_date='2026-09-30')

        economics.get_producer_price_index(
            countries=['United States', 'Euro Area', 'Japan'],
            period='monthly',
            growth=True,
            lag=12,
        )
        ```

        Which returns:

        |         |   United States |   Euro Area |   Japan |
        |:--------|----------------:|------------:|--------:|
        | 2025-10 |          0.0284 |     -0.004  |  0.0282 |
        | 2025-11 |          0.0314 |     -0.0126 |  0.0281 |
        | 2025-12 |          0.0314 |     -0.0204 |  0.0248 |
        | 2026-01 |          0.0308 |     -0.021  |  0.0247 |
        | 2026-02 |          0.0337 |     -0.0303 |  0.0223 |
        | 2026-03 |          0.0429 |      0.0198 |  0.0301 |
        | 2026-04 |          0.057  |      0.0493 |  0.0553 |
        | 2026-05 |          0.0592 |      0.0586 |  0.068  |
        | 2026-06 |          0.0559 |      0.046  |  0.0752 |
        | 2026-07 |          0.0494 |      0.0578 |  0.0773 |
        | 2026-08 |          0.0561 |      0.083  |  0.0759 |
        | 2026-09 |          0.0634 |      0.1113 |  0.0677 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "producer price index",
        )

        producer_price_index = average_monthly_index(
            self._get_monthly_industrial_prices("producer", countries), period
        )

        return finalize_dataset(
            dataset=producer_price_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Producer Price Index",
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

    @handle_errors
    def get_export_price_index(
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
    ):
        """
        Get the Export Price Index of a variety of countries: the average change in the prices a country's producers
        receive for the goods they sell abroad.

        The Export Price Index measures the average change in the prices a country's producers receive for the goods they
        sell abroad. Together with the Import Price Index it gives the terms of trade, and it shows how much of a
        currency move or a foreign price shock exporters pass on.

        Each country's index comes monthly from its official publisher:

        - Eurostat for the euro area, the European Union and around 35 European countries:
          the industrial producer prices on the non-domestic market (industry except
          construction, sewerage and waste management), indexed to 100 in 2021. For the euro area these
          include sales to other members.
        - The Bureau of Labor Statistics for the United States: the export price index of
          all commodities, indexed to 100 in 2000, with the full history through FRED.
        - The Bank of Japan for Japan: the export price index in yen, indexed to 100 in 2020, from 1960.

        None of the indices is seasonally adjusted, so changes are best taken year over year (the growth over a lag of 12
        on monthly data), as decimals (0.057 for 5.7%). The base year differs per country, so compare growth rather than
        levels.

        For more information, see the following source:

        - Eurostat, Short-term business statistics (sts), metadata:
          https://ec.europa.eu/eurostat/cache/metadata/en/sts_esms.htm

        Also known as: export prices, XPI.

        Data source:
        - Eurostat, Producer prices in industry, non-domestic market, monthly data (`sts_inppnd_m`):
          https://ec.europa.eu/eurostat/databrowser/view/sts_inppnd_m/default/table
        - FRED (Federal Reserve Bank of St. Louis), Export price index, United States (IQ):
          https://fred.stlouisfed.org/series/IQ
        - U.S. Bureau of Labor Statistics, Export price index, United States (EIUIQ):
          https://data.bls.gov/timeseries/EIUIQ
        - Bank of Japan, Corporate Goods Price Index, export price index (PR01, PRCG20_2400000000):
          https://www.stat-search.boj.or.jp/index_en.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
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
            pd.DataFrame: A DataFrame containing the Export Price Index per country.

        Notes:
        - The BLS API returns about the last three years; with a FRED API key the full history comes from FRED.
        - Quarterly and yearly values are the average of the months, for complete periods only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-10-01', end_date='2026-09-30')

        economics.get_export_price_index(
            countries=['United States', 'Euro Area', 'Japan'],
            period='monthly',
            growth=True,
            lag=12,
        )
        ```

        Which returns:

        |         |   United States |   Euro Area |   Japan |
        |:--------|----------------:|------------:|--------:|
        | 2025-10 |                 |     -0.0052 |  0.0224 |
        | 2025-11 |          0.0329 |     -0.0087 |  0.0205 |
        | 2025-12 |          0.0341 |     -0.0147 |  0.04   |
        | 2026-01 |          0.0251 |     -0.0129 |  0.0494 |
        | 2026-02 |          0.038  |     -0.018  |  0.0838 |
        | 2026-03 |          0.0564 |      0.0121 |  0.113  |
        | 2026-04 |          0.0931 |      0.0323 |  0.1809 |
        | 2026-05 |          0.1135 |      0.042  |  0.2057 |
        | 2026-06 |          0.0998 |      0.042  |  0.2126 |
        | 2026-07 |          0.0812 |      0.0525 |  0.195  |
        | 2026-08 |          0.0928 |      0.0623 |  0.1811 |
        | 2026-09 |          0.1163 |      0.0747 |  0.1822 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "export price index",
        )

        export_price_index = average_monthly_index(
            self._get_monthly_industrial_prices("export", countries), period
        )

        return finalize_dataset(
            dataset=export_price_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Export Price Index",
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

    @handle_errors
    def get_import_price_index(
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
    ):
        """
        Get the Import Price Index of a variety of countries: the average change in the prices of the goods a country
        buys from abroad.

        The Import Price Index measures the average change in the prices of the goods a country buys from abroad. It
        shows how foreign price shocks and currency moves reach the domestic economy, ahead of the Producer and Consumer
        Price Indices.

        Each country's index comes monthly from its official publisher:

        - Eurostat for the euro area, the European Union and around 20 European countries:
          the import prices of industrial products (mining, manufacturing and energy
          supply), indexed to 100 in 2021. For the euro area these include imports from other members.
        - The Bureau of Labor Statistics for the United States: the import price index of
          all commodities, indexed to 100 in 2000, with the full history through FRED.
        - The Bank of Japan for Japan: the import price index in yen, indexed to 100 in 2020, from 1960.

        None of the indices is seasonally adjusted, so changes are best taken year over year (the growth over a lag of 12
        on monthly data), as decimals (0.057 for 5.7%). The base year differs per country, so compare growth rather than
        levels.

        For more information, see the following source:

        - Eurostat, Short-term business statistics (sts), metadata:
          https://ec.europa.eu/eurostat/cache/metadata/en/sts_esms.htm

        Also known as: import prices, MPI.

        Data source:
        - Eurostat, Import prices in industry, monthly data (`sts_inpi_m`):
          https://ec.europa.eu/eurostat/databrowser/view/sts_inpi_m/default/table
        - FRED (Federal Reserve Bank of St. Louis), Import price index, United States (IR):
          https://fred.stlouisfed.org/series/IR
        - U.S. Bureau of Labor Statistics, Import price index, United States (EIUIR):
          https://data.bls.gov/timeseries/EIUIR
        - Bank of Japan, Corporate Goods Price Index, import price index (PR01, PRCG20_2600000000):
          https://www.stat-search.boj.or.jp/index_en.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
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
            pd.DataFrame: A DataFrame containing the Import Price Index per country.

        Notes:
        - The BLS API returns about the last three years; with a FRED API key the full history comes from FRED.
        - Quarterly and yearly values are the average of the months, for complete periods only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-10-01', end_date='2026-09-30')

        economics.get_import_price_index(
            countries=['United States', 'Euro Area', 'Japan'],
            period='monthly',
            growth=True,
            lag=12,
        )
        ```

        Which returns:

        |         |   United States |   Euro Area |   Japan |
        |:--------|----------------:|------------:|--------:|
        | 2025-10 |                 |     -0.0231 | -0.016  |
        | 2025-11 |         -0.0007 |     -0.0291 | -0.017  |
        | 2025-12 |          0      |     -0.036  |  0.0018 |
        | 2026-01 |          0.0021 |     -0.0357 |  0.0072 |
        | 2026-02 |          0.0099 |     -0.033  |  0.0283 |
        | 2026-03 |          0.0226 |      0.015  |  0.0831 |
        | 2026-04 |          0.0452 |      0.0617 |  0.217  |
        | 2026-05 |          0.0688 |      0.073  |  0.2642 |
        | 2026-06 |          0.0675 |      0.0604 |  0.3042 |
        | 2026-07 |          0.0602 |      0.064  |  0.2939 |
        | 2026-08 |          0.0674 |      0.0835 |  0.2506 |
        | 2026-09 |          0.081  |      0.1072 |  0.2376 |
        """
        check_period_type(period)

        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "import price index",
        )

        import_price_index = average_monthly_index(
            self._get_monthly_industrial_prices("import", countries), period
        )

        return finalize_dataset(
            dataset=import_price_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Import Price Index",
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

    def _with_bis_house_prices_of_china(
        self, house_prices: pd.DataFrame, quarterly: bool, inflation_adjusted: bool
    ) -> pd.DataFrame:
        """
        Replaces China's OECD house price index with the BIS one.

        The OECD's index for China kept rising after 2021, while the National Bureau of
        Statistics' prices of newly built homes in 70 cities, which the BIS publishes and
        the Global Macro Database follows, fell from 2022 and were below a year earlier in
        almost every month since. China's index therefore comes from the BIS, rebased to
        2015 = 100 like the OECD indices; a year is the average of its four quarters. When
        the BIS can't be reached, China is left out rather than shown with the OECD index.

        Args:
            house_prices (pd.DataFrame): The OECD house price indices, a column per country.
            quarterly (bool): Whether the indices are quarterly (else yearly).
            inflation_adjusted (bool): Whether the indices are real (else nominal).

        Returns:
            pd.DataFrame: The house price indices with China's from the BIS.
        """
        house_prices = house_prices.drop(columns="China", errors="ignore")
        end_date = self._end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        # Read the whole of 2015, the base year, whatever the date range: a range ending
        # before 2016 would otherwise rebase on part of the year, or on nothing at all.
        china = bis_model.get_residential_property_prices(
            "CN",
            inflation_adjusted=inflation_adjusted,
            start_date=min(self._start_date or "2015-01-01", "2015-01-01"),
            end_date=max(end_date, "2015-12-31"),
        )

        if china.empty:
            return house_prices

        china = china / china[china.index.year == 2015].mean() * 100  # noqa: PLR2004
        # Cut to the end date before averaging the years, so a year the range ends in
        # stays out as it does for the OECD indices.
        china = china.loc[:end_date]

        if not quarterly:
            years = china.groupby(china.index.asfreq("Y"))
            china = years.mean()[years.count() == 4]  # noqa: PLR2004

        return house_prices.join(china.rename("China"), how="outer")

    @handle_errors
    def get_terms_of_trade(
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
    ):
        """
        Get the terms of trade of a variety of countries: the prices a country receives for its exports relative to
        the prices it pays for its imports, how many imports a unit of exports buys.

        The terms of trade are the prices a country receives for its exports relative to the prices it pays for its
        imports: how many imports a unit of exports buys. Rising terms of trade raise a country's real income without any
        change in what it produces. An oil exporter gains when oil prices rise and an energy importer such as the euro
        area loses, as in 2022. The terms of trade move the current account and, for commodity exporters, the exchange
        rate.

        The formula is as follows:

        - Terms of Trade = Export Price Index / Import Price Index * 100

        The export and import price indices are those of the export price index and the import price index, monthly from
        each country's official publisher. Eurostat covers the euro area, the European Union and around 35 European
        countries (the industrial producer prices on the non-domestic market over the import prices of industrial
        products, both 2021 = 100), the Bureau of Labor Statistics the United States (the export and import price indices
        of all commodities, 2000 = 100) and the Bank of Japan Japan (in yen, 2020 = 100). Both indices of a country have
        the same base year, so the terms of trade are 100 in that year. They cover goods (for Eurostat industrial goods),
        not services.

        The terms of trade are 100 in the base year, so a value above 100 means export prices have risen relative to
        import prices since then and a unit of exports buys more imports. A fall below 100 costs real income even when
        output is unchanged, and the terms of trade show in the current account and, for commodity exporters, in the
        exchange rate. Each country's two indices share a base year, but bases differ across countries, so compare a
        country's own history, and remember that the goods coverage leaves out services.

        For more information, see the following source:

        - International Monetary Fund (2009). Export and Import Price Index Manual: Theory and Practice. Chapter 18,
          "Terms of Trade and Real Gross Domestic Income".

        Also known as: terms of trade index, TOT, export to import price ratio, net barter terms of trade.

        Data source:
        - Eurostat, Producer prices in industry, non-domestic market, monthly data (`sts_inppnd_m`):
          https://ec.europa.eu/eurostat/databrowser/view/sts_inppnd_m/default/table
        - FRED (Federal Reserve Bank of St. Louis), Export price index, United States (IQ):
          https://fred.stlouisfed.org/series/IQ
        - U.S. Bureau of Labor Statistics, Export price index, United States (EIUIQ):
          https://data.bls.gov/timeseries/EIUIQ
        - Bank of Japan, Corporate Goods Price Index, export price index (PR01, PRCG20_2400000000):
          https://www.stat-search.boj.or.jp/index_en.html
        - Eurostat, Import prices in industry, monthly data (`sts_inpi_m`):
          https://ec.europa.eu/eurostat/databrowser/view/sts_inpi_m/default/table
        - FRED (Federal Reserve Bank of St. Louis), Import price index, United States (IR):
          https://fred.stlouisfed.org/series/IR
        - U.S. Bureau of Labor Statistics, Import price index, United States (EIUIR):
          https://data.bls.gov/timeseries/EIUIR
        - Bank of Japan, Corporate Goods Price Index, import price index (PR01, PRCG20_2600000000):
          https://www.stat-search.boj.or.jp/index_en.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods.
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least two years of monthly and three years of quarterly
                data before the start date, so a longer window needs an earlier start_date. Defaults to None.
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
            pd.DataFrame: The terms of trade as an index (100 in the base year of the price indices), a column per
            country.

        Notes:
        - The BLS indices cover the last three years without a FRED API key.
        - The indices are not seasonally adjusted, which matters little for their ratio.
        - Quarterly and yearly values are the ratio of the averages of the months, for complete periods only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2021-01-01', end_date='2025-12-31')

        economics.get_terms_of_trade(
            countries=['Euro Area', 'Germany', 'Spain', 'Japan'], period='yearly'
        )
        ```

        Which returns:

        |      |   Euro Area |   Germany |    Spain |   Japan |
        |:-----|------------:|----------:|---------:|--------:|
        | 2021 |     99.9833 |  100      | 100.008  | 89.0671 |
        | 2022 |     93.6775 |   92.9962 |  93.4469 | 74.4419 |
        | 2023 |     99.769  |  100.381  |  96.8774 | 81.2096 |
        | 2024 |    101.58   |  102.155  |  97.3472 | 84.6061 |
        | 2025 |    102.809  |  103.835  |  98.9871 | 87.777  |
        """
        check_period_type(period)
        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "terms of trade",
        )

        export_prices = average_monthly_index(
            self._get_monthly_industrial_prices("export", countries), period
        )
        import_prices = average_monthly_index(
            self._get_monthly_industrial_prices("import", countries), period
        )
        shared_countries = export_prices.columns.intersection(import_prices.columns)
        terms_of_trade = (
            export_prices[shared_countries]
            / import_prices[shared_countries].reindex(export_prices.index)
            * 100
        )

        return finalize_dataset(
            dataset=terms_of_trade,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Terms of Trade",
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

    @handle_errors
    def get_house_prices(
        self,
        countries: list[str] | str | None = None,
        quarterly: bool | None = None,
        inflation_adjusted: bool = False,
        measure: str = "index",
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
        Get the house price index of a variety of countries: how the prices of residential property move over time.

        A house price index tracks how the prices of residential property move over time. In most cases the nominal index
        covers the sales of newly-built and existing dwellings, following the recommendations of the RPPI (Residential
        Property Prices Indices) manual. The real index is the nominal index divided by the consumers' expenditure
        deflator of each country from the OECD national accounts database, so it shows house prices after inflation.

        The OECD publishes both indices, seasonally adjusted, and is the only source with quarterly data. Annual data
        comes from the Global Macro Database (GMDB), unless the OECD is chosen as the source. China's index comes from
        the Bank for International Settlements instead: the National Bureau of Statistics' prices of newly built homes in
        70 cities (nominal, or deflated by consumer prices), rebased to 2015 = 100. The OECD's own index for China kept
        rising while these prices fell. All indices are based on 2015 = 100.

        Two of the OECD's analytical house price indicators value housing against fundamentals. The price-to-income ratio
        sets house prices against the nominal disposable income per head, and the price-to-rent ratio sets them against
        rents, the housing counterpart of a price-earnings ratio. Both are indices with 2015 = 100, so a value of 120
        means housing is 20% more expensive relative to incomes or rents than in 2015, and a ratio far above its
        long-term average means housing is expensive against its own history. They cover the OECD's members and some
        partner countries, quarterly or annual,
        and not the countries of the GMDB or the BIS.

        The formula for each ratio is as follows, with Income Index the nominal disposable income per head index:

        - Price to Income Ratio = Nominal House Price Index / Income Index * 100
        - Price to Rent Ratio = Nominal House Price Index / Rent Price Index * 100

        The house price index is 2015 = 100, so a value of 120 is 20% above the 2015 level, and its real version is the
        same series divided by the consumer deflator. A nominal index that rises while the real one stays flat means
        inflation accounts for the whole move. The price to income and price to rent ratios set the index against
        disposable income per head and against rents, so a rising ratio means house prices have outrun the income or
        rent that supports them, and it is read against the ratio's own history rather than against another country's
        level.

        For more information, see the following source:

        - OECD, Housing prices: https://www.oecd.org/en/data/indicators/housing-prices.html

        Also known as: real estate prices, property prices, housing index, price to income ratio, price to rent
        ratio, housing affordability, housing valuation.

        Data source:
        - OECD, Analytical house prices indicators, nominal and real house prices and the price-to-income and
          price-to-rent ratios (DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES, HPI, RHP, HPI_YDH, HPI_RPI):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_AN_HOUSE_PRICES%40DF_HOUSE_PRICES&df[ag]=OECD.ECO.MPD
        - Bank for International Settlements, Selected residential property prices, China (WS_SPP):
          https://data.bis.org/topics/RPP
        - Global Macro Database, House price index, nominal and real (HPI, rHPI):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            quarterly (bool | None, optional): Whether to return the quarterly data (True) or the
                annual data (False). Defaults to None, which returns the quarterly data, the
                highest frequency the OECD publishes.
            inflation_adjusted (bool, optional): Whether to return the inflation adjusted data or the nominal data.
                Defaults to False.
            measure (str, optional): The measure. Options are: "index" (the house price index), "price_to_income"
                (the price-to-income ratio), "price_to_rent" (the price-to-rent ratio). The ratios come from the
                OECD and are the same in real terms, so they do not take inflation_adjusted. Defaults to "index".
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB),
                which is annual. Defaults to None, which uses the OECD for quarterly data and the GMDB for
                annual data; asking for the GMDB together with quarterly data logs a warning.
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
            pd.DataFrame: A DataFrame containing the House Prices.

        Notes:
        - By default the data is quarterly, from the OECD. Without quarterly data the data is annual from the GMDB,
          unless the OECD is chosen as the source (also when the Economics class was initialized that way), which
          takes the annual data from the OECD.
        - The ratios are the columns Price-to-Income Ratio and Price-to-Rent Ratio, from the OECD dataflow
          `DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES`.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date='2023-12-31')

        economics.get_house_prices(
            countries=['Japan', 'Netherlands', 'Ireland'],
            quarterly=False,
            inflation_adjusted=True
        )
        ```

        Which returns:

        |      |   Japan |   Netherlands |   Ireland |
        |:-----|--------:|--------------:|----------:|
        | 2015 | 100     |       100     |   100     |
        | 2016 | 102.645 |       106.044 |   108.503 |
        | 2017 | 104.009 |       113.945 |   120.785 |
        | 2018 | 105.604 |       122.047 |   128.926 |
        | 2019 | 106.087 |       126.665 |   128.744 |
        | 2020 | 107.773 |       135.898 |   130.088 |
        | 2021 | 115.407 |       156.892 |   144.681 |
        | 2022 | 121.069 |       150.691 |   145.71  |
        | 2023 | 119.632 |       145.341 |   141.362 |
        """
        check_option("measure", measure, ("index", *oecd_model.HOUSE_PRICE_RATIOS))
        if measure != "index" and inflation_adjusted:
            raise InvalidArgumentError(
                "The price-to-income and price-to-rent ratios divide two nominal indices, so they are the same in "
                "real terms: leave inflation_adjusted at False."
            )
        # Quarterly is the highest frequency these indicators are published at.
        quarterly = True if quarterly is None else quarterly
        source_chosen = gmdb_source is not None
        gmdb_source = gmdb_source if gmdb_source is not None else self._gmdb_source

        # The GMDB is yearly, so quarterly data comes from the OECD unless the GMDB was
        # asked for by name.
        if gmdb_source and quarterly:
            if source_chosen:
                logger.warning(
                    "The Global Macro Database publishes house prices yearly; set "
                    "gmdb_source=False for the quarterly OECD data."
                )
            else:
                gmdb_source = False

        if measure != "index":
            if gmdb_source and source_chosen:
                logger.warning(
                    "The price-to-income and price-to-rent ratios come from the OECD, not the Global Macro Database."
                )
            house_prices = oecd_model.get_house_price_ratio(
                measure,
                quarterly=quarterly,
                start_date=self._start_date,
                end_date=self._end_date,
            )
        elif gmdb_source:
            # The real index is the nominal one deflated by consumer prices.
            house_prices = (
                self._get_gmdb_series("rHPI", gmdb_forecasts=gmdb_forecasts)
                if inflation_adjusted
                else gmdb_model.get_house_price_index(
                    gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
                )
            )
        else:
            house_prices = oecd_model.get_house_prices(
                quarterly=quarterly,
                inflation_adjusted=inflation_adjusted,
                start_date=self._start_date,
                end_date=self._end_date,
            )
            house_prices = self._with_bis_house_prices_of_china(
                house_prices, quarterly=quarterly, inflation_adjusted=inflation_adjusted
            )

        return finalize_dataset(
            dataset=house_prices,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name=(
                "House Prices" if measure == "index" else "House Price Ratio"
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
        )

    @handle_errors
    def get_rent_prices(
        self,
        countries: list[str] | str | None = None,
        quarterly: bool | None = None,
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
        Get the housing rent price index of a variety of countries: how the prices paid for renting residential
        property move over time.

        The housing rent price index tracks how the prices paid for renting residential property move over time. It
        answers how the cost of housing develops for tenants, and, set against house prices, whether buying a home has
        become more or less expensive than renting one.

        The OECD publishes it in its analytical house price database from the rent component of each country's consumer
        price index, seasonally adjusted, as an index with 2015 = 100, quarterly (the default) or yearly. Together with
        the house price index it is a key input into measures of affordability and of the profitability of owning a house,
        such as the price to rent ratio.

        Rising rents show tight housing markets, where demand from new households and migration outpaces the supply of
        homes, and they feed directly into consumer price inflation, where housing has a large weight. When house prices
        rise much faster than rents, the price to rent ratio climbs, which means buyers pay more for the same housing
        services, either because they expect further price gains or because low mortgage rates make owning cheaper; a
        ratio far above its long-run average points to house prices that rents do not support. The index compares with its
        own history, with house prices and with the consumer price index.

        The index measures the rents that all tenants pay, most of whom are in existing leases, rather than the rents
        agreed on new leases, so it lags the market: Ambrose, Coulson and Yoshida (2015) find that rent indices built from
        repeated rents on the same units move differently from the official measures, and Adams, Loewenstein, Montag and
        Verbrugge (2023) show that an index of rents on new leases leads the consumer price index measure of rents.
        Regulated and social housing rents, which change by rule rather than with the market, carry large weights in some
        countries, and quality changes of the housing stock are hard to separate from price changes. The level of 100 is
        each country's 2015 average, so the index does not compare rent levels across countries.

        Close relatives are the house prices, including their price to rent and price to income ratios, the consumer price
        index, the inflation rate and the housing starts.

        For more information, see the following sources:

        - OECD, Housing prices: https://www.oecd.org/en/data/indicators/housing-prices.html
        - Ambrose, B. W., Coulson, N. E. and Yoshida, J. (2015). "The Repeat Rent Index." Review of Economics and
          Statistics, 97(5), 939-950.
        - Adams, B., Loewenstein, L., Montag, H. and Verbrugge, R. J. (2023). "Disentangling Rent Index Differences: Data,
          Methods, and Scope." Federal Reserve Bank of Cleveland Working Paper 22-38R.

        Also known as: rental prices, housing costs, rent index.

        Data source:
        - OECD, Analytical house prices indicators, rent prices (DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES, RPI):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_AN_HOUSE_PRICES%40DF_HOUSE_PRICES&df[ag]=OECD.ECO.MPD

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            quarterly (bool | None, optional): Whether to return the quarterly data (True) or the
                annual data (False). Defaults to None, which returns the quarterly data, the
                highest frequency the OECD publishes.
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
            pd.DataFrame: A DataFrame containing the Rent Prices.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date='2023-12-31')

        economics.get_rent_prices(
            countries=['Turkey', 'United States', 'United Kingdom'],
            quarterly=False)
        ```

        Which returns:

        |      |   Turkey |   United States |   United Kingdom |
        |:-----|---------:|----------------:|-----------------:|
        | 2015 |  100     |         100     |          100     |
        | 2016 |  108.66  |         103.773 |          101.725 |
        | 2017 |  118.577 |         107.731 |          102.699 |
        | 2018 |  130.041 |         111.627 |          103.174 |
        | 2019 |  143.185 |         115.765 |          103.924 |
        | 2020 |  156.574 |         119.382 |          105.399 |
        | 2021 |  172.625 |         122.062 |          107.148 |
        | 2022 |  221.217 |         129.426 |          110.897 |
        | 2023 |  405.025 |         139.72  |          117.271 |
        """
        # Quarterly is the highest frequency these indicators are published at.
        quarterly = True if quarterly is None else quarterly

        rent_prices = oecd_model.get_rent_prices(
            quarterly=quarterly, start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=rent_prices,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Rent Prices",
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
    def get_commercial_real_estate_prices(
        self,
        countries: list[str] | str | None = None,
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
        Get the year-on-year growth of commercial real estate prices of around twenty economies: how the prices of
        offices, retail, industrial and apartment buildings change.

        Commercial real estate prices are the prices of offices, retail, industrial and apartment buildings, as distinct
        from residential house prices (see the house prices, a different asset class and market). Their year-on-year
        growth shows how this market moves.

        The prices come from the commercial property price indices the Bank for International Settlements collects from
        national sources, for around twenty economies: the euro area, the United States (from 1945), Japan, Denmark, the
        Netherlands, Germany, France, Spain and around ten more. Per country the index is a nominal one of commercial
        property, preferably of all commercial property in the whole country. The United Arab Emirates and Argentina publish
        prices per square metre rather than an index, so they have no column. When a FRED API key is set on the Economics
        class, the United States comes from FRED's series sourced from the IMF's Financial Soundness Indicators instead.

        These are transaction-based indices rather than the appraisal-smoothed indices of institutional benchmarks such
        as the NCREIF Property Index, which is not freely available anywhere. Appraisals lag and smooth market values
        (Geltner, 1993), so expect more volatility and less autocorrelation than an appraisal-based series would show.

        The commercial real estate price growth is the change over a year, so a positive value means offices, retail,
        industrial or apartment buildings cost more than a year earlier and a negative value the reverse. The prices are
        transaction based, so they move more and smooth less than the appraisal indices of institutional benchmarks, and
        the same market can look more volatile here. Read the growth against the same country's residential house price
        growth only as a comparison of two different asset markets, not as one measure.

        For more information, see the following source:

        - Geltner, D. (1993). "Estimating Market Values from Appraised Values without Assuming an Efficient Market."
          Journal of Real Estate Research, 8(3), 325-345.

        Also known as: commercial property price index, CRE price index.

        Data source:
        - Bank for International Settlements, Commercial property prices (WS_CPP):
          https://data.bis.org/topics/CPP
        - FRED (Federal Reserve Bank of St. Louis), Commercial Real Estate Prices for United States (COMREPUSQ159N):
          https://fred.stlouisfed.org/series/COMREPUSQ159N

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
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
            pd.DataFrame: The quarterly change in commercial real estate prices on a year
            earlier, as a decimal fraction, with a column per country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date="2025-12-31")

        economics.get_commercial_real_estate_prices(countries=['United States', 'Euro Area', 'Japan', 'Germany'])
        ```

        Which returns:

        |        |   United States |   Euro Area |   Japan |   Germany |
        |:-------|----------------:|------------:|--------:|----------:|
        | 2025Q1 |         -0.027  |      0.0232 |  0.0289 |    0.0221 |
        | 2025Q2 |         -0.0494 |      0.0331 |  0.0197 |    0.0266 |
        | 2025Q3 |          0.0209 |      0.0173 |  0.0222 |    0.0264 |
        | 2025Q4 |          0.0109 |      0.0189 |  0.0104 |    0.0207 |
        """
        # The index is turned into its change on the same quarter a year earlier, the
        # measure FRED publishes, so both sources mean the same thing. With point_in_time,
        # the BIS is not asked, as it keeps no first releases.
        commercial_real_estate_prices = (
            pd.DataFrame()
            if self._point_in_time
            else change_over_periods(
                bis_model.get_commercial_property_prices(
                    buffered_start_date(self._start_date, "monthly"), self._end_date
                ),
                4,
            )
        )

        if self._fred_api_key:
            united_states = fred_model.get_commercial_real_estate_prices(
                self._start_date, self._end_date, self._fred_api_key
            )
            if not united_states.empty:
                united_states.index = united_states.index.asfreq("Q")
                commercial_real_estate_prices = commercial_real_estate_prices.drop(
                    columns="United States", errors="ignore"
                ).join(united_states, how="outer")

        return finalize_dataset(
            dataset=commercial_real_estate_prices,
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
            countries=countries,
            dropna=True,
        )

    @handle_errors
    def get_commodity_prices(
        self,
        commodity: str | list[str] | None = None,
        currency: str | None = None,
        deflate_with: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the World Bank's monthly commodity prices from 1960 (The Pink Sheet): the average price of each month in
        US dollars of around seventy commodities.

        The World Bank's Pink Sheet is the monthly history of commodity prices from 1960: the average price of each
        month, in US dollars, of around seventy commodities. Among them are crude oil (Brent, WTI, Dubai), natural gas,
        coal, gold, silver, platinum, copper, aluminum, iron ore, nickel, zinc, grains, softs and fertilizers. Futures
        prices from exchanges reach back to 2000 at most, which leaves out the commodity booms and busts of the 1970s and
        1980s, such as gold's peak of January 1980 and the oil shocks.

        The units are those of the World Bank: US dollars per barrel ($/bbl) for crude oil, per million British thermal
        units ($/mmbtu) for natural gas, per troy ounce ($/troy oz) for gold, silver and platinum, per metric ton ($/mt)
        for coal, base metals, grains, oils and fertilizers, per kilogram ($/kg) for cocoa, coffee, tea, sugar, meat,
        fruit, cotton and rubber, per dry metric ton unit ($/dmtu) for iron ore, per cubic meter for logs and sawnwood
        and cents per sheet for plywood. The Natural gas index is an index (2010=100).

        Deflated with a country's prices, the prices are in real terms: in the money of the latest month of that
        country's consumer price index up to the end date, so that the gold price of 1980
        can be compared with today's.

        The prices can also be in another currency than the US dollar, such as the euro, the pound sterling, the yen, the
        Swiss franc or the renminbi. Each month's average price is converted at the average exchange rate of the same
        month, so that both cover the same days. The rates come from the Bank for International Settlements (BIS), which
        publishes the monthly averages of around 130 currencies against the US dollar from the central banks (the euro as
        the euro area series, from June 1974). The same units then hold in that currency (euros per barrel, euro cents
        per sheet of plywood), except for the Natural gas index, which is not converted.

        With both, the prices are converted first and deflated after, so the deflating country is the country whose money
        the currency is: euros deflated with the Euro Area give prices in euros of the latest month of the euro area
        consumer price index.

        The formula is as follows, with $$CPI_Latest$$ the index of the latest month:

        - Price in Currency = Price in US Dollars * Exchange Rate
        - Real Price = Price * CPI_Latest / CPI

        Where the Exchange Rate is the average of the month in units of the currency per US
        dollar (e.g. 0.854 euro per US dollar, an EUR/USD rate of 1.171) and the Price is
        the price in US dollars, or in the currency when one is given.

        Each commodity's price is in its own unit, so compare a commodity with its own history and never one commodity's
        level with another's. The real price puts each month in the money of the latest consumer price index, so a high
        real price today means the commodity is expensive in today's money, which is the comparison that makes 1980 and
        today comparable. Futures-based prices start around 2000, so the Pink Sheet is the series to use for the earlier
        booms and busts.

        The price in currency converts the dollar price at the month's average rate of the currency per US dollar, so
        the price in a local currency rises when that currency weakens even if the dollar price is unchanged.

        Also known as: Pink Sheet, commodity price history, long-run gold price, real gold
        price, real oil price, inflation-adjusted commodity prices, oil price in euros, gold
        price in local currency.

        Data source:
        - World Bank, Commodity Price Data (The Pink Sheet), monthly prices (CMO-Historical-Data-Monthly):
          https://www.worldbank.org/en/research/commodity-markets
        - Bank for International Settlements, US dollar exchange rates, monthly averages (WS_XRU):
          https://data.bis.org/topics/XRU
        - Eurostat, HICP, monthly data (index) (`prc_hicp_minr`):
          https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table
        - Office for National Statistics, CPI index 00: all items (D7BT):
          https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23
        - Statistics Bureau of Japan, Consumer Price Index, all items (zmiYYYYaa):
          https://www.stat.go.jp/data/cpi/
        - Bank for International Settlements, Consumer prices (WS_LONG_CPI):
          https://data.bis.org/topics/CPI
        - U.S. Bureau of Labor Statistics, CPI-U, all items and components, not seasonally adjusted (CUUR0000SA0,
          CUUR0000SA0L1E, CUUR0000SA0E, CUUR0000SAF1, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://data.bls.gov/timeseries/CUUR0000SA0
        - FRED (Federal Reserve Bank of St. Louis), CPI-U, all items and components, not seasonally adjusted (CPIAUCNS,
          CPILFENS, CPIENGNS, CPIUFDNS, CUUR0000SAC, CUUR0000SAS, CUUR0000SAH1):
          https://fred.stlouisfed.org/series/CPIAUCNS

        Args:
            commodity (str | list[str] | None, optional): The commodities, e.g. "Gold" or
                ["Gold", "Crude oil Brent"], as named by the World Bank without commas ("Crude
                oil, Brent" is "Crude oil Brent"), in any casing. Defaults to None, which
                returns all of them.
            currency (str | None, optional): The ISO 4217 code of the currency to express
                the prices in, e.g. "EUR", "GBP", "JPY", "CHF" or "CNY", converted at the BIS
                average exchange rate of each month. Defaults to None, which keeps the US
                dollar prices of the World Bank ("USD" does the same).
            deflate_with (str | None, optional): The country whose consumer price index the
                prices are deflated with, after the conversion into currency, e.g. "United
                States" for US dollar prices or "Euro Area" for euro prices. Defaults to None,
                which returns nominal prices.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            growth (bool, optional): Whether to calculate the growth. Defaults to False.
            lag (int, optional): The lag in months for the growth, e.g. 12 for the change
                over a year. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result.
                Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The monthly prices with a column per commodity.

        Notes:
        - World Bank, "Commodity Markets: The Pink Sheet", monthly prices, licensed under
        CC BY 4.0.
        - The prices are monthly averages: a peak within a month, such as gold's $850 London
        fix of 21 January 1980, is higher than the average of its month.
        - BIS, "Bilateral exchange rates" (`WS_XRU`), the monthly averages (collection A) in
        units of national currency per US dollar. A price converted at the rate of the end of
        each month, or at the latest rate, differs from it by the move of the currency within
        the month.
        - A currency is converted for the months the BIS has a rate for: from June 1974 for
        the euro (the BIS euro area series) and from the start of its BIS history for the
        others; earlier months are NaN.
        - A month after the latest month of the consumer price index, which is published a few weeks late, keeps its
          nominal price, and a month the consumer price index skipped has no real price.
        - A month without an exchange rate, such as the latest month before the BIS publishes its average a few days
          after the month ends, has no price in the currency (NaN), and a warning names those months.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2025-10-01", end_date="2026-10-31")

        economics.get_commodity_prices(commodity=["Crude oil Brent", "Gold"], currency="EUR")
        ```

        Which returns:

        |         |   Crude oil Brent |    Gold |
        |:--------|------------------:|--------:|
        | 2025-10 |           55.6312 | 3489.2  |
        | 2025-11 |           55.017  | 3535.45 |
        | 2025-12 |           53.551  | 3680.24 |
        | 2026-01 |           56.9133 | 4049.53 |
        | 2026-02 |           60.133  | 4245.68 |
        | 2026-03 |           89.7212 | 4201.41 |
        | 2026-04 |          102.854  | 4032.99 |
        | 2026-05 |           92.0936 | 3929.61 |
        | 2026-06 |           74.1506 | 3671.06 |
        | 2026-07 |           73.0464 | 3567.36 |
        | 2026-08 |           78.4106 | 3804.94 |
        | 2026-09 |          101.456  | 3751.61 |
        | 2026-10 |          111.593  | 3664.7  |
        """
        prices = world_bank_model.get_commodity_prices()

        if commodity is not None:
            requested = helpers.split_values(commodity)
            by_lowercase = {name.lower(): name for name in prices.columns}
            missing = [name for name in requested if name.lower() not in by_lowercase]
            if missing:
                logger.warning(
                    "The following commodities are not available: %s. Available are %s.",
                    ", ".join(f"'{name}'" for name in missing),
                    ", ".join(prices.columns),
                )
            prices = prices[
                [
                    by_lowercase[name.lower()]
                    for name in requested
                    if name not in missing
                ]
            ]

        if currency is not None and currency.strip().upper() != "USD":
            currency = currency.strip().upper()
            # The rates reach back far enough for growth over lag months, so the first months
            # of the range have a growth rate as they have in US dollars.
            rate_start = min(
                buffered_start_date(self._start_date, "monthly"),
                pd.date_range(
                    end=pd.Timestamp(self._start_date).replace(day=1),
                    periods=lag + 2,
                    freq="MS",
                )[0].strftime("%Y-%m-%d"),
            )
            exchange_rate = bis_model.get_monthly_average_exchange_rate(
                currency, rate_start, self._end_date
            )
            if exchange_rate.empty:
                raise InvalidArgumentError(
                    f"The BIS publishes no monthly average exchange rate of {currency} against "
                    "the US dollar to convert the prices with. Pass an ISO 4217 code such as "
                    "'EUR', 'GBP' or 'JPY'."
                )

            # Each month's average price at the same month's average rate; a month without a
            # rate has no price in the currency rather than one at another month's rate.
            in_dollars = [
                name
                for name in prices.columns
                if name not in world_bank_model.INDEX_COMMODITIES
            ]
            prices = prices.copy()
            prices[in_dollars] = prices[in_dollars].mul(
                exchange_rate.reindex(prices.index), axis=0
            )

            # The BIS publishes the average of a month a few days after it ends, so the
            # latest Pink Sheet month can lack a rate for a while.
            in_range = prices.loc[self._start_date[:7] : self._end_date[:7]]
            without_rate = in_range.index[in_range.index > exchange_rate.index[-1]]
            if len(without_rate) > 0:
                logger.warning(
                    "The BIS has no monthly average %s exchange rate for %s yet, so the "
                    "prices of those months are NaN.",
                    currency,
                    ", ".join(str(month) for month in without_rate),
                )

        if deflate_with is not None:
            consumer_price_index = self.get_consumer_price_index(
                countries=deflate_with, period="monthly", rounding=None
            )
            if consumer_price_index.empty:
                raise ValueError(
                    f"There is no monthly consumer price index for {deflate_with} to deflate "
                    "the prices with."
                )
            prices = helpers.deflate_with_price_index(
                prices, consumer_price_index.iloc[:, 0]
            )

        return finalize_dataset(
            dataset=prices,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Commodity Prices",
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            transform=transform,
            axis="rows",
            row_slice=True,
        )
