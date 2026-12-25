"""Output and Trade Module"""

__docformat__ = "google"

from financetoolkit.economics.helpers import (
    buffered_start_date,
    check_period_type,
    validate_period,
)
from financetoolkit.economics.sources import (
    bea_model,
    eurostat_model,
    gmdb_model,
    imf_model,
    oecd_model,
    ons_model,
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
from financetoolkit.utilities.statistics_model import finalize_dataset

# ruff: noqa: E501

logger = get_logger()


@filter_shown_columns
@track_sources
class OutputEconomics:
    """
    National accounts and trade: GDP, its growth and deflator, real GDP per capita, the output gap, corporate profits, consumption, investment, exports, imports, the trade balance, the current account, the net international investment position and foreign exchange reserves.
    """

    @staticmethod
    def _consumption_variable(component: str) -> str:
        """
        Returns the Global Macro Database variable of a part of final consumption.

        Args:
            component (str): "total", "household" or "government".

        Returns:
            str: The variable, e.g. "hcons".

        Raises:
            InvalidArgumentError: When the component is not one of the three.
        """
        variables = {"total": "cons", "household": "hcons", "government": "gcons"}

        check_option("component", component, tuple(variables))

        return variables[component]

    @handle_errors
    def get_gross_domestic_product(
        self,
        countries: list[str] | str | None = None,
        inflation_adjusted: bool = False,
        gmdb_source: bool | None = None,
        usd: bool = False,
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
        Get the Gross Domestic Product (GDP) of a variety of countries: the total value of the goods and services an
        economy produces in a year.

        The Gross Domestic Product (GDP) is the total value of the goods and services an economy produces in a year, the
        broadest measure of its size and of national income.

        The Global Macro Database (GMDB) publishes the total GDP in millions of national currency, nominal or adjusted
        for inflation (real), and in US dollars. The OECD publishes GDP per capita instead: the total divided by the
        population of the country, in current-price US dollars per person converted with Purchasing Power Parities
        (PPPs), which makes the level comparable across countries. Both are annual. The inflation-adjusted and US dollar
        figures are only available from the GMDB, so they always come from it.

        GDP comes as levels; its growth on the year before, or over more periods with a longer lag, shows how fast the
        economy grows.

        For more information, see the following source:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of
          National Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf

        Also known as: GDP, gross domestic product, national output, real GDP.

        Data source:
        - Global Macro Database, Nominal and real GDP (nGDP, rGDP, nGDP_USD, rGDP_USD):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Annual GDP per head, US dollars, current PPPs (DSD_NAMAIN10@DF_TABLE1_EXPENDITURE_HCPC, B1GQ_POP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_NAMAIN10%40DF_TABLE1_EXPENDITURE_HCPC&df[ag]=OECD.SDD.NAD

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            inflation_adjusted (bool, optional): Whether to return the inflation adjusted data. Defaults to False.
            gmdb_source (bool | None, optional): Whether to retrieve the data from the GMDB. Defaults to None, which falls back to the gmdb_source set on the Economics class (True by default).
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. With inflation_adjusted=True, real GDP in millions of US dollars at constant 2015 prices, converted at the 2015 market exchange rate (not at purchasing power parities), so its growth equals the growth of real GDP in the national currency. Always from the GMDB. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Gross Domestic Product

        Notes:
        - By default the data comes from the GMDB; the OECD can be chosen as the source instead.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_gross_domestic_product(inflation_adjusted=True, countries=['Netherlands', 'Germany', 'China'])
        ```

        Which returns:

        |      |   Netherlands |     Germany |       China |
        |:-----|--------------:|------------:|------------:|
        | 2015 |        699213 | 3.08436e+06 | 7.02512e+07 |
        | 2016 |        716132 | 3.15026e+06 | 7.50097e+07 |
        | 2017 |        736049 | 3.24792e+06 | 8.01788e+07 |
        | 2018 |        752633 | 3.28523e+06 | 8.55972e+07 |
        | 2019 |        769904 | 3.31842e+06 | 9.07907e+07 |
        | 2020 |        740429 | 3.16955e+06 | 9.29147e+07 |
        | 2021 |        786377 | 3.29206e+06 | 1.00878e+08 |
        | 2022 |        825789 | 3.35415e+06 | 1.04039e+08 |
        | 2023 |        820955 | 3.33152e+06 | 1.09674e+08 |
        | 2024 |        829705 | 3.3158e+06  | 1.15158e+08 |
        | 2025 |        844596 | 3.32724e+06 | 1.20916e+08 |
        """
        gmdb_source = gmdb_source if gmdb_source is not None else self._gmdb_source

        if gmdb_source or inflation_adjusted or usd:
            if not gmdb_source:
                logger.info(
                    "OECD does not provide inflation adjusted or US dollar GDP data, using "
                    "GMDB source instead."
                )

            # The real and nominal GDP, in national currency or US dollars.
            variable = ("rGDP" if inflation_adjusted else "nGDP") + (
                "_USD" if usd else ""
            )
            gross_domestic_product = self._get_gmdb_series(
                variable, gmdb_forecasts=gmdb_forecasts
            )
        else:
            gross_domestic_product = oecd_model.get_annual_gross_domestic_product(
                start_date=self._start_date, end_date=self._end_date
            )

        return finalize_dataset(
            dataset=gross_domestic_product,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Gross Domestic Product",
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
        )

    @handle_errors
    def get_gross_domestic_product_growth(
        self,
        countries: list[str] | str | None = None,
        year_over_year: bool = False,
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
        Get the quarterly growth of real Gross Domestic Product (GDP) of a variety of countries: how fast each economy
        grows.

        The growth of real Gross Domestic Product (GDP) is the measure of how fast an economy grows: the change in the
        volume of everything produced, adjusted for inflation, seasonal patterns and the number of working days. Two
        consecutive quarters of negative growth is a rule of thumb for a recession that the NBER does not use for its
        recession dates (see the recession indicator).

        Every country comes from its most current source: Eurostat for the euro area and the countries it covers
        (including the preliminary flash estimate for the euro area, about thirty days after the quarter ends), the
        Office for National Statistics for the United Kingdom and the OECD Quarterly National Accounts for every other
        country, including the United States and Japan.

        The growth is measured on the previous quarter (quarter on quarter), as Eurostat and the Office for National
        Statistics report it, or against the same quarter a year earlier. It is not annualized, so a US figure is about a
        quarter of the annualized rate the Bureau of Economic Analysis headlines.

        The formula is as follows:

        - GDP Growth = Real GDP / Real GDP(t-1) - 1

        Where Real GDP is the seasonally and calendar adjusted GDP in chain-linked volumes and Real GDP(t-1) that of the
        quarter before. The growth is a decimal fraction (0.006 for 0.6%). The year-on-year growth compares a quarter
        with the same quarter a year earlier, four quarters back, in place of the quarter before.

        For more information, see the following source:

        - National Bureau of Economic Research, Business Cycle Dating Procedure: Frequently Asked Questions:
          https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions

        Also known as: GDP growth, real GDP growth, economic growth, quarter-on-quarter
        growth.

        Data source:
        - Eurostat, GDP and main components, quarterly, chain linked volumes (`namq_10_gdp`, B1GQ):
          https://ec.europa.eu/eurostat/databrowser/view/namq_10_gdp/default/table
        - Office for National Statistics, GDP quarter on quarter growth, chained volume measures (IHYQ):
          https://www.ons.gov.uk/economy/grossdomesticproductgdp/timeseries/ihyq/qna
        - Office for National Statistics, GDP year on year growth, chained volume measures (IHYR):
          https://www.ons.gov.uk/economy/grossdomesticproductgdp/timeseries/ihyr/qna
        - OECD, Quarterly GDP growth, expenditure approach (DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD, B1GQ):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_NAMAIN1%40DF_QNA_EXPENDITURE_GROWTH_OECD&df[ag]=OECD.SDD.NAD

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            year_over_year (bool, optional): Whether to return the change on the same quarter a
                year earlier instead of on the previous quarter. Defaults to False.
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
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the quarterly growth of real GDP per country.

        Notes:
        - The growth is the source's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date='2026-09-30')

        economics.get_gross_domestic_product_growth(
            countries=['Euro Area', 'Germany', 'United Kingdom', 'United States', 'Japan']
        )
        ```

        Which returns:

        |        |   Euro Area |   Germany |   United Kingdom |   United States |   Japan |
        |:-------|------------:|----------:|-----------------:|----------------:|--------:|
        | 2025Q1 |       0.005 |     0.001 |            0.006 |          0.0004 |  0.005  |
        | 2025Q2 |       0     |     0     |            0     |          0.0099 |  0.0012 |
        | 2025Q3 |       0.003 |     0     |            0.002 |          0.0096 | -0.0037 |
        | 2025Q4 |       0.002 |     0.003 |            0     |          0.0005 |  0.0026 |
        | 2026Q1 |       0     |     0.004 |            0.006 |          0.0062 |  0.0048 |
        | 2026Q2 |       0.006 |     0.003 |            0.005 |          0.0055 |  0.0036 |
        """
        start_date = buffered_start_date(self._start_date, "monthly")

        gross_domestic_product_growth = self._combine_sources_for(
            [
                (
                    lambda: eurostat_model.get_gross_domestic_product_growth(
                        start_date, self._end_date, year_over_year=year_over_year
                    ),
                    None,
                ),
                (
                    lambda: ons_model.get_gross_domestic_product_growth(
                        year_over_year=year_over_year
                    ),
                    "United Kingdom",
                ),
                (
                    lambda: oecd_model.get_gross_domestic_product_growth(
                        year_over_year=year_over_year,
                        start_date=self._start_date,
                        end_date=self._end_date,
                    ),
                    None,
                ),
            ],
            countries,
        )

        return finalize_dataset(
            dataset=gross_domestic_product_growth,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Gross Domestic Product Growth",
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
    def get_gross_domestic_product_deflator(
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
        Get the GDP deflator of a variety of countries from the Global Macro Database (GMDB): the price level of
        everything an economy produces, against a base year.

        The GDP deflator is the price level of everything an economy produces, against a base year. It answers how much of
        the growth in nominal GDP is higher prices rather than more output, and it is the broadest measure of inflation in
        the domestic economy.

        The formula for the GDP deflator is as follows:

        - GDP Deflator = Nominal GDP / Real GDP * 100

        Where nominal GDP is the value of output at current prices and real GDP its value at the prices of the base year,
        as the System of National Accounts 2008 defines them, so the deflator is implied by the two rather than collected
        from a basket of prices. The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national
        statistics, reconstructed historical series and international compilations into one yearly panel per country,
        preferring modern official sources, and splices the sources by matching their growth rates rather than pasting
        their levels. It publishes the deflator as an annual index with 2015 = 100 for every country.

        It covers everything produced in the economy, including investment goods and government services, and leaves out
        imports, whereas the Consumer Price Index follows a fixed basket of what households buy, imports included. A gap
        between its yearly change and CPI inflation can therefore come from import prices or the terms of trade, as during
        an energy shock. Its yearly change is the inflation rate of domestic output; an oil exporter's deflator rises when
        oil prices rise, while an oil importer's CPI rises and its deflator does not. The index compares with its own
        history and with the consumer price index; its level against another country's says nothing, as both are set to
        100 in 2015.

        The deflator's weights follow what the economy produces each year rather than a fixed basket, so it adapts to new
        products but mixes price changes with shifts in the composition of output. Government services have no market
        price, so their output is often measured by their inputs, which ties that part of the deflator to public sector
        wages. Quality change, especially in computers and software, is hard to separate from price change. The deflator
        is revised with every revision of nominal or real GDP, and rebasing the national accounts to a new base year
        changes its history.

        Close relatives are the consumer price index, the inflation rate, the producer price index, the terms of trade and
        the GDP in nominal and inflation-adjusted terms.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: GDP deflator, implicit price deflator.

        Data source:
        - Global Macro Database, GDP deflator (deflator):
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
            pd.DataFrame: A DataFrame containing the Gross Domestic Product Deflator

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_gross_domestic_product_deflator(countries=['United States', 'Canada', 'Russia'])
        ```

        Which returns:

        |      |   United States |   Canada |   Russia |
        |:-----|----------------:|---------:|---------:|
        | 2015 |         100     |  100     |  100     |
        | 2016 |         100.95  |  100.717 |  102.844 |
        | 2017 |         102.758 |  103.306 |  108.345 |
        | 2018 |         105.112 |  105.012 |  119.179 |
        | 2019 |         106.847 |  106.636 |  123.068 |
        | 2020 |         108.284 |  107.778 |  124.173 |
        | 2021 |         113.225 |  116.168 |  146.784 |
        | 2022 |         121.278 |  125.325 |  173.542 |
        | 2023 |         125.766 |  127.261 |  185.098 |
        | 2024 |         128.887 |  130.738 |  204.816 |
        | 2025 |         132.537 |  134.076 |  214.754 |

        """

        gross_domestic_product_deflator = (
            gmdb_model.get_gross_domestic_product_deflator(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        )

        return finalize_dataset(
            dataset=gross_domestic_product_deflator,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Gross Domestic Product Deflator",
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
    def get_real_gross_domestic_product_per_capita(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the real GDP per capita of a variety of countries from the Global Macro Database (GMDB): the
        inflation-adjusted output per person, a measure of living standards.

        Real GDP per capita is the inflation-adjusted output per person, a measure of living standards. It answers how
        much an economy produces for each of its residents, and its growth how quickly the average standard of living
        rises once population growth is taken out.

        The formula for real GDP per capita is as follows:

        - Real GDP per Capita = Real Gross Domestic Product / Population

        Where real GDP is the value of the economy's output at constant prices, as the System of National Accounts 2008
        defines it, and population the number of residents. The figures are the Global Macro Database's own per-capita
        series rather than GDP divided by population here, which avoids subtle mismatches that can arise from differences
        in population coverage or timing between the two underlying series. The Global Macro Database (GMDB) of Müller,
        Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. It publishes the series yearly in national currency
        at constant prices or, as the GMDB converts it, in US dollars.

        Its growth is roughly real GDP growth minus population growth, so a country whose economy grows 2% a year with a
        population growing 2% a year does not grow richer per person. Over long periods it tracks productivity, the main
        source of rising living standards. Within a country it compares across years; across countries the levels compare
        only when converted into one currency, and market exchange rates leave out that goods and services are cheaper in
        poorer countries. Purchasing power parities correct for those price differences, as the Penn World Table of
        Feenstra, Inklaar and Timmer (2015) does, and give a better comparison of living standards than market exchange
        rates.

        GDP per capita is an average: it says nothing about how output is shared, so it can rise while most households see
        no gain. It counts output produced in the country, not income received by its residents: where multinationals book
        large profits, or many workers commute from abroad, GDP per capita overstates what residents earn, and gross
        national income per capita fits better. Population estimates are revised after each census, and the constant-price
        base and chain-linking of the national accounts change with benchmark revisions.

        Close relatives are the GDP, the GDP growth, the labour productivity, the income inequality, the population
        statistics and the output gap.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Feenstra, R. C., Inklaar, R. and Timmer, M. P. (2015). "The Next Generation of the Penn World Table." American
          Economic Review, 105(10), 3150-3182.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: real GDP per capita, real income per capita, standard of living.

        Data source:
        - Global Macro Database, Real GDP per capita (rGDP_pc, rGDP_pc_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in US dollars per person, converted by the Global Macro Database, instead of national currency per person, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Real Gross Domestic Product per Capita

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_real_gross_domestic_product_per_capita(countries=['Netherlands', 'Germany', 'China'])
        ```

        Which returns:

        |      |   Netherlands |   Germany |   China |
        |:-----|--------------:|----------:|--------:|
        | 2015 |       41275.9 |   37916.3 | 50786.7 |
        | 2016 |       42051.2 |   38480.1 | 53873.9 |
        | 2017 |       42965.9 |   39590.4 | 57266.1 |
        | 2018 |       43676.5 |   39987.4 | 60905.5 |
        | 2019 |       44387.7 |   40368.7 | 64386.9 |
        | 2020 |       42450.9 |   38593.8 | 65798   |
        | 2021 |       44851.3 |   40149.7 | 71412.9 |
        | 2022 |       46652.1 |   40642.1 | 73695.2 |
        | 2023 |       45922.4 |   40000.8 | 77801.2 |
        | 2024 |       46110.1 |   39702.4 | 81884.3 |
        | 2025 |       46646.5 |   39835.9 | 86171.3 |
        """

        real_gross_domestic_product_per_capita = self._get_gmdb_series(
            "rGDP_pc_USD" if usd else "rGDP_pc", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=real_gross_domestic_product_per_capita,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Real Gross Domestic Product per Capita",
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
        )

    @handle_errors
    def get_output_gap(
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
    ):
        """
        Get the output gap of a variety of countries from the OECD Economic Outlook: how far actual GDP lies above or
        below its potential, as a percentage of potential GDP.

        The output gap is how far actual GDP lies above or below its potential, as a share of potential GDP. Potential
        GDP is the level of output an economy can sustain over the long term without generating excess inflationary or
        disinflationary pressure, based on the full, non-inflationary use of its productive resources (labour, capital
        and technology).

        The formula is as follows, with both GDP measures in real terms:

        - Output Gap = (Actual GDP - Potential GDP) / Potential GDP

        A positive output gap means the economy is running above its long-run potential (a "boom", typically with rising
        inflationary pressure), a negative one that it is running below potential ("slack", typically with rising
        unemployment and disinflationary pressure). The output gap therefore complements indicators such as the inflation
        rate and the unemployment rate as a measure of where an economy sits within the business cycle.

        The OECD estimates it in its Economic Outlook, a set of annual projections and estimates, so it is yearly only.
        The gap is a decimal fraction of potential GDP (-0.0422) where the OECD publishes a percentage (-4.2231), like
        every other rate and ratio of the Economics class.

        Potential output cannot be observed, so the gap is an estimate, and the estimate for a given year is often
        revised substantially as later data comes in: the gap estimated at the time can differ by a percentage point or
        more from the one published years later. Treat recent values as provisional and compare the gap with other
        measures of slack, such as unemployment or capacity utilisation.

        For more information, see the following sources:

        - OECD, Output gaps: https://www.oecd.org/en/data/indicators/output-gaps.html
        - Orphanides, A. and van Norden, S. (2002). "The Unreliability of Output-Gap Estimates in Real Time." The Review
          of Economics and Statistics, 84(4), 569-583.

        Also known as: business cycle gap, GDP gap.

        Data source:
        - OECD, Economic Outlook, output gap of the total economy (DSD_EO@DF_EO, GAP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_EO%40DF_EO&df[ag]=OECD.ECO.MAD

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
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
            pd.DataFrame: A DataFrame containing the Output Gap as a decimal fraction of
            potential GDP.

        Notes:
        - The output gap is the OECD's own estimate (the source's figure, divided by 100 here). Multiply by 100 to
          recover the published figure. A small gap loses resolution at the default rounding of 4 decimals, so round
          to more decimals when the sub-basis-point detail matters.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date='2022-01-01')

        economics.get_output_gap(countries=['United States', 'Germany', 'Japan'])
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |
        |:-----|----------------:|----------:|--------:|
        | 2018 |          0.0002 |    0.019  |  0.0194 |
        | 2019 |          0.0015 |    0.0201 |  0.0072 |
        | 2020 |         -0.0422 |   -0.0315 | -0.0422 |
        | 2021 |         -0.0073 |   -0.0005 | -0.0137 |
        | 2022 |         -0.0066 |    0.0108 | -0.0049 |
        """
        output_gap = oecd_model.get_output_gap(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=output_gap,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Output Gap",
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
    def get_total_consumption(
        self,
        countries: list[str] | str | None = None,
        inflation_adjusted: bool = False,
        component: str = "total",
        usd: bool = False,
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
        Get the total consumption of a variety of countries from the Global Macro Database (GMDB): what households,
        the non-profit institutions serving them and the government spend on goods and services.

        Total consumption is what households, the non-profit institutions serving them and the government spend on goods
        and services. It is the largest component of demand in most economies, so it answers how much of the economy's
        output is used up now rather than invested or sold abroad.

        The System of National Accounts 2008 calls it final consumption expenditure. The household part covers the goods
        and services households buy, including the rent that owner-occupiers are deemed to pay themselves (imputed rent).
        The government part is the value of the services the government provides, such as education, health care, defence
        and public administration, measured at what they cost to produce (mostly wages and purchases), not the transfers
        it pays such as pensions and benefits. The household and the government part are also available on their own. The
        Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
        historical series and international compilations into one yearly panel per country, preferring modern official
        sources, and splices the sources by matching their growth rates rather than pasting their levels. It publishes
        consumption yearly, in millions of national currency or, as the GMDB converts it, in millions of US dollars.
        Adjusted for inflation, the level is in 2015 prices: the nominal level divided by the GDP deflator. There is no
        inflation-adjusted series in US dollars.

        Household consumption moves with income, wealth, confidence and interest rates and is steadier than investment,
        while government consumption follows budget decisions and often grows while household spending weakens. Growth in
        the inflation-adjusted series shows how much more is consumed; nominal growth adds inflation. Consumption compares
        best with its own history and with the size of the economy (the total consumption to GDP ratio).

        The inflation adjustment uses the GDP deflator, the price of everything produced in the country, rather than the
        price of what is consumed, which includes imports: when energy or other import prices rise, real consumption here
        is overstated against a consumption deflator such as the one national statistics offices use. How health and
        education are financed decides whether their cost shows up as household or government consumption, so the split
        differs across countries with public and private systems while the total compares better. Imputed rent adds a
        large estimated item that no one pays in cash, and the household figures are revised as more complete data arrive.

        Close relatives are the total consumption to GDP ratio, the household savings rate, the real personal income, the
        consumer confidence index, the retail sales and the GDP deflator.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: final consumption expenditure, household consumption, private
        consumption, government consumption.

        Data source:
        - Global Macro Database, Total, household and government consumption, GDP deflator (cons, hcons, gcons, cons_USD,
          deflator):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            inflation_adjusted (bool, optional): Whether to return the inflation adjusted data. Defaults to False.
            component (str, optional): The part of final consumption expenditure. Options are: "total" (all
                final consumption expenditure), "household" (households and the non-profit institutions serving
                them), "government" (the government). Defaults to "total".
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency. Cannot be combined with inflation_adjusted. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Total Consumption

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date="2025-12-31")

        total_consumption = economics.get_total_consumption()

        total_consumption.loc[:, ['Netherlands', 'France', 'Poland']]
        ```

        Which returns:

        |      |   Netherlands |      France |      Poland |
        |:-----|--------------:|------------:|------------:|
        | 2018 |        543044 | 1.84623e+06 | 1.64263e+06 |
        | 2019 |        566526 | 1.88924e+06 | 1.75019e+06 |
        | 2020 |        558421 | 1.82884e+06 | 1.78274e+06 |
        | 2021 |        606447 | 1.94983e+06 | 1.99473e+06 |
        | 2022 |        679151 | 2.08811e+06 | 2.36421e+06 |
        | 2023 |        734728 | 2.22836e+06 | 2.61398e+06 |
        | 2024 |        776762 | 2.30127e+06 | 2.85179e+06 |
        | 2025 |        813178 | 2.33891e+06 | 3.08623e+06 |
        """
        variable = self._consumption_variable(component)

        if inflation_adjusted and usd:
            raise InvalidArgumentError(
                "The Global Macro Database has no consumption in constant US dollars, so "
                "inflation_adjusted and usd cannot be combined."
            )

        if inflation_adjusted:
            total_consumption = (
                gmdb_model.get_real_total_consumption(
                    gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
                )
                if variable == "cons"
                else (
                    self._get_gmdb_series(variable, gmdb_forecasts=gmdb_forecasts)
                    / self._get_gmdb_series("deflator", gmdb_forecasts=gmdb_forecasts)
                    * 100
                ).dropna(how="all", axis="columns")
            )
        else:
            total_consumption = self._get_gmdb_series(
                f"{variable}_USD" if usd else variable, gmdb_forecasts=gmdb_forecasts
            )

        return finalize_dataset(
            dataset=total_consumption,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Total Consumption",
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
        )

    @handle_errors
    def get_total_consumption_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        component: str = "total",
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
        Get the total consumption to GDP ratio of a variety of countries from the Global Macro Database (GMDB): the
        share of the economy that is consumed.

        The total consumption to GDP ratio is the share of the economy that is consumed: what households, the non-profit
        institutions serving them and the government spend on goods and services, against nominal GDP. The household and
        the government part are also available on their own. It answers how much of what an economy produces is used up
        now rather than invested or sold abroad.

        The formula for the total consumption to GDP ratio is as follows:

        - Consumption to GDP Ratio = Final Consumption Expenditure / Nominal GDP

        Where final consumption expenditure is household consumption (including the rent owner-occupiers are deemed to pay
        themselves) plus the consumption of non-profit institutions serving households and of the government (the cost of
        the services it provides, not the transfers it pays), and nominal GDP is the value of the economy's output at
        current prices, both as the System of National Accounts 2008 defines them. The Global Macro Database (GMDB) of
        Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. The GMDB publishes the ratio yearly in percent; it
        is returned as a decimal fraction (0.8100 for 81.00% of GDP).

        Since GDP is consumption plus investment plus net exports, a high consumption share means a low share of
        investment, a trade deficit or both, and a low share the opposite: economies that save and invest much of their
        output, or run large trade surpluses, show low consumption shares. A rising ratio shows that spending grows faster
        than output, often financed by lower saving or by borrowing. The ratio compares best with the country's own
        history and with economies at a similar income level.

        The split between household and government consumption depends on how health care and education are financed:
        where the government pays, their cost counts as government consumption, where households pay, as household
        consumption. For cross-country comparisons of the household share, the System of National Accounts 2008 offers
        actual individual consumption, which adds the services the government provides to individuals; this series does
        not. Both terms are nominal, so a rise in consumer prices relative to the prices of investment and exports raises
        the ratio without any change in volumes, and imputed rent adds a large estimated item to the numerator.

        Close relatives are the total consumption, the investment to GDP ratio, the exports to GDP ratio, the household
        savings rate and the government expenditure to GDP ratio.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: consumption share of GDP.

        Data source:
        - Global Macro Database, Total, household and government consumption to GDP (cons_GDP, hcons_GDP, gcons_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            component (str, optional): The part of final consumption expenditure. Options are: "total" (all
                final consumption expenditure), "household" (households and the non-profit institutions serving
                them), "government" (the government). Defaults to "total".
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
            pd.DataFrame: A DataFrame containing the Total Consumption to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The
          consumption is the total, household or government part selected (the total by default).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date="2025-12-31")

        total_consumption_to_gdp_ratio = economics.get_total_consumption_to_gdp_ratio()

        total_consumption_to_gdp_ratio.loc[:, ['Netherlands', 'France', 'Poland']]
        ```

        Which returns:

        |      |   Netherlands |   France |   Poland |
        |:-----|--------------:|---------:|---------:|
        | 2018 |        0.6896 |   0.7833 |   0.7655 |
        | 2019 |        0.6828 |   0.7757 |   0.7572 |
        | 2020 |        0.6838 |   0.7892 |   0.755  |
        | 2021 |        0.6805 |   0.7784 |   0.7496 |
        | 2022 |        0.6836 |   0.7871 |   0.7637 |
        | 2023 |        0.6997 |   0.7873 |   0.7662 |
        | 2024 |        0.6927 |   0.7878 |   0.7793 |
        | 2025 |        0.6895 |   0.7838 |   0.7901 |
        """

        total_consumption_to_gdp_ratio = self._get_gmdb_series(
            f"{self._consumption_variable(component)}_GDP",
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=total_consumption_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Total Consumption to GDP Ratio",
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
    def get_investment(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the investment of a variety of countries from the Global Macro Database (GMDB): gross capital formation,
        what is spent on fixed assets plus the change in inventories.

        Investment, or gross capital formation, is what an economy spends on fixed assets plus the change in its
        inventories. It answers how much of today's output is set aside to produce more in the future, and it is the part
        of demand that swings most with business expectations and interest rates.

        The System of National Accounts 2008 defines gross capital formation as gross fixed capital formation (machinery,
        equipment, buildings, dwellings and intellectual property products such as software and research and development),
        plus changes in inventories, plus net acquisitions of valuables such as precious metals and works of art. It
        covers businesses, governments and households, whose purchases of new dwellings count as investment. The Global
        Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical
        series and international compilations into one yearly panel per country, preferring modern official sources, and
        splices the sources by matching their growth rates rather than pasting their levels. It publishes investment
        yearly and nominal, in millions of national currency or, as the GMDB converts them, in millions of US dollars.

        Rising investment adds to demand now and to productive capacity later, and falling investment is often the first
        sign of a downturn in spending, as firms delay projects and households delay buying homes. Investment compares
        best with its own history, in growth rates, and with the size of the economy (the investment to GDP ratio). Its
        fixed part shows the decisions to build and equip; the inventory part moves with how quickly goods sell, so in a
        sudden slowdown inventories pile up and briefly support investment before they are run down.

        The series is gross: it includes the replacement of capital that wears out, so a country can show sizeable
        investment while its capital stock barely grows. It is nominal, so its growth mixes volumes with the prices of
        capital goods, which can fall when equipment becomes cheaper even as more of it is bought. The System of National
        Accounts 2008 counts research and development as investment, where earlier standards treated it as an expense,
        which raised measured investment and GDP from the year a country adopted it. Inventory changes are estimated from
        incomplete data and revised. Purchases of land and of existing buildings are not investment, since nothing new is
        produced.

        Close relatives are the fixed investment, the investment to GDP ratio, the fixed investment to GDP ratio, the
        total consumption, the GDP, the housing starts and the capacity utilization.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: total investment, capital formation.

        Data source:
        - Global Macro Database, Investment (inv, inv_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Investment

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2014-01-01', end_date="2025-12-31")

        investment = economics.get_investment()

        investment.loc[:, ['United States', 'Portugal', 'China']]
        ```

        Which returns:

        |      |   United States |   Portugal |       China |
        |:-----|----------------:|-----------:|------------:|
        | 2014 |     3.68031e+06 |    26574.5 | 2.97145e+07 |
        | 2015 |     3.91791e+06 |    28591.6 | 3.00218e+07 |
        | 2016 |     3.92796e+06 |    29873.8 | 3.20756e+07 |
        | 2017 |     4.14909e+06 |    34109.1 | 3.60559e+07 |
        | 2018 |     4.45542e+06 |    37975.2 | 4.05422e+07 |
        | 2019 |     4.66767e+06 |    40256   | 4.29201e+07 |
        | 2020 |     4.58237e+06 |    39037.7 | 4.40568e+07 |
        | 2021 |     5.07881e+06 |    45322.5 | 5.01014e+07 |
        | 2022 |     5.739e+06   |    52142.2 | 5.22678e+07 |
        | 2023 |     5.99898e+06 |    55414.9 | 5.3233e+07  |
        | 2024 |     6.30862e+06 |    58942.6 | 5.47878e+07 |
        | 2025 |     6.56842e+06 |    64530.2 | 5.47964e+07 |
        """

        investment = self._get_gmdb_series(
            "inv_USD" if usd else "inv", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=investment,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Investment",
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
        )

    @handle_errors
    def get_investment_to_gdp_ratio(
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
        Get the investment to GDP ratio of a variety of countries from the Global Macro Database (GMDB): the share of
        the economy that is invested in fixed assets and inventories.

        The investment to GDP ratio is the share of the economy that is invested in fixed assets and inventories: gross
        capital formation against nominal Gross Domestic Product. It answers how much of what an economy produces it sets
        aside to raise future output, rather than consuming it now or selling it abroad.

        The formula for the investment to GDP ratio is as follows:

        - Investment to GDP Ratio = Gross Capital Formation / Nominal GDP
        - Gross Capital Formation = Gross Fixed Capital Formation + Change in Inventories

        Where gross fixed capital formation is the spending on new machinery, equipment, buildings, dwellings and
        intellectual property products, the change in inventories the goods produced but not yet sold or used, and nominal
        GDP the value of the economy's output at current prices, all as the System of National Accounts 2008 defines them
        (which also counts the usually small net acquisitions of valuables). The Global Macro Database (GMDB) of Müller,
        Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. The GMDB publishes the ratio yearly in percent; it
        is returned as a decimal fraction (0.2248 for 22.48% of GDP).

        A higher ratio means an economy that devotes more of its output to building capital, which raises its future
        productive capacity if the investment is well chosen. Investment must be financed by domestic saving or by
        borrowing from abroad, so the ratio minus the national saving rate equals the current account deficit; Feldstein
        and Horioka (1980) find that across countries, investment rates move closely with domestic saving rates. The ratio
        compares best with the country's own history and with countries at a similar stage of development, since
        fast-growing economies building their capital stock invest a larger share than mature ones.

        A high ratio is not necessarily a good one: investment financed by credit can go into housing or projects that
        later prove unprofitable, and the ratio says nothing about the returns on the capital. The inventory part swings
        with the cycle and can lift the ratio in a downturn as unsold goods pile up. Both terms are nominal, so a fall in
        the prices of capital goods relative to other prices lowers the ratio without fewer machines being bought.
        Counting research and development as investment, as the System of National Accounts 2008 does, raised the ratio
        from the year each country adopted it.

        Close relatives are the investment, the fixed investment to GDP ratio, the total consumption to GDP ratio, the
        current account balance to GDP ratio and the household savings rate.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Feldstein, M. and Horioka, C. (1980). "Domestic Saving and International Capital Flows." The Economic Journal,
          90(358), 314-329.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: investment share of GDP, gross capital formation to GDP.

        Data source:
        - Global Macro Database, Investment to GDP (inv_GDP):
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
            pd.DataFrame: A DataFrame containing the Investment to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2019-01-01', end_date="2025-12-31")

        investment_to_gdp_ratio = economics.get_investment_to_gdp_ratio()

        investment_to_gdp_ratio.loc[:, ['Australia', 'Japan', 'Turkey']]
        ```

        Which returns:

        |      |   Australia |   Japan |   Turkey |
        |:-----|------------:|--------:|---------:|
        | 2019 |      0.2265 |  0.2732 |   0.2751 |
        | 2020 |      0.2246 |  0.2689 |   0.3415 |
        | 2021 |      0.2333 |  0.2733 |   0.3438 |
        | 2022 |      0.2392 |  0.2831 |   0.386  |
        | 2023 |      0.2389 |  0.2778 |   0.3459 |
        | 2024 |      0.2453 |  0.2766 |   0.3073 |
        | 2025 |      0.2455 |  0.2778 |   0.3167 |
        """

        investment_to_gdp_ratio = gmdb_model.get_investment_to_gdp_ratio(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=investment_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Investment to GDP Ratio",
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
    def get_fixed_investment(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the fixed investment of a variety of countries from the Global Macro Database (GMDB): gross fixed capital
        formation, what is spent on machinery, equipment, buildings and dwellings.

        Fixed investment, or gross fixed capital formation, is what an economy spends on new machinery, equipment,
        buildings, dwellings and intellectual property products. It answers how much an economy builds and equips to raise
        its future output, without the inventory swings that total investment carries.

        The System of National Accounts 2008 defines gross fixed capital formation as the acquisitions less disposals of
        produced fixed assets: assets used in production for more than a year, such as dwellings, other buildings and
        structures, machinery and equipment, weapons systems, cultivated biological resources such as orchards and
        intellectual property products such as software, databases and research and development. It covers businesses,
        governments and households, whose purchases of new dwellings count. The Global Macro Database (GMDB) of Müller,
        Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. It publishes fixed investment yearly and nominal, in
        millions of national currency or, as the GMDB converts them, in millions of US dollars.

        Fixed investment follows the business cycle more strongly than consumption: firms invest when they expect demand
        to grow and financing to be affordable, and households buy new homes when incomes rise and mortgage rates fall. A
        rise therefore points to confidence in future demand and to capacity that will raise output later; a fall to
        delayed projects and a weaker outlook. It compares best with its own history, in growth rates, and with the size
        of the economy (the fixed investment to GDP ratio).

        The series is gross, so it includes the replacement of capital that wears out and can stay high while the capital
        stock barely grows. It is nominal, so its growth mixes volumes with the prices of capital goods, and cheaper
        computers lower it even when more are bought. The System of National Accounts 2008 counts research and development
        as fixed investment where earlier standards treated it as an expense, a break in long histories. Purchases of land
        and of existing buildings, and households' cars and appliances (which count as consumption), are not fixed
        investment. One large project, such as an aircraft purchase or a multinational moving its intellectual property,
        can move the figure of a small economy.

        Close relatives are the investment, the fixed investment to GDP ratio, the investment to GDP ratio, the housing
        starts, the capacity utilization and the GDP.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: gross fixed capital formation, capital investment.

        Data source:
        - Global Macro Database, Gross fixed capital formation (finv, finv_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Fixed Investment

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date="2025-12-31")

        fixed_investment = economics.get_fixed_investment()

        fixed_investment.loc[:, ['United Kingdom', 'Germany', 'France']]
        ```

        Which returns:

        |      |   United Kingdom |   Germany |   France |
        |:-----|-----------------:|----------:|---------:|
        | 2020 |           387159 |    733569 |   519445 |
        | 2021 |           430541 |    775371 |   587672 |
        | 2022 |           490449 |    858069 |   622842 |
        | 2023 |           520091 |    894583 |   647114 |
        | 2024 |           539666 |    887571 |   645687 |
        | 2025 |           573803 |    911184 |   658386 |
        """

        fixed_investment = self._get_gmdb_series(
            "finv_USD" if usd else "finv", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=fixed_investment,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Fixed Investment",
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
        )

    @handle_errors
    def get_fixed_investment_to_gdp_ratio(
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
        Get the fixed investment to GDP ratio of a variety of countries from the Global Macro Database (GMDB): the
        share of the economy that is invested in fixed assets.

        The fixed investment to GDP ratio is the share of the economy that is invested in fixed assets: gross fixed
        capital formation against nominal Gross Domestic Product. It answers how much of its output an economy spends on
        new machinery, buildings, dwellings and intellectual property, without the inventory swings of the broader
        investment to GDP ratio.

        The formula for the fixed investment to GDP ratio is as follows:

        - Fixed Investment to GDP Ratio = Gross Fixed Capital Formation / Nominal GDP

        Where gross fixed capital formation is the acquisitions less disposals of produced assets used in production for
        more than a year, by businesses, governments and households, and nominal GDP is the value of the economy's output
        at current prices, both as the System of National Accounts 2008 defines them. The Global Macro Database (GMDB) of
        Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. The GMDB publishes the ratio yearly in percent; it
        is returned as a decimal fraction (0.2179 for 21.79% of GDP).

        A higher ratio means more of the economy goes into building future capacity. The ratio falls in downturns, as
        firms delay projects and households postpone buying homes, and rises in booms; a fast-growing economy that is
        building up its capital stock invests a larger share of its output than a mature one. It compares best with the
        country's own history and with economies at a similar stage of development. Splitting it by who invests matters:
        housing, business equipment and public infrastructure raise future output in different ways, and the ratio adds
        them together.

        The ratio counts gross investment, including the replacement of worn-out capital, so a high ratio can go with a
        capital stock that barely grows when depreciation is high. Both terms are nominal, and the falling relative price
        of equipment such as computers lowers the ratio even when the volume of investment holds up. Counting research and
        development as fixed investment under the System of National Accounts 2008 raised the ratio from the year each
        country adopted it. In small economies the relocation of intellectual property by multinationals, or one large
        purchase of aircraft, can move the ratio by several points in a year.

        Close relatives are the fixed investment, the investment to GDP ratio, the total consumption to GDP ratio, the
        housing starts and the capacity utilization.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: investment to GDP ratio.

        Data source:
        - Global Macro Database, Gross fixed capital formation to GDP (finv_GDP):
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
            pd.DataFrame: A DataFrame containing the Fixed Investment to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2016-01-01', end_date="2025-12-31")

        fixed_investment_to_gdp_ratio = economics.get_fixed_investment_to_gdp_ratio()

        fixed_investment_to_gdp_ratio.loc[:, ['Austria', 'Germany', 'Switzerland']]
        ```

        Which returns:

        |      |   Austria |   Germany |   Switzerland |
        |:-----|----------:|----------:|--------------:|
        | 2016 |    0.2332 |    0.2    |        0.2674 |
        | 2017 |    0.2385 |    0.2016 |        0.2751 |
        | 2018 |    0.2431 |    0.2086 |        0.2698 |
        | 2019 |    0.2508 |    0.2121 |        0.2699 |
        | 2020 |    0.2513 |    0.213  |        0.2763 |
        | 2021 |    0.2586 |    0.2111 |        0.268  |
        | 2022 |    0.2521 |    0.2154 |        0.2627 |
        | 2023 |    0.2469 |    0.2119 |        0.2689 |
        | 2024 |    0.2355 |    0.2049 |        0.2643 |
        | 2025 |    0.2353 |    0.2035 |        0.2599 |
        """

        fixed_investment_to_gdp_ratio = gmdb_model.get_fixed_investment_to_gdp_ratio(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=fixed_investment_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Fixed Investment to GDP Ratio",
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
    def get_exports(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the exports of a variety of countries from the Global Macro Database (GMDB): the goods and services a
        country sells to other countries.

        Exports are the goods and services that residents of a country sell to non-residents. They show how much of what
        an economy produces finds its buyers abroad, and with that how exposed it is to foreign demand, the exchange rate
        and trade policy.

        The System of National Accounts 2008 and the IMF's balance of payments manual (BPM6) define exports the same way:
        goods count when their ownership passes from a resident to a non-resident, valued free on board at the border of
        the exporting country, and services cover transport, travel (what foreign visitors spend in the country),
        financial and business services and charges for the use of intellectual property. The Global Macro Database (GMDB)
        of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. It publishes exports yearly and nominal, in millions
        of national currency or, as the GMDB converts them, in millions of US dollars; there is no inflation-adjusted
        series.

        Exports grow with foreign demand, with the price competitiveness of the country and with a weaker currency.
        Because the series is nominal, its growth mixes volumes with prices: a depreciation raises exports in national
        currency even when not one more unit is shipped, and the exports of a commodity producer rise and fall with
        commodity prices. In US dollars the levels compare across countries, but a strong dollar then shrinks the exports
        of every other country at once. A country's exports compare best with its own history, with the size of its
        economy (the exports to GDP ratio) and with what it buys abroad (the imports and the trade balance).

        Exports are gross values: they include the imported parts and materials the goods are made from. A country that
        assembles imported components, or that ships goods onwards through its ports, records exports far above the value
        it adds itself, and its exports can exceed its GDP. BPM6 records goods sent abroad for processing only when their
        ownership changes, where the previous manual counted them as they crossed the border, so long histories can join
        two definitions. Customs statistics count goods as they cross the border and differ from these national accounts
        figures, and recent years are revised as the balance of payments is revised.

        Close relatives are the imports, the trade balance, the exports to GDP ratio, the current account balance, the
        real effective exchange rate, the export price index and the terms of trade.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: exports, trade exports.

        Data source:
        - Global Macro Database, Exports (exports, exports_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Exports

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='1980-01-01', end_date='1990-01-01')

        economics.get_exports(countries=['Netherlands', 'Germany', 'China'])
        ```

        Which returns:

        |      |   Netherlands |   Germany |    China |
        |:-----|--------------:|----------:|---------:|
        | 1980 |       89051.5 |    165542 |  31845.8 |
        | 1981 |      102962   |    187458 |  43100   |
        | 1982 |      106300   |    202401 |  48143   |
        | 1983 |      109580   |    205497 |  48825.2 |
        | 1984 |      124092   |    230732 |  64861.4 |
        | 1985 |      132292   |    254587 |  85285.2 |
        | 1986 |      114407   |    248907 | 101831   |
        | 1987 |      112478   |    248372 | 142745   |
        | 1988 |      122726   |    267089 | 188203   |
        | 1989 |      138150   |    301859 | 174600   |
        | 1990 |      144534   |    336413 | 264527   |
        """

        exports = self._get_gmdb_series(
            "exports_USD" if usd else "exports", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=exports,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Exports",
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
        )

    @handle_errors
    def get_exports_to_gdp_ratio(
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
        Get the exports to GDP ratio of a variety of countries from the Global Macro Database (GMDB): how much of an
        economy's output is sold abroad.

        The exports to GDP ratio shows how much of an economy's output is sold abroad: its exports of goods and services
        against its nominal Gross Domestic Product. It answers how dependent a country is on foreign demand and how
        strongly a slowdown among its trading partners, or a change in tariffs, reaches it.

        The formula for the exports to GDP ratio is as follows:

        - Exports to GDP Ratio = Exports of Goods and Services / Nominal GDP

        Where the exports follow the System of National Accounts 2008 and the IMF's balance of payments manual (BPM6),
        goods counted when their ownership passes to a non-resident and valued free on board, and nominal GDP is the value
        of the economy's output at current prices. The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025)
        joins national statistics, reconstructed historical series and international compilations into one yearly panel
        per country, preferring modern official sources, and splices the sources by matching their growth rates rather
        than pasting their levels. The GMDB publishes the ratio yearly in percent; it is returned as a decimal fraction
        (0.1016 for 10.16% of GDP).

        A higher ratio means a more open, more export-dependent economy. Small economies trade more of their output than
        large ones, since their domestic markets cover fewer of the goods they need and make, so the ratio compares best
        with the country's own history and with economies of a similar size. A rising ratio shows that exports grow faster
        than the economy as a whole, from foreign demand, a weaker currency or higher prices of what the country sells.
        Added to the imports to GDP ratio it gives the trade openness of a country.

        The numerator is a gross value and the denominator a value added, so the ratio is not the share of GDP that
        exports generate: exports include the imported inputs they are made of, and a trading hub that re-exports goods or
        assembles imported parts can show a ratio above one. Both terms are nominal, which removes the general price level
        but not relative prices, so a commodity boom raises the ratio of a commodity exporter without any change in
        volumes. BPM6 changed how goods for processing are recorded, which can break long histories.

        Close relatives are the exports, the imports to GDP ratio, the trade balance, the current account balance to GDP
        ratio and the real effective exchange rate.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: exports to GDP ratio, trade openness.

        Data source:
        - Global Macro Database, Exports to GDP (exports_GDP):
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
            pd.DataFrame: A DataFrame containing the Exports to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_exports_to_gdp_ratio(countries=['United States', 'Canada', 'Russia'])
        ```

        Which returns:

        |      |   United States |   Canada |   Russia |
        |:-----|----------------:|---------:|---------:|
        | 2015 |          0.1241 |   0.3185 |   0.287  |
        | 2016 |          0.1189 |   0.315  |   0.2585 |
        | 2017 |          0.1218 |   0.3145 |   0.2609 |
        | 2018 |          0.1229 |   0.3233 |   0.3079 |
        | 2019 |          0.1179 |   0.3235 |   0.2843 |
        | 2020 |          0.1012 |   0.2947 |   0.2552 |
        | 2021 |          0.1083 |   0.3118 |   0.3    |
        | 2022 |          0.1165 |   0.3372 |   0.2771 |
        | 2023 |          0.1105 |   0.3334 |   0.2277 |
        | 2024 |          0.1097 |   0.3247 |   0.2179 |
        | 2025 |          0.1079 |   0.3133 |   0.1815 |
        """

        exports_to_gdp_ratio = gmdb_model.get_exports_to_gdp_ratio(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=exports_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Exports to GDP Ratio",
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
    def get_imports(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the imports of a variety of countries from the Global Macro Database (GMDB): the goods and services a
        country buys from other countries.

        Imports are the goods and services that residents of a country buy from non-residents. They show how much of what
        an economy spends goes to producers abroad, and with that how strongly domestic demand and the exchange rate feed
        through to other countries.

        The System of National Accounts 2008 and the IMF's balance of payments manual (BPM6) define imports the same way
        as exports, from the buyer's side: goods count when their ownership passes from a non-resident to a resident,
        valued free on board at the border of the exporting country, and services cover transport, travel (what residents
        spend abroad), financial and business services and charges for the use of intellectual property. The Global Macro
        Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series
        and international compilations into one yearly panel per country, preferring modern official sources, and splices
        the sources by matching their growth rates rather than pasting their levels. It publishes imports yearly and
        nominal, in millions of national currency or, as the GMDB converts them, in millions of US dollars; there is no
        inflation-adjusted series.

        In the expenditure identity of GDP, imports are subtracted, since consumption, investment and exports all contain
        goods made abroad. Imports therefore rise with domestic spending and fall when it contracts, so they follow the
        country's own cycle more than the cycle abroad. A weaker currency makes imports dearer in national currency, which
        can raise their value at first even as the quantities fall, and a rise in oil or other commodity prices does the
        same for importers of those goods. A country's imports compare best with its own history, with the size of its
        economy (the imports to GDP ratio) and with its exports (the trade balance).

        Imports are gross values, so an economy that processes imported parts into exports records high imports and high
        exports at the same time, and both can exceed its GDP. Customs statistics usually value imported goods including
        the cost of insurance and freight to the border, where the national accounts value them free on board, so the two
        sources differ for the same country and year. BPM6 records goods received for processing only when their ownership
        changes, where the previous manual counted them as they crossed the border, which can break long histories, and
        recent years are revised with the balance of payments.

        Close relatives are the exports, the trade balance, the imports to GDP ratio, the current account balance, the
        import price index, the terms of trade and the real effective exchange rate.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: imports, trade imports.

        Data source:
        - Global Macro Database, Imports (imports, imports_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Imports

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2010-01-01', end_date="2025-12-31")

        economics.get_imports(countries=['United States', 'Canada', 'Mexico'])
        ```

        Which returns:

        |      |   United States |           Canada |      Mexico |
        |:-----|----------------:|-----------------:|------------:|
        | 2010 |     2.38956e+06 | 517153           | 4.22154e+06 |
        | 2011 |     2.69548e+06 | 564513           | 4.8355e+06  |
        | 2012 |     2.76932e+06 | 589137           | 5.41225e+06 |
        | 2013 |     2.76638e+06 | 606801           | 5.41757e+06 |
        | 2014 |     2.88744e+06 | 651176           | 5.92175e+06 |
        | 2015 |     2.79494e+06 | 683019           | 6.96894e+06 |
        | 2016 |     2.73883e+06 | 685868           | 8.05624e+06 |
        | 2017 |     2.93159e+06 | 720254           | 8.88029e+06 |
        | 2018 |     3.13117e+06 | 766265           | 9.93588e+06 |
        | 2019 |     3.11668e+06 | 782419           | 9.78484e+06 |
        | 2020 |     2.78239e+06 | 703532           | 9.07008e+06 |
        | 2021 |     3.41793e+06 | 787922           | 1.13375e+07 |
        | 2022 |     3.97432e+06 | 951814           | 1.35378e+07 |
        | 2023 |     3.85986e+06 | 985422           | 1.19891e+07 |
        | 2024 |     4.11383e+06 |      1.01502e+06 | 1.27547e+07 |
        | 2025 |     4.24615e+06 |      1.04369e+06 | 1.41931e+07 |

        """

        imports = self._get_gmdb_series(
            "imports_USD" if usd else "imports", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=imports,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Imports",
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
        )

    @handle_errors
    def get_imports_to_gdp_ratio(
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
        Get the imports to GDP ratio of a variety of countries from the Global Macro Database (GMDB): how much a
        country buys from abroad against the size of its economy.

        The imports to GDP ratio shows how much a country buys from abroad against the size of its economy: its imports of
        goods and services against its nominal Gross Domestic Product. It answers how much of domestic demand is met by
        foreign producers, and so how strongly a change in import prices or tariffs reaches households and firms.

        The formula for the imports to GDP ratio is as follows:

        - Imports to GDP Ratio = Imports of Goods and Services / Nominal GDP

        Where the imports follow the System of National Accounts 2008 and the IMF's balance of payments manual (BPM6),
        goods counted when their ownership passes from a non-resident and valued free on board, and nominal GDP is the
        value of the economy's output at current prices. The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen
        (2025) joins national statistics, reconstructed historical series and international compilations into one yearly
        panel per country, preferring modern official sources, and splices the sources by matching their growth rates
        rather than pasting their levels. The GMDB publishes the ratio yearly in percent; it is returned as a decimal
        fraction (0.1213 for 12.13% of GDP).

        A higher ratio means an economy that relies more on goods and services from abroad. Small economies import more of
        what they use than large ones, since their domestic production covers a narrower range of goods, so the ratio
        compares best with the country's own history and with economies of a similar size. Imports follow domestic
        spending, so the ratio tends to rise in a boom and fall in a downturn, and a high ratio means a depreciation or a
        rise in commodity prices passes more quickly into domestic prices. Added to the exports to GDP ratio it gives the
        trade openness of a country.

        The numerator is a gross value and the denominator a value added, so an economy that imports parts to assemble
        them into exports shows a high ratio, possibly above one, without its own demand depending on foreign goods. Both
        terms are nominal, so higher oil or food prices raise the ratio of an importer of those goods without any change
        in volumes. Customs statistics value imports including insurance and freight and give a slightly different ratio,
        and BPM6 changed how goods for processing are recorded, which can break long histories.

        Close relatives are the imports, the exports to GDP ratio, the trade balance, the current account balance to GDP
        ratio, the import price index and the terms of trade.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: imports to GDP ratio.

        Data source:
        - Global Macro Database, Imports to GDP (imports_GDP):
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
            pd.DataFrame: A DataFrame containing the Imports to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2010-01-01', end_date="2025-12-31")

        economics.get_imports_to_gdp_ratio(countries=['United States', 'Canada', 'Mexico'])
        ```

        Which returns:

        |      |   United States |   Canada |   Mexico |
        |:-----|----------------:|---------:|---------:|
        | 2010 |          0.1588 |   0.3104 |   0.3022 |
        | 2011 |          0.1728 |   0.3182 |   0.3167 |
        | 2012 |          0.1704 |   0.3224 |   0.3277 |
        | 2013 |          0.1639 |   0.319  |   0.3195 |
        | 2014 |          0.164  |   0.3264 |   0.3264 |
        | 2015 |          0.1528 |   0.3431 |   0.3623 |
        | 2016 |          0.1456 |   0.3386 |   0.3885 |
        | 2017 |          0.1495 |   0.3365 |   0.3939 |
        | 2018 |          0.1516 |   0.3427 |   0.411  |
        | 2019 |          0.1447 |   0.3382 |   0.3894 |
        | 2020 |          0.1302 |   0.3168 |   0.377  |
        | 2021 |          0.1441 |   0.3107 |   0.4247 |
        | 2022 |          0.1525 |   0.3323 |   0.4585 |
        | 2023 |          0.1388 |   0.3323 |   0.3762 |
        | 2024 |          0.1404 |   0.3265 |   0.3811 |
        | 2025 |          0.138  |   0.3218 |   0.4025 |
        """

        imports_to_gdp_ratio = gmdb_model.get_imports_to_gdp_ratio(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=imports_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Imports to GDP Ratio",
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
    def get_corporate_profits(
        self,
        period: str | None = None,
        share_of_income: bool = False,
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
        Get the US corporate profits of the national accounts: what all US corporations earn from current production,
        before and after tax, in billions of dollars or as a share of national income, the profit cycle.

        Corporate profits in the national accounts are what all US corporations earn from current production, before and
        after tax. The measure with inventory valuation and capital consumption adjustments is the national accounts'
        measure of profits from current production. The inventory valuation adjustment takes out the gains and losses
        from holding inventories at changing prices, and the capital consumption adjustment replaces the depreciation the
        tax code allows with depreciation at current cost over the assets' economic lives. Profits before tax leave both
        adjustments out, so they follow company accounts more closely.

        Profits as a share of gross domestic income, the profit share, show how much of the income earned in the economy
        goes to corporate profits.

        - U.S. Bureau of Economic Analysis. NIPA Handbook: Concepts and Methods of the U.S. National Income and
          Product Accounts, chapter 13, "Corporate Profits".

        The formula is as follows:

        - Corporate Profits = Profits Before Tax + Inventory Valuation Adjustment + Capital Consumption Adjustment
        - Profits After Tax = Corporate Profits - Taxes on Corporate Income
        - Profit Share = Profits / Gross Domestic Income

        The Bureau of Economic Analysis publishes the profits quarterly from 1947, seasonally adjusted at annual rates (a
        quarter's profits times four), in billions of dollars. Profits include those the rest of the world pays US
        corporations and exclude those US subsidiaries of foreign companies send abroad.

        Corporate profits are the national accounts' measure of what US corporations earn from current production, in
        billions of dollars at seasonally adjusted annual rates, so each quarter is comparable with the others. The
        profit share is profits divided by gross domestic income, so a rise in profits with a flat share means income
        grew with them, while a rising share means profits grew faster than the economy's income. The measure with the
        inventory and capital consumption adjustments is the one used in the national accounts, and the before tax
        figure without them follows company accounts more closely, so choose the one that fits the question.

        Profits after tax are the same profits less the taxes on corporate income, so the gap between the two measures
        is the tax on profits, and a change in the tax burden shows in that gap rather than in profits before tax.

        Also known as: corporate earnings, national accounts profits, profits with IVA and CCAdj, NIPA profits,
        profit share, profit margin of the economy.

        Data source:
        - U.S. Bureau of Economic Analysis, NIPA corporate profits and gross domestic income (A051RC, A053RC, A551RC,
          A261RC):
          https://www.bea.gov/data/income-saving/corporate-profits

        Args:
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to None, which is quarterly.
            share_of_income (bool, optional): Whether to return the profits as a share of gross domestic income
                instead of in billions of dollars. Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods.
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                full history from 1947, so any window fits. Defaults to None.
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
            pd.DataFrame: The Corporate Profits, Profits Before Tax and Profits After Tax, in billions of dollars at
            an annual rate or as decimals of gross domestic income, indexed by quarter or year.

        Notes:
        - The data is NIPA table 1.12, lines 13, 15 and 43, and table 1.10, line 1. A year is the average of its
          quarters, for complete years only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date='2026-09-30')

        economics.get_corporate_profits(share_of_income=True)
        ```

        Which returns:

        |        |   Corporate Profits |   Profits Before Tax |   Profits After Tax |
        |:-------|--------------------:|---------------------:|--------------------:|
        | 2025Q1 |              0.1286 |               0.1313 |              0.1085 |
        | 2025Q2 |              0.1272 |               0.1305 |              0.1071 |
        | 2025Q3 |              0.13   |               0.1361 |              0.1092 |
        | 2025Q4 |              0.1348 |               0.1412 |              0.1133 |
        | 2026Q1 |              0.1349 |               0.1458 |              0.1123 |
        | 2026Q2 |              0.1439 |               0.1562 |              0.1185 |
        | 2026Q3 |              0.1479 |               0.1598 |              0.1212 |
        """
        check_period_type(period)
        period = validate_period(
            self._default_period(period, "quarterly"),
            ["quarterly", "yearly"],
            "corporate profits",
        )

        profits = bea_model.get_corporate_profits()

        if period == "yearly":
            quarters = profits.groupby(profits.index.asfreq("Y"))
            profits = quarters.mean().where(quarters.count() == 4)  # noqa: PLR2004

        income = profits.pop("Gross Domestic Income")
        if share_of_income:
            profits = profits.div(income, axis="index")

        return finalize_dataset(
            dataset=profits,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Corporate Profits",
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
    def get_trade_balance(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the trade balance of a variety of countries from the Global Macro Database (GMDB): the exports of goods
        and services minus the imports, a surplus when positive and a deficit when negative.

        The trade balance is a country's exports of goods and services minus its imports. It shows whether a country sells
        more to the rest of the world than it buys from it, a trade surplus when positive, or buys more than it sells, a
        trade deficit when negative.

        The formula for the trade balance is as follows:

        - Trade Balance = Exports of Goods and Services - Imports of Goods and Services

        Where both come from the Global Macro Database (GMDB) and follow the System of National Accounts 2008 and the
        IMF's balance of payments manual (BPM6): goods count when their ownership changes between a resident and a
        non-resident, valued free on board, and services include transport, travel and business services. The Global Macro
        Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series
        and international compilations into one yearly panel per country, preferring modern official sources, and splices
        the sources by matching their growth rates rather than pasting their levels. The balance is yearly and nominal, in
        millions of national currency or, with both converted by the GMDB, in millions of US dollars.

        The trade balance is the net exports term of GDP, so a widening surplus adds to growth and a widening deficit
        subtracts from it. A deficit means domestic spending exceeds domestic output, financed by borrowing from abroad or
        by selling assets to foreigners; a surplus means the country lends the difference abroad. Neither is good or bad
        in itself: a deficit can finance an investment boom or a consumption boom, and a surplus can reflect strong
        competitiveness or weak domestic demand. The balance moves with the cycle (imports fall in a downturn), with the
        exchange rate and with commodity prices, and it compares best against the size of the economy, as the exports to
        GDP and imports to GDP ratios do.

        As a level in national currency the balance does not compare across countries, and a few large items can swing it,
        from the price of oil to one aircraft order. It leaves out the income a country earns on its foreign assets and
        the transfers it receives, which the current account balance adds, so a country with a trade deficit can still run
        a current account surplus. Customs statistics, which value imports including insurance and freight, give a
        different balance than these national accounts figures, and the GMDB splices sources that can change from one
        period to the next.

        Close relatives are the exports, the imports, the current account balance and its ratio to GDP, the real effective
        exchange rate and the terms of trade.

        For more information, see the following sources:

        - United Nations, European Commission, International Monetary Fund, OECD and World Bank (2009). System of National
          Accounts 2008: https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: net exports, balance of trade.

        Data source:
        - Global Macro Database, Exports and imports (exports, imports, exports_USD, imports_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Trade Balance

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date='2023-01-01')

        economics.get_trade_balance(countries=['United States', 'Germany', 'China'])
        ```

        Which returns:

        |      |   United States |   Germany |       China |
        |:-----|----------------:|----------:|------------:|
        | 2020 |         -618554 |    181408 | 2.57979e+06 |
        | 2021 |         -849233 |    185685 | 3.04482e+06 |
        | 2022 |         -937889 |     96043 | 3.97949e+06 |
        | 2023 |         -786495 |    167684 | 2.79265e+06 |
        """

        exports = self._get_gmdb_series(
            "exports_USD" if usd else "exports", gmdb_forecasts=gmdb_forecasts
        )
        imports = self._get_gmdb_series(
            "imports_USD" if usd else "imports", gmdb_forecasts=gmdb_forecasts
        )

        trade_balance = exports - imports

        return finalize_dataset(
            dataset=trade_balance,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Trade Balance",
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
    def get_current_account_balance(
        self,
        countries: list[str] | str | None = None,
        usd: bool = False,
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
        Get the current account balance of a variety of countries from the Global Macro Database (GMDB): the trade
        balance plus net income and transfers from abroad.

        The current account balance is the trade balance plus the net income and transfers a country receives from abroad.
        It answers whether a country as a whole spends less than it earns and lends the difference to the rest of the
        world (a surplus), or spends more and borrows from abroad (a deficit).

        The IMF's balance of payments manual (BPM6) defines it as the sum of three balances: goods and services (exports
        minus imports), primary income (the wages residents earn abroad and the interest, dividends and reinvested
        earnings on their foreign investments, minus what non-residents earn in the country) and secondary income (current
        transfers such as workers' remittances, development aid and contributions to international organisations). It
        equals national saving minus domestic investment, and, together with the small capital account, the country's net
        lending to the rest of the world, which the financial account mirrors. The Global Macro Database (GMDB) of Müller,
        Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series and international
        compilations into one yearly panel per country, preferring modern official sources, and splices the sources by
        matching their growth rates rather than pasting their levels. It publishes the balance yearly and nominal, in
        millions of national currency or, as the GMDB converts them, in millions of US dollars.

        A surplus adds to a country's net foreign assets and a deficit to its net foreign liabilities, so a run of
        deficits builds up external debt that has to be serviced and rolled over. Whether a deficit is a concern depends
        on what it finances: borrowing for productive investment can pay for itself, borrowing for consumption or a
        property boom leaves a country exposed when foreign lenders stop lending. The balance compares best with the size
        of the economy (the current account balance to GDP ratio) and with the country's own history.

        As a level in national currency it does not compare across countries. The primary income of countries that host
        the headquarters or subsidiaries of multinationals depends on where those firms book their profits, and the
        reinvested earnings of foreign-owned firms count as income paid abroad even though no money leaves the country.
        Measurement errors show up in the errors and omissions of the balance of payments, and the current accounts of all
        countries do not add up to zero as they should in principle. Recent years are revised.

        Close relatives are the current account balance to GDP ratio, the trade balance, the exports and imports, the net
        international investment position and the foreign exchange reserves.

        For more information, see the following sources:

        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: current account, trade balance, balance of payments.

        Data source:
        - Global Macro Database, Current account balance (CA, CA_USD):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            usd (bool, optional): Whether to return the values in millions of US dollars, converted by the Global Macro Database, instead of millions of national currency, which makes levels comparable across countries. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Current Account Balance

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_current_account_balance(countries=['France', 'Germany', 'Italy'])
        ```

        Which returns:

        |      |   France |   Germany |     Italy |
        |:-----|---------:|----------:|----------:|
        | 2015 |    -7158 |    252800 |  20667.3  |
        | 2016 |   -11787 |    285460 |  41949.2  |
        | 2017 |   -12529 |    272550 |  42551.2  |
        | 2018 |   -16441 |    296480 |  44465.2  |
        | 2019 |    14533 |    288300 |  56955.4  |
        | 2020 |   -47596 |    217260 |  62807    |
        | 2021 |     6941 |    256470 |  36974.5  |
        | 2022 |   -37663 |    164120 | -36550.2  |
        | 2023 |   -29398 |    233650 |   5323.05 |
        | 2024 |     2665 |    253790 |  24121.3  |
        | 2025 |    -9345 |    201850 |  25049.5  |
        """

        current_account_balance = self._get_gmdb_series(
            "CA_USD" if usd else "CA", gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=current_account_balance,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Current Account Balance",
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
        )

    @handle_errors
    def get_current_account_balance_to_gdp_ratio(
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
        Get the current account balance to GDP ratio of a variety of countries from the Global Macro Database (GMDB):
        the trade balance plus net income and transfers from abroad, as a share of the economy.

        The current account balance to GDP ratio is the trade balance plus the net income and transfers from abroad, as a
        share of the economy. It shows whether a country saves more than it invests (a surplus) or relies on foreign
        financing (a deficit), scaled so that countries of any size compare. A deficit leaves a country exposed when
        capital inflows stop. The European Union's macroeconomic imbalance procedure uses a three-year average between -4%
        and +6% of GDP as its threshold.

        The formula for the current account balance to GDP ratio is as follows:

        - Current Account Balance to GDP Ratio = (Exports - Imports of Goods and Services + Net Primary Income + Net
          Secondary Income) / Nominal GDP

        Where the exports and imports are those of goods and services, the net primary income the wages, interest,
        dividends and reinvested earnings received from abroad minus those paid abroad, the net secondary income the
        current transfers such as remittances and aid received minus those paid, all as the IMF's balance of payments
        manual (BPM6) defines them, and nominal GDP the value of the economy's output at current prices. The Global Macro
        Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed historical series
        and international compilations into one yearly panel per country, preferring modern official sources, and splices
        the sources by matching their growth rates rather than pasting their levels. The GMDB publishes the ratio yearly
        in percent; it is returned as a decimal fraction (-0.0211 for -2.11% of GDP).

        The ratio equals national saving minus domestic investment as a share of GDP, so a deficit can come from
        investment outrunning saving or from saving falling short. A deficit that finances productive investment differs
        from one that finances consumption or a housing boom, and deficits financed by short-term borrowing are the most
        fragile, since that borrowing can stop at once. Persistent large surpluses carry their own risks, from exposure to
        foreign assets to pressure from trading partners. The ratio compares best over several years and against the
        country's own history and peers, as the three-year average of the European Union does.

        Large multinationals can move the ratio of a small economy by where they book profits and intellectual property,
        and reinvested earnings of foreign-owned firms count as income paid abroad without any cash leaving. Commodity
        exporters' balances swing with commodity prices. The balance of payments is revised, its errors and omissions can
        be large, and GDP in the denominator is revised as well.

        Close relatives are the current account balance, the trade balance, the exports to GDP and imports to GDP ratios,
        the net international investment position to GDP ratio and the real effective exchange rate.

        For more information, see the following sources:

        - European Commission (2016). The Macroeconomic Imbalance Procedure: Rationale, Process, Application: A
          Compendium. Institutional Paper 039.
        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6): https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: current account to GDP.

        Data source:
        - Global Macro Database, Current account balance to GDP (CA_GDP):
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
            pd.DataFrame: A DataFrame containing the Current Account Balance to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_current_account_balance_to_gdp_ratio(countries=[
            'Poland', 'Turkey', 'United Kingdom'])
        ```

        Which returns:

        |      |   Poland |   Turkey |   United Kingdom |
        |:-----|---------:|---------:|-----------------:|
        | 2015 |  -0.013  |  -0.0245 |          -0.0478 |
        | 2016 |  -0.0105 |  -0.0254 |          -0.0525 |
        | 2017 |  -0.0117 |  -0.0408 |          -0.0338 |
        | 2018 |  -0.0197 |  -0.0132 |          -0.0372 |
        | 2019 |  -0.0027 |   0.0193 |          -0.0248 |
        | 2020 |   0.024  |  -0.0437 |          -0.0272 |
        | 2021 |  -0.0135 |  -0.0083 |          -0.0076 |
        | 2022 |  -0.0225 |  -0.0513 |          -0.0192 |
        | 2023 |   0.0156 |  -0.035  |          -0.0357 |
        | 2024 |   0.0031 |  -0.0098 |          -0.0295 |
        | 2025 |  -0.0086 |  -0.019  |          -0.0245 |
        """

        current_account_balance_to_gdp_ratio = (
            gmdb_model.get_current_account_balance_to_gdp(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        )

        return finalize_dataset(
            dataset=current_account_balance_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Current Account Balance to GDP Ratio",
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
    def get_net_international_investment_position(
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
        Get the Net International Investment Position (NIIP) of a variety of countries from the IMF: what a country
        owns abroad minus what it owes to the rest of the world.

        The Net International Investment Position (NIIP) is what a country owns abroad minus what it owes to the rest of
        the world: the value of the external financial assets of its residents (direct investment, portfolio investment,
        financial derivatives, other investment and reserve assets) less the value of their external liabilities, at the
        end of each quarter or year.

        Where the current account is the flow, the international investment position is the stock it builds up. A country
        that runs current account deficits for years finances them by borrowing from or selling assets to the rest of the
        world, and ends up with a negative position, a net debtor; a positive value marks a net creditor. The position
        also moves without any transaction, with exchange rates and the prices of the assets and liabilities held.

        The IMF publishes the position following its Balance of Payments and International Investment Position Manual,
        sixth edition (BPM6), in millions of US dollars converted at the exchange rate at the end of the period, for
        about 130 economies quarterly and 175 yearly, and the euro area.

        The formula is as follows:

        - Net International Investment Position = External Financial Assets - External Liabilities

        The net international investment position is a stock: what the country's residents own abroad less what they owe
        to the rest of the world, in millions of US dollars at each period's end. A positive value makes the country a
        net creditor and a negative value a net debtor, and a country with years of current account deficits drifts
        towards the negative side. The position also changes when exchange rates and asset prices move with no
        transaction, so read a change against the current account, which is the flow that builds it, rather than as
        saving or borrowing alone.

        For more information, see the following sources:

        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6), chapter 7: https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - IMF International Investment Position dataset: https://data.imf.org

        Also known as: NIIP, net foreign assets, net external position, net external assets.

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (the position at the
                end of each quarter), "yearly" (the position at the end of each year). Defaults to None, which is
                quarterly, the highest frequency published.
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
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Net International Investment Position in millions of US dollars

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_net_international_investment_position(
            countries=['United States', 'Netherlands', 'Spain', 'Japan'], period='yearly')
        ```

        Which returns:

        |      |   United States |   Netherlands |    Spain |   Japan |
        |:-----|----------------:|--------------:|---------:|--------:|
        | 2015 |        -7590470 |        208976 | -1038360 | 2715260 |
        | 2016 |        -8258387 |        299722 |  -997827 | 2879336 |
        | 2017 |        -7830723 |        356302 | -1183935 | 2916758 |
        | 2018 |        -9795821 |        455332 | -1082426 | 3080841 |
        | 2019 |       -11666440 |        634921 | -1013505 | 3271768 |
        | 2020 |       -11894319 |        884178 | -1159871 | 3473817 |
        | 2021 |       -15357982 |        730264 |  -971356 | 3659120 |
        | 2022 |       -14226691 |        590199 |  -825201 | 3166226 |
        | 2023 |       -17123596 |        625354 |  -818813 | 3327381 |
        | 2024 |       -22127875 |        753541 |  -663085 | 3435052 |
        | 2025 |       -21873581 |        656342 |  -847469 | 3594052 |
        """
        period = validate_period(
            self._default_period(period, "quarterly"),
            list(imf_model.PERIOD_CODES),
            "net international investment position",
        )

        net_international_investment_position = (
            imf_model.get_net_international_investment_position(
                period, self._start_date, self._end_date, to_gdp=False
            )
        )

        return finalize_dataset(
            dataset=net_international_investment_position,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Net International Investment Position",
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
    def get_net_international_investment_position_to_gdp_ratio(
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
        Get the Net International Investment Position (NIIP) to GDP ratio of a variety of countries from the IMF: a
        country's net foreign assets against the size of its economy.

        The Net International Investment Position (NIIP) to GDP ratio is a country's net foreign assets against the size
        of its economy: the value of the external financial assets of its residents less the value of their external
        liabilities, at the end of each period, relative to its nominal Gross Domestic Product (GDP).

        It shows how much a country owes to (negative) or is owed by (positive) the rest of the world compared to the
        size of its economy. A large negative position leaves a country dependent on foreign financing and exposed to a
        sudden stop of capital inflows, which is why the European Union's macroeconomic imbalance procedure (MIP) uses a
        position below -35% of GDP as its indicative threshold. Large creditors, such as Japan, Germany and the
        Netherlands, earn net investment income on their position.

        The IMF publishes the position in US dollars only, converted at the exchange rate at the end of the period. It is
        converted back to national currency at that same IMF end-of-period exchange rate (the euro area's for the euro
        members) and divided by the IMF's nominal GDP in national currency, so the ratio does not move with the gap
        between the end-of-period and the average exchange rate. This is the convention of Eurostat's MIP scoreboard
        (tipsii10), whose figures differ from it only by the vintage of the GDP and the position each publisher holds.

        The formula is as follows, with the assets and liabilities in US dollars, the Exchange Rate the national currency
        per US dollar at the end of the period and the Nominal GDP in national currency:

        - Net International Investment Position to GDP Ratio = (External Financial Assets - External Liabilities)
          * Exchange Rate / Nominal GDP

        The ratio is a decimal fraction (-0.35 for -35% of GDP).

        The net international investment position to GDP ratio is the position as a decimal share of nominal GDP, so a
        negative value means the country owes the rest of the world that share of its annual output. A large negative
        ratio marks dependence on foreign financing, which leaves a country exposed when capital inflows stop, while a
        large positive one means the country is owed income from abroad. Because the position and the GDP are converted
        at the same end-of-period exchange rate, the ratio moves with the position and the economy, not with the gap
        between end-of-period and average rates, so compare it across countries and years.

        For more information, see the following sources:

        - International Monetary Fund (2009). Balance of Payments and International Investment Position Manual, Sixth
          Edition (BPM6), chapter 7: https://www.imf.org/external/pubs/ft/bop/2007/pdf/bpm6.pdf
        - European Commission (2016). The Macroeconomic Imbalance Procedure: Rationale, Process, Application: A
          Compendium. Institutional Paper 039 (scoreboard threshold of -35% of GDP).
        - Eurostat MIP scoreboard: https://ec.europa.eu/eurostat/databrowser/view/tipsii10/default/table

        Also known as: NIIP to GDP, net foreign assets to GDP.

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (the position at the
                end of each quarter), "yearly" (the position at the end of each year). Defaults to None, which is
                quarterly, the highest frequency published.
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
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Net International Investment Position to GDP Ratio

        Notes:
        - The position is the stock at the end of the quarter or year; the GDP is summed over the four quarters up to
          and including that quarter (not seasonally adjusted) for quarterly data or over the calendar year for yearly
          data.
        - The IMF's national accounts of some countries, such as the euro members, end a few quarters before their
          position, which leaves the latest periods of those countries empty.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_net_international_investment_position_to_gdp_ratio(
            countries=['United States', 'Netherlands', 'Spain', 'Japan'], period='yearly')
        ```

        Which returns:

        |      |   United States |   Netherlands |    Spain |   Japan |
        |:-----|----------------:|--------------:|---------:|--------:|
        | 2015 |         -0.4149 |        0.2745 |  -0.8773 |  0.5961 |
        | 2016 |         -0.4392 |        0.3948 |  -0.843  |  0.6049 |
        | 2017 |         -0.3993 |        0.3957 |  -0.8437 |  0.5827 |
        | 2018 |         -0.4742 |        0.5051 |  -0.7798 |  0.5999 |
        | 2019 |         -0.5416 |        0.6811 |  -0.7196 |  0.6243 |
        | 2020 |         -0.5565 |        0.8825 |  -0.8371 |  0.6497 |
        | 2021 |         -0.6473 |        0.7232 |  -0.6942 |  0.7285 |
        | 2022 |         -0.546  |        0.5568 |  -0.5632 |  0.7186 |
        | 2023 |         -0.6157 |        0.5301 |  -0.4946 |  0.7657 |
        | 2024 |         -0.7553 |        0.6396 |  -0.401  |  0.8449 |
        | 2025 |         -0.7111 |               |          |  0.8429 |
        """
        period = validate_period(
            self._default_period(period, "quarterly"),
            list(imf_model.PERIOD_CODES),
            "net international investment position to GDP ratio",
        )

        net_international_investment_position_to_gdp_ratio = (
            imf_model.get_net_international_investment_position(
                period, self._start_date, self._end_date, to_gdp=True
            )
        )

        return finalize_dataset(
            dataset=net_international_investment_position_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Net International Investment Position to GDP Ratio",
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
    def get_foreign_exchange_reserves(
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
    ):
        """
        Get the total reserves, including gold, of a variety of countries from the World Bank (FI.RES.TOTL.CD, from
        the IMF's International Financial Statistics): the external assets a central bank can use at once.

        Reserve assets are the external assets that a central bank or other monetary authority controls and can use at
        once to finance a balance of payments need, to intervene in the currency market or to keep confidence in the
        currency: foreign currency deposits and securities, monetary gold, special drawing rights (SDRs) and the reserve
        position in the IMF (IMF Balance of Payments and International Investment Position Manual, sixth edition; IMF
        (2013), International Reserves and Foreign Currency Liquidity: Guidelines for a Data Template).

        Reserves are a country's buffer against a sudden stop of capital inflows: they let a central bank pay for imports
        and service foreign debt, and defend its currency, when foreign financing dries up. Their adequacy is judged
        against what they may have to cover, such as months of imports (see the reserves import cover) or short-term
        external debt (the Greenspan-Guidotti rule asks for reserves at least equal to the external debt falling due
        within a year).

        The World Bank publishes the total reserves including gold, from the IMF's International Financial Statistics, as
        the end-of-year stock in millions of current US dollars, yearly, with the euro area and the European Union as
        aggregates. A change therefore includes valuation effects (exchange rates, the gold price) as well as purchases
        and sales.

        The foreign exchange reserves are the total reserve assets of a country's central bank at each year end, in
        millions of US dollars, including gold. Reserves are read against what they may have to cover, such as the
        import cover or the short-term external debt the reserve assets are expected to pay, rather than as a level on
        its own. A change includes valuation effects from exchange rates and gold prices, so a rise in reserves is not
        always a central bank purchase of foreign currency.

        For more information, see the following sources:

        - International Monetary Fund (2011). "Assessing Reserve Adequacy." IMF Policy Paper.
        - International Monetary Fund (2013). International Reserves and Foreign Currency Liquidity: Guidelines for a
          Data Template.

        Also known as: international reserves, FX reserves, official reserve assets.

        Data source:
        - World Bank, Total reserves (includes gold, current US$) (FI.RES.TOTL.CD):
          https://data.worldbank.org/indicator/FI.RES.TOTL.CD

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
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Foreign Exchange Reserves in millions of US dollars.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2016-01-01', end_date="2025-12-31")

        economics.get_foreign_exchange_reserves(
            countries=['China', 'Japan', 'United States', 'India'])
        ```

        Which returns:

        |      |   China |   Japan |   United States |   India |
        |:-----|--------:|--------:|----------------:|--------:|
        | 2016 | 3097658 | 1216519 |          405942 |  361694 |
        | 2017 | 3235682 | 1264141 |          451285 |  412614 |
        | 2018 | 3168216 | 1270467 |          449907 |  399167 |
        | 2019 | 3222895 | 1322443 |          516701 |  463470 |
        | 2020 | 3357241 | 1390809 |          628370 |  590227 |
        | 2021 | 3427931 | 1405749 |          716152 |  638485 |
        | 2022 | 3306839 | 1227573 |          706644 |  567298 |
        | 2023 | 3449544 | 1294636 |          773426 |  627793 |
        | 2024 | 3456025 | 1230667 |          910037 |  643043 |
        | 2025 | 3748745 | 1371402 |         1385447 |  700074 |
        """
        # The World Bank publishes the reserves in US dollars.
        foreign_exchange_reserves = (
            world_bank_model.get_indicator("FI.RES.TOTL.CD", "total reserves") / 1e6
        )

        return finalize_dataset(
            dataset=foreign_exchange_reserves,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Foreign Exchange Reserves",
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
    def get_reserves_import_cover(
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
    ):
        """
        Get the total reserves in months of imports of a variety of countries from the World Bank (FI.RES.TOTL.MO,
        from the IMF's International Financial Statistics): how many months of imports the reserves could pay for.

        Reserve import cover is the number of months of imports a country's reserves could pay for. Reserve assets are
        the external assets that a central bank or other monetary authority controls and can use at once to finance a
        balance of payments need, to intervene in the currency market or to keep confidence in the currency: foreign
        currency deposits and securities, monetary gold, special drawing rights (SDRs) and the reserve position in the
        IMF (IMF Balance of Payments and International Investment Position Manual, sixth edition; IMF (2013),
        International Reserves and Foreign Currency Liquidity: Guidelines for a Data Template).

        Import cover measures reserve adequacy for countries whose main external risk runs through the current account
        rather than the capital account. Three months of imports is the traditional rule of thumb for the minimum, and the
        IMF's reserve adequacy assessments use it next to measures of short-term external debt and broad money for
        countries with open capital accounts (IMF, 2011).

        The formula is as follows:

        - Reserves Import Cover = Total Reserves / (Imports of Goods and Services / 12)

        The World Bank publishes it yearly, from the IMF's International Financial Statistics, with the euro area, the
        European Union and the world as aggregates. The cover is a number of months (3.5 means three and a half months of
        imports), not a decimal ratio.

        For more information, see the following sources:

        - International Monetary Fund (2011). "Assessing Reserve Adequacy." IMF Policy Paper.
        - International Monetary Fund (2013). International Reserves and Foreign Currency Liquidity: Guidelines for a
          Data Template.

        Also known as: import cover, reserves in months of imports, reserve adequacy.

        Data source:
        - World Bank, Total reserves in months of imports (FI.RES.TOTL.MO):
          https://data.worldbank.org/indicator/FI.RES.TOTL.MO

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
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the Reserves Import Cover in months of imports.

        Notes:
        - The ratio is the World Bank's own figure (the source's calculation).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2016-01-01', end_date="2025-12-31")

        economics.get_reserves_import_cover(
            countries=['China', 'Japan', 'United States', 'Turkey'])
        ```

        Which returns:

        |      |   China |   Japan |   United States |   Turkey |
        |:-----|--------:|--------:|----------------:|---------:|
        | 2016 | 16.7161 | 16.969  |          1.4483 |   5.4317 |
        | 2017 | 15.4175 | 16.2733 |          1.4924 |   4.7879 |
        | 2018 | 13.1417 | 14.6891 |          1.3675 |   4.2176 |
        | 2019 | 13.6333 | 15.4234 |          1.5576 |   5.1843 |
        | 2020 | 14.497  | 18.5186 |          2.1028 |   4.6221 |
        | 2021 | 11.4763 | 16.0722 |          1.9792 |   4.4464 |
        | 2022 | 11.046  | 12.3369 |          1.6876 |   3.8766 |
        | 2023 | 11.4423 | 13.5201 |          1.7943 |   4.1542 |
        | 2024 | 11.0155 | 12.9547 |          1.9364 |   4.6984 |
        | 2025 | 11.943  | 14.0094 |          2.7991 |   5.1277 |
        """
        reserves_import_cover = world_bank_model.get_indicator(
            "FI.RES.TOTL.MO", "total reserves in months of imports"
        )

        return finalize_dataset(
            dataset=reserves_import_cover,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Reserves Import Cover",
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
