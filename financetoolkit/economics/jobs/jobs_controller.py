"""Jobs and Society Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.economics.helpers import (
    aggregate_weekly_series,
    average_monthly_index,
    buffered_start_date,
    change_over_periods,
    check_period_type,
    extend_with_recent,
    normalize_requested_countries,
    validate_period,
)
from financetoolkit.economics.jobs import labour_market_model
from financetoolkit.economics.sources import (
    bls_model,
    dol_model,
    eurostat_model,
    fred_model,
    gmdb_model,
    ibge_model,
    ilo_model,
    oecd_model,
    ons_model,
    un_sdg_model,
    world_bank_model,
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
from financetoolkit.utilities.statistics_model import finalize_dataset

# ruff: noqa: E501

logger = get_logger()

# The continued claims of a week are published twelve days after it ends, a holiday aside.
CLAIMS_REPORT_DELAY = pd.Timedelta(days=21)


@filter_shown_columns
@track_sources
class JobsEconomics:
    """
    Labour and society: unemployment and its gap, job vacancies and labour market tightness, Okun's law, wage growth, participation, the labour share, nonfarm payrolls, jobless claims, the misery index, labour productivity, unit labour costs, income inequality, poverty, population, life tables and household savings and debt.
    """

    def _get_oecd_unemployment_rate_with_bls(self) -> pd.DataFrame:
        """
        The OECD's monthly unemployment rates, with the US extended by the months the BLS
        has published since (see `extend_with_recent`).

        Returns:
            pd.DataFrame: One column per country, indexed by month.
        """
        history = oecd_model.get_unemployment_rate(
            period="monthly", start_date=self._start_date, end_date=self._end_date
        )

        with collect_sources() as recent_sources:
            recent = bls_model.get_unemployment_rate()

        return extend_with_recent(history, recent, "United States", recent_sources)

    def _get_monthly_unemployment_rate(
        self, countries: list[str] | str | None
    ) -> pd.DataFrame:
        """
        The monthly unemployment rates of every source, the most current one per country,
        with at least two years of history before the start date (for moving windows).

        Args:
            countries (list[str] | str | None): The requested countries, so the sources of
                one country are only asked when that country is requested.

        Returns:
            pd.DataFrame: One column per country, indexed by month.
        """
        # Eurostat and the ONS publish weeks before the OECD republishes their figures.
        return self._combine_sources_for(
            [
                (
                    lambda: eurostat_model.get_unemployment_rate(
                        buffered_start_date(self._start_date, "monthly"),
                        self._end_date,
                    ),
                    None,
                ),
                (ons_model.get_unemployment_rate, "United Kingdom"),
                (ibge_model.get_unemployment_rate, "Brazil"),
                # The OECD republishes the BLS figure a month later, so the US is
                # extended with the months the BLS already has.
                (self._get_oecd_unemployment_rate_with_bls, None),
            ],
            countries,
        )

    @handle_errors
    def get_household_savings_rate(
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
        Get the gross household savings rate of a variety of countries from the OECD's Household Dashboard: the share
        of household disposable income that is saved rather than spent.

        The household savings rate is the share of household disposable income that is saved rather than spent. It answers
        how much households set aside for later, which funds investment and is their buffer against future income shocks,
        and how much room they have to keep spending when income growth slows.

        The OECD publishes the gross savings rate in its Household Dashboard from the national accounts of its member
        countries, for households and the non-profit institutions serving them, seasonally adjusted, as a share of
        adjusted gross disposable income: a decimal fraction (0.1177 for 11.77%). It comes quarterly (the default) or
        yearly.

        The formula for the household savings rate is as follows:

        - Household Savings Rate = Gross Household Saving / Adjusted Gross Disposable Income

        Where adjusted gross disposable income is what households earn from work, property and transfers after taxes and
        social contributions, adjusted for the net change in their pension entitlements, and gross household saving that
        income minus household consumption, before the depreciation of dwellings and other household capital.

        A falling savings rate lets spending grow faster than income, which can support consumption for a while but leaves
        households with a thinner buffer. A rising rate points to caution, as households save more when they fear for
        their jobs or face higher interest rates, or to income they cannot spend, as during lockdowns. Together with total
        consumption it shows how much of household income is spent and how much is set aside, and the rate compares best
        with the country's own history.

        For more information, see the following sources:

        - OECD, Household savings: https://www.oecd.org/en/data/indicators/household-savings.html
        - U.S. Bureau of Economic Analysis, Personal Saving Rate:
          https://www.bea.gov/data/income-saving/personal-saving-rate

        Also known as: household savings ratio, personal savings rate.

        Data source:
        - OECD, Household dashboard, household gross saving rate (DSD_HHDASH@DF_HHDASH_INDIC, B8GS1M_B6GA):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_HHDASH%40DF_HHDASH_INDIC&df[ag]=OECD.SDD.NAD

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
            pd.DataFrame: A DataFrame containing the Household Savings Rate.

        Notes:
        - Saving is not measured directly but is what is left of disposable income after consumption.
        - Because the denominator of the household savings rate is adjusted for the net change in pension entitlements and
          the numerator is gross rather than net saving, the rate sits above the personal saving rate the BEA publishes
          for the United States. As a residual of two large aggregates, saving absorbs the revisions to both, so early
          estimates can change substantially. Countries differ in how much retirement saving runs through households or
          through pension funds and the government, and in whether self-employed businesses count as households, so
          cross-country levels reflect institutions as well as thrift. Capital gains on homes and shares are not income
          here, so households can feel richer and save less without the savings rate showing why.
        - Close relatives are the total consumption, the household debt to income ratio, the real personal income, the
          consumer confidence index and the total consumption to GDP ratio.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date='2022-12-31')

        economics.get_household_savings_rate(
            countries=['United States', 'Germany'],
            quarterly=False)
        ```

        Which returns:

        |      |   United States |   Germany |
        |:-----|----------------:|----------:|
        | 2015 |          0.1152 |    0.1724 |
        | 2016 |          0.1112 |    0.1715 |
        | 2017 |          0.1153 |    0.1757 |
        | 2018 |          0.1222 |    0.182  |
        | 2019 |          0.1305 |    0.1793 |
        | 2020 |          0.2063 |    0.2324 |
        | 2021 |          0.1707 |    0.2199 |
        | 2022 |          0.0981 |    0.189  |
        """
        # Quarterly is the highest frequency these indicators are published at.
        quarterly = True if quarterly is None else quarterly

        household_savings_rate = oecd_model.get_household_savings_rate(
            quarterly=quarterly,
            start_date=self._start_date,
            end_date=self._end_date,
        )

        return finalize_dataset(
            dataset=household_savings_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Household Savings Rate",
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
    def get_household_debt_to_income_ratio(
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
        Get the household debt to disposable income ratio of a variety of countries from the OECD's Household
        Dashboard: how indebted households are against what they earn.

        The household debt to income ratio shows how indebted households are against what they earn: their total gross
        debt (loans and debt securities) as a share of their gross disposable income. It answers how much of a strain the
        debts of households put on their income, and how vulnerable consumption is to a fall in income or a rise in
        interest rates.

        The OECD publishes it in its Household Dashboard from the national accounts of its member countries, for
        households and the non-profit institutions serving them. It comes quarterly (the default) or yearly, as a decimal
        ratio (1.0014 means debt equals 100.14% of income).

        A high or rapidly rising ratio means households are more exposed to income shocks or interest rate increases, as
        debt-servicing costs rise directly with the rates on variable-rate or refinanced debt. Across 30 countries, Mian,
        Sufi and Verner (2017) find that a rise in household debt relative to GDP predicts lower GDP growth and higher
        unemployment over the following years. It is the household counterpart of the government debt to GDP ratio; the
        two together give a fuller picture of an economy's overall leverage. The ratio compares best with the country's
        own history and with countries of a similar housing finance system.

        For more information, see the following sources:

        - OECD, Household debt: https://www.oecd.org/en/data/indicators/household-debt.html
        - Mian, A., Sufi, A. and Verner, E. (2017). "Household Debt and Business Cycles Worldwide." The Quarterly Journal
          of Economics, 132(4), 1755-1817.

        Also known as: household leverage ratio, debt-to-income ratio.

        Data source:
        - OECD, Household dashboard, household debt to gross disposable income (DSD_HHDASH@DF_HHDASH_INDIC, LES1M_FD4):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_HHDASH%40DF_HHDASH_INDIC&df[ag]=OECD.SDD.NAD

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
            pd.DataFrame: A DataFrame containing the Household Debt to Income Ratio.

        Notes:
        - The household debt to income ratio sets a stock against a yearly flow and leaves out what households own, so
          countries where households hold large pension savings and housing wealth can carry high gross debt with little
          risk, while a lower ratio can be risky where debt is concentrated among low-income households. It also says
          nothing about the cost of the debt: the same ratio weighs far more at high interest rates and short
          maturities, which the debt service ratio captures. Mortgage systems, tax relief on mortgage interest and the
          share of renters differ widely, so cross-country levels mostly reflect institutions. National accounts
          revisions change both terms.
        - Close relatives are the debt service ratio, the credit to GDP ratio and gap, the household savings rate, the
          house prices and the government debt to GDP ratio.
        - In the household debt to income ratio, debt is the stock of the loans of households, mostly mortgages and
          consumer credit, and debt securities at the end of the period; gross disposable income is what they earn from
          work, property and transfers after taxes and social contributions, before depreciation.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date='2022-12-31')

        economics.get_household_debt_to_income_ratio(
            countries=['United States', 'Australia'],
            quarterly=False)
        ```

        Which returns:

        |      |   United States |   Australia |
        |:-----|----------------:|------------:|
        | 2015 |          1.0396 |      1.86   |
        | 2016 |          1.0384 |      1.9308 |
        | 2017 |          1.0265 |      1.9843 |
        | 2018 |          1.0014 |      1.9888 |
        | 2019 |          0.9955 |      1.9676 |
        | 2020 |          0.9533 |      1.8811 |
        | 2021 |          0.9625 |      1.9168 |
        | 2022 |          1.0163 |      1.9253 |
        """
        # Quarterly is the highest frequency these indicators are published at.
        quarterly = True if quarterly is None else quarterly

        household_debt_to_income_ratio = oecd_model.get_household_debt_to_income_ratio(
            quarterly=quarterly,
            start_date=self._start_date,
            end_date=self._end_date,
        )

        return finalize_dataset(
            dataset=household_debt_to_income_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Household Debt to Income Ratio",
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
    def get_unemployment_rate(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        gap: bool = False,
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
        Get the unemployment rate of a variety of countries: the share of the labour force that is without work but
        available for and looking for work.

        The unemployment rate is the share of the labour force that is without work but available for and looking for
        work. The unemployed are people of working age who are without work, are available for work and have taken
        specific steps to find work, and the labour force is the unemployed plus those in employment.

        The data is based on labour force surveys (LFS) and seasonally adjusted, and the rate is a decimal fraction of the
        labour force (0.036 for 3.6%). The Global Macro Database (GMDB) is an alternative, annual source with the same
        decimal fractions.

        The unemployment rate is a lagging indicator: it tends to rise only once a slowdown is under way, so its change
        matters more than its level. The Sahm rule, for example, flags a US recession when the three-month average rises
        0.5 percentage points above its low of the previous twelve months. Levels differ between countries for structural
        reasons (labour market rules, participation), so compare a country with its own history or its estimated natural
        rate rather than with other countries.

        The unemployment gap is the unemployment rate minus its natural rate, the labour market slack that Phillips curves
        and Taylor rules use: a negative gap means a labour market tighter than its sustainable level. The natural rate is
        that of the Congressional Budget Office, published for the United States only.

        The formula for the unemployment gap is as follows:

        - Unemployment Gap = Unemployment Rate - Natural Rate of Unemployment

        For more information, see the following sources:

        - Shackleton, R. (2018). "Estimating and Projecting Potential Output Using CBO's Forecasting Growth Model."
          Congressional Budget Office Working Paper 2018-03.
        - Staiger, D., Stock, J. H., & Watson, M. W. (1997). "The NAIRU, Unemployment and Monetary Policy." Journal
          of Economic Perspectives, 11(1), 33-49.
        - OECD, Unemployment rate: https://www.oecd.org/en/data/indicators/unemployment-rate.html

        Also known as: jobless rate, labor market, unemployment level, unemployment gap, labour market slack, NAIRU
        gap.

        Data source:
        - Eurostat, Unemployment by sex and age, monthly data (`une_rt_m`):
          https://ec.europa.eu/eurostat/databrowser/view/une_rt_m/default/table
        - Office for National Statistics, Unemployment rate, aged 16 and over, seasonally adjusted (MGSX):
          https://www.ons.gov.uk/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms
        - IBGE (Brazilian Institute of Geography and Statistics), PNAD Contínua unemployment rate (6381, 4099):
          https://sidra.ibge.gov.br/tabela/6381
        - OECD, Infra-annual labour statistics, unemployment rate (DSD_LFS@DF_IALFS_UNE_M, UNE_LF_M):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_LFS%40DF_IALFS_UNE_M&df[ag]=OECD.SDD.TPS
        - U.S. Bureau of Labor Statistics, Unemployment rate, seasonally adjusted (LNS14000000):
          https://data.bls.gov/timeseries/LNS14000000
        - Global Macro Database, Unemployment rate (unemp):
          https://www.globalmacrodata.com/documentation.html
        - FRED (Federal Reserve Bank of St. Louis), Noncyclical Rate of Unemployment (CBO) (NROU):
          https://fred.stlouisfed.org/series/NROU

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when the
                Economics class was initialized with quarterly=True and monthly otherwise. Countries the OECD
                publishes quarterly only, such as New Zealand, are not in the monthly data; a warning names them when
                they are requested.
            gap (bool, optional): Whether to return the unemployment gap, the rate minus the Congressional Budget
                Office's natural rate of unemployment, for the United States with a FRED API key. Defaults to False.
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
            pd.DataFrame: A DataFrame containing the Unemployment Rate.

        Notes:
        - Only the OECD source supports monthly and quarterly frequency; the GMDB is annual only, so a monthly or
          quarterly request uses the OECD unless the GMDB is chosen as the source, in which case the period has no
          effect. The monthly publishers are used unless the GMDB is chosen.
        - The months of the Bureau of Labor Statistics extend the United States when both agree on the months they
          share.
        - For the unemployment gap each month takes the natural rate of its quarter and a year the average of its
          quarters. It needs a FRED API key, and other countries, which have no such published estimate, are left out
          with a warning (the `hp_cycle` transform gives the deviation from a statistical trend).
        - Applying the labour force definition of the unemployed uniformly gives unemployment rates that are more
          internationally comparable than those based on national definitions of unemployment.
        - For the monthly unemployment rate, every country comes from its most current publisher. Eurostat covers the euro
          area and the countries it publishes for, estimating the monthly figures of European Union countries without a
          monthly labour force survey. The Office for National Statistics covers the United Kingdom as the average of the
          three months centred on each month (a quarter's figure equals its middle month), and the IBGE covers Brazil as
          the average of the three months ending in each month, as its labour force survey reports it. Eurostat and the
          ONS publish weeks before the OECD republishes their figures; every other country comes from the OECD. The United
          States is extended with the months the Bureau of Labor Statistics has published since.
        - The natural rate of the unemployment gap is the Congressional Budget Office's noncyclical rate of unemployment
          (FRED series NROU), the rate that arises from all sources except fluctuations in aggregate demand, which the CBO
          estimates as part of its potential output (Shackleton, 2018). It is published quarterly for the United States
          only; for any country, the Hodrick-Prescott cycle gives the deviation from a statistical trend instead.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2021-03-01', end_date='2023-01-01')

        economics.get_unemployment_rate(
            countries=['Germany', 'United States', 'Japan'],
            gmdb_source=False,
            period='quarterly'
        )
        ```

        Which returns:

        |        |   Germany |   United States |   Japan |
        |:-------|----------:|----------------:|--------:|
        | 2021Q1 |    0.039  |          0.0623 |  0.0287 |
        | 2021Q2 |    0.037  |          0.0593 |  0.029  |
        | 2021Q3 |    0.0343 |          0.0507 |  0.0277 |
        | 2021Q4 |    0.034  |          0.0417 |  0.0273 |
        | 2022Q1 |    0.0323 |          0.0387 |  0.027  |
        | 2022Q2 |    0.031  |          0.0363 |  0.026  |
        | 2022Q3 |    0.031  |          0.0353 |  0.0253 |
        | 2022Q4 |    0.031  |          0.0357 |  0.0253 |
        | 2023Q1 |    0.0303 |          0.0353 |  0.026  |
        """
        check_period_type(period)

        # An unknown period is refused before a source is chosen, as it would otherwise
        # be answered with the GMDB's yearly data.
        period = validate_period(
            self._default_period(period, "monthly"),
            ["monthly", "quarterly", "yearly"],
            "unemployment rate",
        )
        if gap and not self._fred_api_key:
            logger.warning(
                "The unemployment gap needs a FRED API key: the Congressional Budget Office's natural rate of "
                "unemployment is retrieved from FRED (series NROU). Obtain a free key at "
                "https://fred.stlouisfed.org/docs/api/api_key.html."
            )
            return pd.DataFrame()

        # The GMDB is annual, so a monthly request goes to the monthly sources unless the
        # GMDB is asked for explicitly.
        monthly = period == "monthly" and gmdb_source is not True
        # The GMDB is annual, so a monthly or quarterly request goes to the sources that
        # have that frequency unless the GMDB is asked for explicitly.
        gmdb_source = (
            gmdb_source
            if gmdb_source is not None
            else self._gmdb_source and period not in ("monthly", "quarterly")
        )

        if monthly:
            unemployment_rate = self._get_monthly_unemployment_rate(countries)
            self._log_quarterly_unemployment_rates(unemployment_rate, countries)
        elif gmdb_source:

            unemployment_rate = gmdb_model.get_unemployment_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            unemployment_rate = oecd_model.get_unemployment_rate(
                period=period, start_date=self._start_date, end_date=self._end_date
            )

        if gap:
            unemployment_rate = self._get_unemployment_gap(unemployment_rate, countries)

        return finalize_dataset(
            dataset=unemployment_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Unemployment Gap" if gap else "Unemployment Rate",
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
            dropna=monthly,
        )

    def _get_unemployment_gap(
        self, unemployment_rate: pd.DataFrame, countries: list[str] | str | None
    ) -> pd.DataFrame:
        """
        The US unemployment rate minus the Congressional Budget Office's natural rate of unemployment, at the
        frequency of the unemployment rate: a month takes the rate of its quarter and a year the average of its
        quarters (complete years only).

        Args:
            unemployment_rate (pd.DataFrame): The unemployment rate, a column per country.
            countries (list[str] | str | None): The requested countries, to name the ones left out.

        Returns:
            pd.DataFrame: The unemployment gap, a single "United States" column.
        """
        requested = normalize_requested_countries(countries, unemployment_rate.columns)
        if other := [
            country for country in requested or [] if country != "United States"
        ]:
            logger.warning(
                "The unemployment gap is not available for %s: the natural rate of unemployment is published for "
                "the United States only (the Congressional Budget Office's). Use transform='hp_cycle' for the "
                "deviation from a statistical trend.",
                ", ".join(other),
            )
        if "United States" not in unemployment_rate.columns or (
            requested is not None and "United States" not in requested
        ):
            return pd.DataFrame()

        natural_rate = fred_model.get_natural_rate_of_unemployment(
            buffered_start_date(self._start_date, "quarterly"),
            self._end_date,
            self._fred_api_key,
        )["United States"]
        rate = unemployment_rate["United States"]

        if rate.index.freqstr.startswith("Y"):
            quarters = natural_rate.groupby(natural_rate.index.asfreq("Y"))
            natural_rate = quarters.mean().where(quarters.count() == 4)  # noqa: PLR2004
        else:
            natural_rate = natural_rate.reindex(rate.index.asfreq("Q"))
            natural_rate.index = rate.index

        return (rate - natural_rate.reindex(rate.index)).to_frame("United States")

    @handle_errors
    def get_sahm_rule(
        self,
        countries: list[str] | str | None = None,
        threshold: float = 0.005,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Sahm rule recession indicator of a variety of countries: how far the three-month average unemployment
        rate has risen above its low of the previous twelve months, a recession signal at 0.5 percentage points.

        The Sahm rule is a recession indicator: how far the three-month average unemployment rate has risen above its low
        of the previous twelve months. Sahm (2019) found that every US recession since 1970 began within a few months of
        that average rising 0.5 percentage points above its low of the previous year, with no false signal outside
        recessions over that period. The rule was calibrated on the United States; for other countries it is a gauge of
        how fast unemployment rises, and a threshold that fits their labour markets may differ.

        The Prior Low is the lowest Three Month Average of the twelve months before ($$t - 12$$ to $$t - 1$$), and the
        Recession Signal is 1 when the Sahm Rule reaches the threshold and 0 otherwise. The formula is as follows:

        - Three Month Average = (Unemployment Rate + Unemployment Rate(t-1) + Unemployment Rate(t-2)) / 3
        - Prior Low = Min(Three Month Average(t-1), 12)
        - Sahm Rule = Three Month Average - Prior Low
        - Recession Signal = 1 if Sahm Rule >= `threshold`
        - Recession Signal = 0 if Sahm Rule < `threshold`

        $$min(X, 12)$$ is the lowest value of X over 12 months. The low leaves the current month out, so the indicator
        turns negative when the average falls to a new low.

        The unemployment rate is the monthly unemployment rate (from the OECD, Eurostat, the ONS, the IBGE and the Bureau
        of Labor Statistics), as a decimal, so a Sahm Rule of 0.005 is 0.5 percentage points.

        For more information, see the following source:

        - Sahm, C. (2019). "Direct Stimulus Payments to Individuals." In Recession Ready: Fiscal Policies to
          Stabilize the American Economy, The Hamilton Project and the Washington Center for Equitable Growth.

        Also known as: Sahm recession indicator, real-time recession signal, unemployment trigger.

        Data source:
        - Eurostat, Unemployment by sex and age, monthly data (`une_rt_m`):
          https://ec.europa.eu/eurostat/databrowser/view/une_rt_m/default/table
        - Office for National Statistics, Unemployment rate, aged 16 and over, seasonally adjusted (MGSX):
          https://www.ons.gov.uk/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms
        - IBGE (Brazilian Institute of Geography and Statistics), PNAD Contínua unemployment rate (6381, 4099):
          https://sidra.ibge.gov.br/tabela/6381
        - OECD, Infra-annual labour statistics, unemployment rate (DSD_LFS@DF_IALFS_UNE_M, UNE_LF_M):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_LFS%40DF_IALFS_UNE_M&df[ag]=OECD.SDD.TPS
        - U.S. Bureau of Labor Statistics, Unemployment rate, seasonally adjusted (LNS14000000):
          https://data.bls.gov/timeseries/LNS14000000

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None,
                which includes every country with a monthly unemployment rate.
            threshold (float, optional): The rise of the three-month average above its low that signals a
                recession, as a decimal. Defaults to 0.005 (0.5 percentage points, Sahm's threshold).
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
            pd.DataFrame: The Three-Month Average, Prior Twelve-Month Low, Sahm Rule and Recession Signal per country
            and month.

        Notes:
        - The Three Month Average and Prior Low are the columns Three-Month Average and Prior Twelve-Month Low.
        - Countries that publish their unemployment rate quarterly only, such as New Zealand, are not included.
        - A month without a figure (the US October 2025, not published during the government shutdown) is left out of
          the three-month average, which then covers the other two months.
        - The Sahm rule figures use the unemployment rates as published after revisions, so they equal the Federal Reserve
          Bank of St. Louis' SAHMCURRENT for the United States. Its real-time version (SAHMREALTIME) uses the rates as
          first published each month, which differ from the revised ones by up to a few hundredths of a percentage point.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2024-12-31')

        economics.get_sahm_rule(countries=['United States', 'Germany'])['United States']
        ```

        Which returns:

        |         |   Three-Month Average |   Prior Twelve-Month Low |   Sahm Rule |   Recession Signal |
        |:--------|----------------------:|-------------------------:|------------:|-------------------:|
        | 2024-01 |                0.0373 |                   0.035  |      0.0023 |                  0 |
        | 2024-02 |                0.038  |                   0.035  |      0.003  |                  0 |
        | 2024-03 |                0.0383 |                   0.035  |      0.0033 |                  0 |
        | 2024-04 |                0.039  |                   0.035  |      0.004  |                  0 |
        | 2024-05 |                0.039  |                   0.035  |      0.004  |                  0 |
        | 2024-06 |                0.0397 |                   0.0353 |      0.0043 |                  0 |
        | 2024-07 |                0.0407 |                   0.0357 |      0.005  |                  1 |
        | 2024-08 |                0.0417 |                   0.036  |      0.0057 |                  1 |
        | 2024-09 |                0.0417 |                   0.0363 |      0.0053 |                  1 |
        | 2024-10 |                0.0413 |                   0.0373 |      0.004  |                  0 |
        | 2024-11 |                0.0413 |                   0.0373 |      0.004  |                  0 |
        | 2024-12 |                0.0413 |                   0.0373 |      0.004  |                  0 |
        """
        unemployment_rate = self._get_monthly_unemployment_rate(countries)

        if unemployment_rate.empty:
            raise ValueError(
                "There is no monthly unemployment rate to apply the Sahm rule to."
            )

        # Every month in between, so the moving windows count months rather than rows.
        unemployment_rate = unemployment_rate.reindex(
            pd.period_range(
                unemployment_rate.index.min(), unemployment_rate.index.max(), freq="M"
            )
        )

        sahm_rule = pd.concat(
            {
                country: labour_market_model.get_sahm_rule(
                    unemployment_rate[country], threshold=threshold
                )
                for country in unemployment_rate.columns
            },
            axis=1,
        )
        sahm_rule.columns.names = ["Country", None]

        return finalize_dataset(
            dataset=sahm_rule,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Sahm Rule",
            countries=countries,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    def _log_quarterly_unemployment_rates(
        self, monthly_rate: pd.DataFrame, countries: list[str] | str | None
    ) -> None:
        """
        Names the requested countries the monthly sources lack that the OECD publishes
        quarterly, such as New Zealand, so their absence from the monthly
        data points to period="quarterly" rather than reading as no data at all. Only
        checked when countries are requested, as the full table has no such gap to explain.

        Args:
            monthly_rate (pd.DataFrame): The monthly unemployment rate, a column per country.
            countries (list[str] | str | None): The requested countries.
        """
        requested = normalize_requested_countries(countries, monthly_rate.columns)
        missing = [
            country
            for country in requested or []
            if country not in monthly_rate.columns or monthly_rate[country].isna().all()
        ]

        if not missing:
            return

        # Held back: the quarterly data only explains the gap, it is not in the answer.
        with collect_sources():
            quarterly_rate = oecd_model.get_unemployment_rate(
                period="quarterly", start_date=self._start_date, end_date=self._end_date
            )

        quarterly_only = [
            country
            for country in normalize_requested_countries(
                missing, quarterly_rate.columns
            )
            or []
            if country in quarterly_rate.columns
            and quarterly_rate[country].notna().any()
        ]

        if quarterly_only:
            logger.warning(
                "The unemployment rate of %s is published quarterly, not monthly: use "
                "period='quarterly' for it.",
                ", ".join(quarterly_only),
            )

    def _get_job_vacancy_rate(
        self, countries: list[str] | str | None, period: str
    ) -> pd.DataFrame:
        """
        The job vacancy rate of every source with the history before the start date: the US monthly (or averaged to
        quarters) and the countries of Eurostat quarterly.

        Args:
            countries (list[str] | str | None): The requested countries, so the US source is only asked when the
                United States is requested.
            period (str): "monthly" (the United States only) or "quarterly".

        Returns:
            pd.DataFrame: The job vacancy rate as a decimal, a column per country.
        """
        # FRED republishes the JOLTS series in full, so it is used when a key is set; the
        # keyless BLS API returns about the last three years.
        united_states = (
            (
                lambda: fred_model.get_job_openings_rate(
                    buffered_start_date(self._start_date, "monthly"),
                    self._end_date,
                    self._fred_api_key,
                )
            )
            if self._fred_api_key
            else bls_model.get_job_openings_rate
        )

        if period == "monthly":
            return united_states()

        return self._combine_sources_for(
            [
                (
                    lambda: eurostat_model.get_job_vacancy_rate(
                        buffered_start_date(self._start_date, "quarterly"),
                        self._end_date,
                    ),
                    None,
                ),
                (
                    lambda: average_monthly_index(united_states(), "quarterly"),
                    "United States",
                ),
            ],
            countries,
        )

    @handle_errors
    def get_job_vacancy_rate(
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
        Get the job vacancy rate of a variety of countries: the share of all posts employers are trying to fill, the
        unmet demand for labour.

        The job vacancy rate is the share of all posts, occupied or not, that employers are actively trying to fill from
        outside the company. It measures unmet labour demand, the counterpart of the unemployment rate. Plotted against
        each other, the two trace the Beveridge curve: a movement along the curve reflects the business cycle and a shift
        of the curve a change in how well job seekers and vacancies are matched. A high vacancy rate next to low
        unemployment points to a tight labour market and, in time, wage pressure.

        Each country comes from its official publisher, seasonally adjusted: Eurostat for the euro area, the European
        Union and around 30 European countries (quarterly) and the Bureau of Labor Statistics for the United States
        (monthly).

        Eurostat and the Bureau of Labor Statistics define the job vacancy rate the same way, as the vacancies (job
        openings) on a reference day over the occupied posts (employment) plus the vacancies, a decimal (0.045 for 4.5%).

        The formula is as follows:

        - Job Vacancy Rate = Job Vacancies / (Occupied Posts + Job Vacancies)

        The job vacancy rate is the share of posts, occupied or not, that employers are trying to fill, so it measures
        unmet labour demand. Read it with the unemployment rate: a high vacancy rate beside a low unemployment rate
        points to a tight labour market, while a shift of the Beveridge curve, vacancies against unemployment, means the
        matching of vacancies and job seekers has changed.

        For more information, see the following sources:

        - Eurostat, Job vacancy statistics (jvs), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/jvs_esms.htm
        - U.S. Bureau of Labor Statistics, Job Openings and Labor Turnover Survey (JOLTS): https://www.bls.gov/jlt/

        Also known as: vacancy rate, job openings rate, JOLTS, labour demand.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Job Openings: Total Nonfarm, rate (JTSJOR):
          https://fred.stlouisfed.org/series/JTSJOR
        - U.S. Bureau of Labor Statistics, JOLTS job openings rate, total nonfarm (JTS000000000000000JOR):
          https://data.bls.gov/timeseries/JTS000000000000000JOR
        - Eurostat, Job vacancy statistics by NACE Rev. 2, quarterly data (`jvs_q_r21`, JVR):
          https://ec.europa.eu/eurostat/databrowser/view/jvs_q_r21/default/table

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data). Defaults to None, which is monthly when only the United States, the one
                country published monthly, is requested and quarterly otherwise (and quarterly when the Economics
                class was initialized with quarterly=True). With period='monthly' the other countries are left out
                with a warning.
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
            pd.DataFrame: A DataFrame containing the Job Vacancy Rate per country.

        Notes:
        - The BLS API returns about the last three years; with a FRED API key the full history comes from FRED.
        - The rate is the publishers' own figure, published in percent and divided by 100 here.
        - The quarterly US value is the average of its three months, for complete quarters only.
        - The job vacancy rate of each publisher:
          - Eurostat for the euro area, the European Union and around 30 European countries:
            the job vacancy statistics (Regulation (EC) No 453/2008) of industry,
            construction and services (NACE Rev. 2.1 B-T), quarterly from 2006 for the euro
            area and starting between 2008 and 2017 for most countries (Denmark from 2026Q1).
          - The Bureau of Labor Statistics for the United States: the job openings rate of
            total nonfarm from the Job Openings and Labor Turnover Survey (JOLTS), monthly
            from December 2000, with the full history through FRED (series JTSJOR), which republishes it.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2026-09-30')

        economics.get_job_vacancy_rate(
            countries=['United States', 'Euro Area', 'Germany', 'France']
        )
        ```

        Which returns:

        |        |   United States |   Euro Area |   Germany |   France |
        |:-------|----------------:|------------:|----------:|---------:|
        | 2024Q1 |          0.0507 |       0.028 |     0.036 |    0.028 |
        | 2024Q2 |          0.046  |       0.026 |     0.033 |    0.027 |
        | 2024Q3 |          0.0443 |       0.025 |     0.031 |    0.026 |
        | 2024Q4 |          0.045  |       0.026 |     0.033 |    0.024 |
        | 2025Q1 |          0.0437 |       0.023 |     0.027 |    0.025 |
        | 2025Q2 |          0.0433 |       0.022 |     0.026 |    0.024 |
        | 2025Q3 |          0.0427 |       0.022 |     0.026 |    0.024 |
        | 2025Q4 |          0.0413 |       0.023 |     0.027 |    0.024 |
        | 2026Q1 |          0.0427 |       0.022 |     0.026 |    0.024 |
        | 2026Q2 |          0.0447 |       0.021 |     0.025 |    0.023 |
        | 2026Q3 |          0.044  |             |           |          |
        """
        check_period_type(period)

        # Only the United States is published monthly, so a request for other countries
        # defaults to the quarters they are published in.
        requested = normalize_requested_countries(countries, ["United States"])
        period = validate_period(
            self._default_period(
                period,
                "monthly" if requested == ["United States"] else "quarterly",
            ),
            ["monthly", "quarterly"],
            "job vacancy rate",
        )

        job_vacancy_rate = self._get_job_vacancy_rate(countries, period)

        if period == "monthly":
            # Every country was requested, so the quarterly ones are left out as well.
            if requested is None:
                logger.warning(
                    "The job vacancy rate is published monthly for the United States alone, the "
                    "other countries quarterly: use period='quarterly' for them."
                )
            elif other := [
                country for country in requested if country != "United States"
            ]:
                logger.warning(
                    "The job vacancy rate of %s is published quarterly, not monthly: use "
                    "period='quarterly' for it.",
                    ", ".join(other),
                )

        if (
            not self._fred_api_key
            and "United States" in job_vacancy_rate.columns
            and job_vacancy_rate["United States"].first_valid_index() is not None
            and job_vacancy_rate["United States"].first_valid_index().to_timestamp()
            > pd.Timestamp(self._start_date)
        ):
            logger.warning(
                "Without a FRED API key, the US job vacancy rate starts in %s: the keyless "
                "BLS API only returns about the last three years. Set a FRED API key for the "
                "history from December 2000.",
                job_vacancy_rate["United States"].first_valid_index(),
            )

        return finalize_dataset(
            dataset=job_vacancy_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Job Vacancy Rate",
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
    def get_okuns_law(
        self,
        countries: list[str] | str | None = None,
        period: str | None = None,
        window: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get Okun's law of a variety of countries: how many percentage points the unemployment rate moves for each
        percentage point of real GDP growth, and the growth at which it stays unchanged.

        Okun's law is the relation between output and unemployment: how many percentage points the unemployment rate moves
        for each percentage point of real GDP growth. Okun (1962) found that US unemployment rose by about a third of a
        point for every point output grew less than its potential. The growth at which the unemployment rate is unchanged
        is an estimate of the potential growth of the economy.

        The formula is as follows, with Unemployment Change the change in the unemployment rate,
        $$bar(Unemployment Change)$$ its average over the T periods and $$Error_t$$ the residuals:

        - Unemployment Change = Intercept + Okun Coefficient * Real GDP Growth + Error
        - Potential Growth = -Intercept / Okun Coefficient
        - R Squared = 1 - sum(t=1..T, Error_t^2) / sum(t=1..T, (Unemployment Change_t - bar(Unemployment Change))^2)

        Quarterly data comes from the OECD's unemployment rate and the year-over-year growth
        of real GDP (see the gross domestic product growth), yearly data from the Global Macro Database (the unemployment
        rate and real GDP).

        Each coefficient is one regression over the sample, or over a rolling window when window is set, so a rolling
        coefficient shows whether the link between growth and unemployment has changed. The potential growth moves with
        the intercept, so it is less certain when the sample is short, and the R squared is the share of the variation
        in yearly unemployment changes that growth explains, so a low value means growth says little about unemployment
        in that sample.

        For more information, see the following sources:

        - Okun, A. M. (1962). "Potential GNP: Its Measurement and Significance." Proceedings of the Business and
          Economic Statistics Section of the American Statistical Association, 98-104.
        - Ball, L., Leigh, D., & Loungani, P. (2017). "Okun's Law: Fit at 50?" Journal of Money, Credit and Banking,
          49(7), 1413-1441.

        Also known as: Okun's coefficient, Okun's law, unemployment-output relationship, growth-unemployment
        trade-off.

        Data source:
        - OECD, Infra-annual labour statistics, unemployment rate (DSD_LFS@DF_IALFS_UNE_M, UNE_LF_M):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_LFS%40DF_IALFS_UNE_M&df[ag]=OECD.SDD.TPS
        - Eurostat, GDP and main components, quarterly, chain linked volumes (`namq_10_gdp`, B1GQ):
          https://ec.europa.eu/eurostat/databrowser/view/namq_10_gdp/default/table
        - Office for National Statistics, GDP quarter on quarter growth, chained volume measures (IHYQ):
          https://www.ons.gov.uk/economy/grossdomesticproductgdp/timeseries/ihyq/qna
        - Office for National Statistics, GDP year on year growth, chained volume measures (IHYR):
          https://www.ons.gov.uk/economy/grossdomesticproductgdp/timeseries/ihyr/qna
        - OECD, Quarterly GDP growth, expenditure approach (DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD, B1GQ):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_NAMAIN1%40DF_QNA_EXPENDITURE_GROWTH_OECD&df[ag]=OECD.SDD.NAD
        - Global Macro Database, Unemployment rate and real GDP (unemp, rGDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to None, which is quarterly.
            window (int | None, optional): The number of periods of a rolling regression, which estimates the law at
                every period from the window of periods up to it. Defaults to None, which estimates it once from
                every period in the date range.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Okun Coefficient, Intercept, Potential Growth, R Squared and Observations per country,
            or with a window, per period with a (Country, statistic) column each.

        Notes:
        - Both changes in Okun's law are over a year: on quarterly data the change of the unemployment rate and the
          growth of real GDP on the same quarter a year earlier (overlapping, as Ball, Leigh and Loungani's annual
          changes measured every quarter), on yearly data on the year before. The coefficients are the ordinary least
          squares estimates on the periods both series have within the date range.
        - Ball, Leigh and Loungani (2017) estimate the difference version of Okun's law, the change in the unemployment
          rate on the growth of real GDP, for twenty advanced economies and find it holds in every one of them, with
          coefficients from about -0.15 (Japan) to -0.85 (Spain) that differ with the labour market institutions of each
          country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2000-01-01', end_date='2019-12-31')

        economics.get_okuns_law(countries=['United States', 'Germany', 'Japan', 'Spain'], period='yearly')
        ```

        Which returns:

        |               |   Okun Coefficient |   Intercept |   Potential Growth |   R Squared |   Observations |
        |:--------------|-------------------:|------------:|-------------------:|------------:|---------------:|
        | United States |            -0.5892 |      0.0124 |             0.0211 |      0.6689 |             20 |
        | Germany       |            -0.1601 |     -0.0006 |            -0.0035 |      0.2569 |             20 |
        | Japan         |            -0.1282 |     -0      |            -0      |      0.4795 |             20 |
        | Spain         |            -0.8619 |      0.0152 |             0.0176 |      0.7144 |             20 |
        """
        check_period_type(period)
        period = validate_period(
            self._default_period(period, "quarterly"),
            ["quarterly", "yearly"],
            "Okun's law",
        )
        if (
            window is not None
            and window < labour_market_model.MINIMUM_OKUN_OBSERVATIONS
        ):
            raise InvalidArgumentError(
                f"The window of Okun's law must be at least {labour_market_model.MINIMUM_OKUN_OBSERVATIONS} periods "
                f"for a regression line with a residual, not {window}."
            )

        # Unrounded; the changes over a year are taken before the date range, on its history.
        unrounded = 12
        if period == "quarterly":
            unemployment_change = self.get_unemployment_rate(
                countries,
                period="quarterly",
                gmdb_source=False,
                transform="diff:4",
                rounding=unrounded,
            )
            output_growth = self.get_gross_domestic_product_growth(
                countries, year_over_year=True, rounding=unrounded
            )
        else:
            unemployment_change = self.get_unemployment_rate(
                countries,
                period="yearly",
                gmdb_source=True,
                transform="diff",
                rounding=unrounded,
            )
            output_growth = self.get_gross_domestic_product(
                countries,
                inflation_adjusted=True,
                transform="pct_change",
                rounding=unrounded,
            )

        shared_countries = [
            country
            for country in unemployment_change.columns
            if country in output_growth.columns
        ]
        if not shared_countries:
            raise ValueError(
                "There is no country with both an unemployment rate and real GDP growth to estimate Okun's law from."
            )

        okuns_law = {
            country: labour_market_model.get_okuns_law(
                unemployment_change[country], output_growth[country], window=window
            )
            for country in shared_countries
        }

        if window is None:
            # One row per country, as the full sample has one estimate.
            okuns_law = pd.concat(
                {
                    country: estimate.iloc[0]
                    for country, estimate in okuns_law.items()
                    if not estimate.empty
                },
                axis=1,
            ).T
        else:
            okuns_law = pd.concat(okuns_law, axis=1)
            okuns_law.columns.names = ["Country", None]
            okuns_law = okuns_law.dropna(how="all")

        decimals = rounding if rounding is not None else self._rounding
        return okuns_law if decimals is None else okuns_law.round(decimals)

    @handle_errors
    def get_labour_market_tightness(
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
        Get the labour market tightness of a variety of countries: the number of job vacancies per unemployed person,
        above one when there are more open jobs than people looking for one.

        Labour market tightness is the number of job vacancies per unemployed person, above one when there are more open
        jobs than people looking for one. The ratio of vacancies to unemployment (V/U) is the measure of tightness of
        search and matching models: it peaked at two vacancies per unemployed person in the United States in 2022.
        Beveridge (1944) defined full employment as more vacant jobs
        than unemployed persons; Barlevy, Faberman, Hobijn and Şahin (2024) show how the Beveridge curve, vacancies
        against unemployment, shifted in the recovery from the pandemic.

        The formula is as follows:

        - Vacancies per Occupied Post = Job Vacancy Rate / (1 - Job Vacancy Rate)
        - Employed per Unemployed = (1 - Unemployment Rate) / Unemployment Rate
        - Labour Market Tightness = Vacancies per Occupied Post * Employed per Unemployed

        The job vacancy rate (Eurostat's job vacancy statistics and, for the United States, the
        JOLTS job openings rate) is the vacancies over the occupied posts plus the vacancies, and the unemployment rate
        the unemployed over the employed plus the unemployed. Their product is therefore the
        vacancies per unemployed person when the occupied posts equal the employed persons. The occupied posts of the
        surveys leave out parts of the economy (agriculture, and for Eurostat in some countries the public sector), so
        the ratio is somewhat lower than the vacancies over the unemployed counted directly; for the United States the
        two differ by the gap between payroll and household survey employment, a few percent.

        For more information, see the following sources:

        - Beveridge, W. H. (1944). Full Employment in a Free Society. George Allen & Unwin.
        - Barlevy, G., Faberman, R. J., Hobijn, B., & Şahin, A. (2024). "The Shifting Reasons for Beveridge Curve
          Shifts." Journal of Economic Perspectives, 38(2), 83-106.

        Also known as: V/U ratio, vacancies to unemployment, job openings per unemployed, Beveridge curve, labor
        market tightness.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Job Openings: Total Nonfarm, rate (JTSJOR):
          https://fred.stlouisfed.org/series/JTSJOR
        - U.S. Bureau of Labor Statistics, JOLTS job openings rate, total nonfarm (JTS000000000000000JOR):
          https://data.bls.gov/timeseries/JTS000000000000000JOR
        - Eurostat, Job vacancy statistics by NACE Rev. 2, quarterly data (`jvs_q_r21`, JVR):
          https://ec.europa.eu/eurostat/databrowser/view/jvs_q_r21/default/table
        - Eurostat, Unemployment by sex and age, monthly data (`une_rt_m`):
          https://ec.europa.eu/eurostat/databrowser/view/une_rt_m/default/table
        - Office for National Statistics, Unemployment rate, aged 16 and over, seasonally adjusted (MGSX):
          https://www.ons.gov.uk/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms
        - IBGE (Brazilian Institute of Geography and Statistics), PNAD Contínua unemployment rate (6381, 4099):
          https://sidra.ibge.gov.br/tabela/6381
        - OECD, Infra-annual labour statistics, unemployment rate (DSD_LFS@DF_IALFS_UNE_M, UNE_LF_M):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_LFS%40DF_IALFS_UNE_M&df[ag]=OECD.SDD.TPS
        - U.S. Bureau of Labor Statistics, Unemployment rate, seasonally adjusted (LNS14000000):
          https://data.bls.gov/timeseries/LNS14000000

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data, the United
                States only), "quarterly" (quarterly data). Defaults to None, which is monthly when only the United
                States is requested and quarterly otherwise (and quarterly when the Economics class was initialized
                with quarterly=True).
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least two years of monthly and three years of quarterly data before the
                start date, so a longer window needs an earlier start_date. Defaults to None.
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
            pd.DataFrame: The job vacancies per unemployed person, a column per country.

        Notes:
        - The quarterly unemployment rate is the average of its months, for complete quarters only.
        - Tightness moves with either of its two rates, so a rise can come from fewer unemployed people or from more
          vacancies, and the two causes say different things about the market. A high ratio with unemployment rising too
          points to vacancies and job seekers failing to match rather than to stronger demand alone.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2026-06-30')

        economics.get_labour_market_tightness(countries=['United States', 'Euro Area', 'Germany', 'Netherlands'])
        ```

        Which returns:

        |        |   United States |   Euro Area |   Germany |   Netherlands |
        |:-------|----------------:|------------:|----------:|--------------:|
        | 2024Q1 |          1.3389 |      0.4167 |    1.1059 |        1.2207 |
        | 2024Q2 |          1.1674 |      0.3904 |    0.9696 |        1.1917 |
        | 2024Q3 |          1.067  |      0.3814 |    0.9392 |        1.1805 |
        | 2024Q4 |          1.0929 |      0.4039 |    0.9598 |        1.1694 |
        | 2025Q1 |          1.059  |      0.3501 |    0.7503 |        1.0998 |
        | 2025Q2 |          1.0332 |      0.3346 |    0.6948 |        1.0823 |
        | 2025Q3 |          0.9839 |      0.3346 |    0.682  |        1.0535 |
        | 2025Q4 |                 |      0.3501 |    0.6899 |        1      |
        | 2026Q1 |          0.9839 |      0.3308 |    0.6578 |               |
        | 2026Q2 |          1.0491 |      0.3137 |    0.6208 |               |
        """
        check_period_type(period)

        requested = normalize_requested_countries(countries, ["United States"])
        period = validate_period(
            self._default_period(
                period,
                "monthly" if requested == ["United States"] else "quarterly",
            ),
            ["monthly", "quarterly"],
            "labour market tightness",
        )
        if period == "monthly" and requested != ["United States"]:
            logger.warning(
                "The labour market tightness is monthly for the United States alone, as its job vacancy rate; the "
                "other countries are quarterly: use period='quarterly' for them."
            )

        vacancy_rate = self._get_job_vacancy_rate(countries, period)
        unemployment_rate = average_monthly_index(
            self._get_monthly_unemployment_rate(countries), period
        )
        shared_countries = vacancy_rate.columns.intersection(unemployment_rate.columns)

        labour_market_tightness = labour_market_model.get_labour_market_tightness(
            vacancy_rate[shared_countries],
            unemployment_rate[shared_countries].reindex(vacancy_rate.index),
        )

        return finalize_dataset(
            dataset=labour_market_tightness,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Labour Market Tightness",
            countries=countries,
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

    # The wage measures and the frequencies they are published at.
    WAGE_MEASURES = {"hourly_earnings": "monthly", "labour_cost": "quarterly"}

    @handle_errors
    def get_wage_growth(
        self,
        countries: list[str] | str | None = None,
        measure: str = "hourly_earnings",
        period: str | None = None,
        real: bool = False,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the wage growth of a variety of countries: how fast pay rises on the same period a year earlier, before or
        after inflation.

        Wage growth is how fast pay rises on the same period a year earlier. Pay rising faster than labour productivity
        pushes up unit labour costs. Real wage growth, after consumer price inflation, shows
        whether households' purchasing power rises.

        Two measures cover the countries: the average hourly earnings of the Bureau of Labor Statistics for the United
        States (monthly) and Eurostat's labour cost index for the euro area, the European Union and around 30 European
        countries (quarterly).

        The formula is as follows, with Wage(t-n) the wage a year earlier ($$n = 12$$ months, 4 quarters or 1 year):

        - Wage Growth = Wage / Wage(t-n) - 1
        - Real Wage Growth = (1 + Wage Growth) / (1 + Inflation Rate) - 1

        The inflation rate is the change of the consumer price index on a year earlier (the harmonised index for the
        countries of Eurostat). The result is a decimal (0.04 for 4%).

        A negative real wage growth means pay bought less than a year earlier, the squeeze households feel when
        inflation outruns pay. Both series are changes on the same period a year earlier, so a single month's or quarter's move is
        read against the same period of the year before rather than the one before it.

        For more information, see the following sources:

        - U.S. Bureau of Labor Statistics, Current Employment Statistics - CES (National): https://www.bls.gov/ces/
        - Eurostat, Labour cost index (lci), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/lci_esms.htm

        Also known as: wage inflation, earnings growth, pay growth, real wages, average hourly earnings, labour cost
        index, compensation growth.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Average Hourly Earnings of All Employees, Total Private
          (CES0500000003):
          https://fred.stlouisfed.org/series/CES0500000003
        - U.S. Bureau of Labor Statistics, Average hourly earnings of all employees, total private (CES0500000003):
          https://data.bls.gov/timeseries/CES0500000003
        - Eurostat, Labour cost index, wages and salaries, quarterly data (lc_lci_r2_q, D11):
          https://ec.europa.eu/eurostat/databrowser/view/lc_lci_r2_q/default/table
        - Eurostat, HICP, monthly data (index) (`prc_hicp_minr`):
          https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_minr/default/table
        - Bank for International Settlements, Consumer prices (WS_LONG_CPI):
          https://data.bis.org/topics/CPI
        - U.S. Bureau of Labor Statistics, CPI-U, all items, not seasonally adjusted (CUUR0000SA0):
          https://data.bls.gov/timeseries/CUUR0000SA0

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            measure (str, optional): The wage measure. Options are: "hourly_earnings" (average hourly earnings, the
                United States), "labour_cost" (the labour cost index of wages and salaries, the countries of
                Eurostat). Defaults to "hourly_earnings".
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data, average
                hourly earnings only), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is
                the highest frequency of the measure: monthly for average hourly earnings and quarterly for the labour
                cost index (quarterly when the Economics class was initialized with quarterly=True).
            real (bool, optional): Whether to return the growth after consumer price inflation. Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of monthly and two years of quarterly growth before the
                start date, so a longer window needs an earlier start_date. Defaults to None.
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
            pd.DataFrame: The wage growth as a decimal, a column per country.

        Notes:
        - The BLS API returns about the last three years; with a FRED API key the history from March 2006 comes from
          FRED.
        - Quarterly and yearly wages are the average of their months (or quarters), and the inflation rate is
          averaged to quarters and years from its months, for complete periods only.
        - The two measures of wage growth:
          - Average hourly earnings for the United States: the average hourly earnings of all employees on private
            nonfarm payrolls from the Bureau of Labor Statistics' Current Employment Statistics, monthly and seasonally
            adjusted (series CES0500000003), from March 2006 through FRED. As an average over all employees it moves
            with the mix of jobs: it jumped in 2020 when lower-paid jobs were lost first.
          - The labour cost index for the euro area, the European Union and around 30 European countries: Eurostat's
            index of wages and salaries per hour worked in industry, construction and services (Regulation (EC) No
            450/2003), quarterly, seasonally and calendar adjusted, which keeps the mix of industries fixed.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2026-06-30')

        economics.get_wage_growth(
            countries=['Euro Area', 'Germany', 'Netherlands', 'Spain'], measure='labour_cost', real=True
        )
        ```

        Which returns:

        |        |   Euro Area |   Germany |   Netherlands |   Spain |
        |:-------|------------:|----------:|--------------:|--------:|
        | 2024Q1 |      0.0244 |    0.0382 |        0.027  |  0.0105 |
        | 2024Q2 |      0.0232 |    0.0269 |        0.0275 |  0.0048 |
        | 2024Q3 |      0.0242 |    0.0204 |        0.02   |  0.0232 |
        | 2024Q4 |      0.0213 |    0.02   |        0.0165 |  0.0116 |
        | 2025Q1 |      0.0107 |    0.0047 |        0.0259 |  0.0073 |
        | 2025Q2 |      0.0163 |    0.023  |        0.0312 |  0.0128 |
        | 2025Q3 |      0.0143 |    0.018  |        0.0252 | -0.0052 |
        | 2025Q4 |      0.0143 |    0.0129 |        0.0176 |  0.0045 |
        | 2026Q1 |      0.0126 |    0.0098 |        0.0152 |  0.0212 |
        | 2026Q2 |      0.0014 |    0.0021 |        0.0016 |  0.0062 |
        """
        check_period_type(period)
        check_option("measure", measure, tuple(self.WAGE_MEASURES))
        period = validate_period(
            self._default_period(period, self.WAGE_MEASURES[measure]),
            (
                ["monthly", "quarterly", "yearly"]
                if measure == "hourly_earnings"
                else ["quarterly", "yearly"]
            ),
            (
                "average hourly earnings"
                if measure == "hourly_earnings"
                else "labour cost index"
            ),
        )
        periods_per_year = {"monthly": 12, "quarterly": 4, "yearly": 1}[period]

        if measure == "hourly_earnings":
            # FRED republishes the series in full, so it is used when a key is set; the keyless
            # BLS API returns about the last three years.
            wages = (
                fred_model.get_average_hourly_earnings(
                    buffered_start_date(self._start_date, "quarterly"),
                    self._end_date,
                    self._fred_api_key,
                )
                if self._fred_api_key
                else bls_model.get_average_hourly_earnings()
            )
            wages = average_monthly_index(wages, period)
        else:
            wages = eurostat_model.get_labour_cost_index(
                buffered_start_date(self._start_date, "quarterly"), self._end_date
            )
            if period == "yearly":
                quarters = wages.groupby(wages.index.asfreq("Y"))
                wages = quarters.mean().where(quarters.count() == 4)  # noqa: PLR2004

        wage_growth = change_over_periods(wages, periods_per_year)

        if real and not wage_growth.empty:
            consumer_prices = average_monthly_index(
                self._get_monthly_price_data(
                    "consumer_price_index", list(wage_growth.columns)
                ),
                period,
            )
            inflation_rate = change_over_periods(consumer_prices, periods_per_year)
            shared_countries = wage_growth.columns.intersection(inflation_rate.columns)
            wage_growth = (1 + wage_growth[shared_countries]) / (
                1 + inflation_rate[shared_countries].reindex(wage_growth.index)
            ) - 1

        if (
            measure == "hourly_earnings"
            and not self._fred_api_key
            and wages.first_valid_index() is not None
            and wages.first_valid_index().to_timestamp()
            # The year before the start date, which the first growth compares with (the
            # daily buffer is a little over a year).
            > pd.Timestamp(buffered_start_date(self._start_date, "daily"))
        ):
            logger.warning(
                "Without a FRED API key, the US average hourly earnings start in %s: the keyless BLS API only "
                "returns about the last three years. Set a FRED API key for the history from March 2006.",
                wages.first_valid_index(),
            )

        return finalize_dataset(
            dataset=wage_growth,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Real Wage Growth" if real else "Wage Growth",
            countries=countries,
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

    # The World Development Indicators of the labour force, the ILO modelled estimates.
    LABOUR_FORCE_MEASURES = {
        "participation": ("SL.TLF.CACT.ZS", "labour force participation rate"),
        "employment_to_population": (
            "SL.EMP.TOTL.SP.ZS",
            "employment to population ratio",
        ),
    }

    @handle_errors
    def get_labour_force_participation(
        self,
        countries: list[str] | str | None = None,
        measure: str = "participation",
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
        Get the labour force participation rate or the employment-to-population ratio of a variety of countries: the
        share of the working-age population that works or looks for work, or that works.

        The labour force participation rate is the share of the working-age population that works or looks for work, and
        the employment-to-population ratio the share that works. The unemployment rate only counts the people looking for
        work, so it falls when discouraged job seekers stop looking. These two ratios show the labour supply itself: an
        ageing population lowers participation, and the employment-to-population ratio fell in the United States after
        2008 while the unemployment rate recovered.

        The data is the International Labour Organization's modelled estimates as the World Bank publishes them in the
        World Development Indicators, yearly from 1991 for around 190 countries, for the population aged 15 and over. The
        ILO harmonises national labour force surveys to its definitions and estimates the years and countries without a
        survey, so the figures are comparable across countries. They differ from national figures with other age limits,
        such as the US civilian participation rate of the population aged 16 and over.

        The formula is as follows, with Population the population aged 15 and over:

        - Labour Force Participation Rate = (Employed + Unemployed) / Population
        - Employment to Population Ratio = Employed / Population

        A fall in participation with a steady unemployment rate means people left the labour force rather than that jobs
        were lost, so read the two ratios together with the unemployment rate. The ratios cover people aged 15 and over,
        so an ageing population moves them without any change in behaviour.

        For more information, see the following source:

        - International Labour Organization (2013). Resolution concerning statistics of work, employment and labour
          underutilization. 19th International Conference of Labour Statisticians:
          https://www.ilo.org/resource/resolution-concerning-statistics-work-employment-and-labour-0

        Also known as: participation rate, labor force participation, LFPR, employment rate, employment to population
        ratio, EPOP, labour supply.

        Data source:
        - World Bank, Labor force participation rate, total (% of total population ages 15+, modeled ILO estimate)
          (SL.TLF.CACT.ZS):
          https://data.worldbank.org/indicator/SL.TLF.CACT.ZS
        - World Bank, Employment to population ratio, 15+, total (%, modeled ILO estimate) (SL.EMP.TOTL.SP.ZS):
          https://data.worldbank.org/indicator/SL.EMP.TOTL.SP.ZS

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            measure (str, optional): The measure. Options are: "participation" (the labour force participation rate),
                "employment_to_population" (the employment-to-population ratio). Defaults to "participation".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            trailing (int, optional): The trailing window size to use for summing the data over trailing periods.
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                full history from 1991, so any window fits. Defaults to None.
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
            pd.DataFrame: The rate as a decimal (0.62 for 62%), indexed by year with a column per country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date='2025-12-31')

        economics.get_labour_force_participation(countries=['United States', 'Germany', 'Japan', 'India'])
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |   India |
        |:-----|----------------:|----------:|--------:|--------:|
        | 2018 |          0.6259 |    0.6086 |  0.6145 |  0.5248 |
        | 2019 |          0.6285 |    0.6131 |  0.6201 |  0.5228 |
        | 2020 |          0.6156 |    0.6048 |  0.6195 |  0.5155 |
        | 2021 |          0.615  |    0.604  |  0.6205 |  0.5252 |
        | 2022 |          0.6179 |    0.6084 |  0.625  |  0.5359 |
        | 2023 |          0.6208 |    0.6105 |  0.629  |  0.547  |
        | 2024 |          0.6196 |    0.6092 |  0.633  |  0.5564 |
        | 2025 |          0.617  |    0.6057 |  0.6345 |  0.5566 |
        """
        check_option("measure", measure, tuple(self.LABOUR_FORCE_MEASURES))
        indicator, description = self.LABOUR_FORCE_MEASURES[measure]

        # The World Bank publishes the rates in percent.
        labour_force = world_bank_model.get_indicator(indicator, description) / 100

        return finalize_dataset(
            dataset=labour_force,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name=(
                "Labour Force Participation Rate"
                if measure == "participation"
                else "Employment-to-Population Ratio"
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
    def get_labour_share(
        self,
        countries: list[str] | str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the labour income share of a variety of countries: the part of GDP that goes to labour as wages, salaries
        and the labour income of the self-employed, rather than to capital.

        The labour income share is the part of GDP that goes to labour, as wages, salaries and the labour income of the
        self-employed, rather than to capital. A falling labour share means profits and capital income take a larger part
        of what the economy produces, and a rising one a smaller part.

        Counting the compensation of employees alone understates the labour share where many people are self-employed, so
        the International Labour Organization (ILO) adds the part of the self-employed's mixed income that pays for their
        work, imputed from the earnings of employees with similar characteristics.

        The formula is as follows, with Self Employed Labour Income the labour income of the self-employed:

        - Labour Income Share = (Compensation of Employees + Self Employed Labour Income) / GDP

        The data is the ILO's modelled estimates, yearly from 2004 for around 190 countries, with GDP at basic prices
        less taxes on production. The latest years are estimates the ILO revises.

        The labour share moves with the profit share and wage growth, so read a change alongside them to see where the
        shift went.

        For more information, see the following source:

        - International Labour Organization (2019). "The Global Labour Income Share and Distribution." ILO Department
          of Statistics, Methodological description.

        Also known as: labour share, labor share of income, wage share, factor shares, labour income share.

        Data source:
        - International Labour Organization (ILOSTAT), Labour income share as a percent of GDP, ILO modelled estimates
          (LAP_2GDP_NOC_RT_A):
          https://rplumber.ilo.org/data/indicator/?id=LAP_2GDP_NOC_RT_A&format=.csv

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple moving average).
                Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                full history from 2004, so any window fits. Defaults to None.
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
            pd.DataFrame: The labour income share as a decimal (0.56 for 56% of GDP), indexed by year with a column per
            country.

        Notes:
        - The ILOSTAT indicator is `LAP_2GDP_NOC_RT_A`.
        - Source: ILOSTAT, International Labour Organization, https://ilostat.ilo.org (CC BY 4.0).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date='2024-12-31')

        economics.get_labour_share(countries=['United States', 'Germany', 'Japan', 'Mexico'])
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |   Mexico |
        |:-----|----------------:|----------:|--------:|---------:|
        | 2018 |          0.584  |    0.6219 |  0.5436 |   0.3134 |
        | 2019 |          0.582  |    0.6267 |  0.551  |   0.3218 |
        | 2020 |          0.5909 |    0.6302 |  0.5632 |   0.3383 |
        | 2021 |          0.5793 |    0.6146 |  0.5622 |   0.3448 |
        | 2022 |          0.5616 |    0.6014 |  0.5632 |   0.3546 |
        | 2023 |          0.5538 |    0.6053 |  0.5435 |   0.3641 |
        | 2024 |          0.5545 |    0.6204 |  0.5481 |   0.3778 |
        """
        labour_share = ilo_model.get_labour_income_share()

        return finalize_dataset(
            dataset=labour_share,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Labour Share",
            countries=countries,
            rolling=rolling,
            transform=transform,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_misery_index(
        self,
        countries: list[str] | str | None = None,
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
        Get the Misery Index of a variety of countries: the unemployment rate plus the inflation rate, a gauge of the
        economic discomfort households feel.

        The Misery Index is the unemployment rate plus the inflation rate, a gauge of the economic discomfort households
        feel. Arthur Okun proposed it as a one-number summary of the two evils macroeconomic policy fights, and it answers
        how uncomfortable the economic climate is for the average household. A higher Misery Index indicates a more
        uncomfortable economic climate for the average household, a lower value a more comfortable one.

        The formula for the Misery Index is as follows:

        - Misery Index = Unemployment Rate + Inflation Rate

        Where the unemployment rate is the annual one of the Global Macro Database (or of the OECD as the source), the
        share of the labour force without work and looking for it, and the inflation rate the Global Macro Database's
        annual change in the consumer price index. Both are decimal fractions (0.05 for 5%) whichever source is used, so
        the index is a decimal fraction as well (0.0774 for a Misery Index of 7.74).

        The index rises in stagflation, when unemployment and inflation climb together, and falls when both ease, so it
        summarises how a period or a government's term felt to households. It compares best with the country's own
        history, and across countries with the same definitions of unemployment and inflation.

        For more information, see the following source:

        - Di Tella, R., MacCulloch, R. J. and Oswald, A. J. (2001). "Preferences over Inflation and Unemployment: Evidence
          from Surveys of Happiness." American Economic Review, 91(1), 335-341.

        Also known as: economic discomfort index, Okun's misery index.

        Data source:
        - Global Macro Database, Inflation rate and unemployment rate (infl, unemp):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Infra-annual labour statistics, unemployment rate (DSD_LFS@DF_IALFS_UNE_M, UNE_LF_M):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_LFS%40DF_IALFS_UNE_M&df[ag]=OECD.SDD.TPS

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            gmdb_source (bool | None, optional): Whether to get the unemployment rate from the
                Global Macro Database (GMDB) instead of the OECD. Defaults to None, which falls
                back to the gmdb_source set on the Economics class (True by default).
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
            pd.DataFrame: A DataFrame containing the Misery Index

        Notes:
        - Adding the unemployment rate and the inflation rate in the Misery Index gives them equal weight, but people do
          not feel them equally: Di Tella, MacCulloch and Oswald (2001) find from surveys of happiness that people would
          trade a one percentage point rise in unemployment for about a 1.7 point rise in inflation. Unemployment also
          falls on few people while inflation falls on everyone, which a sum does not show. Deflation lowers the Misery
          Index even when falling prices come with a weak economy, and a low index can hide underemployment, discouraged
          workers who stopped looking, or a sharp rise in housing costs that the consumer price index captures with a lag.
          Unemployment rates follow the ILO definition in most countries but differ in national details, and with the OECD
          as the source the unemployment rate and the inflation rate come from different databases.
        - Close relatives are the unemployment rate, the inflation rate, the Sahm rule, Okun's law and the real interest
          rate.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date='2023-01-01')

        economics.get_misery_index(countries=['United States', 'Germany', 'Japan'])
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |
        |:-----|----------------:|----------:|--------:|
        | 2018 |          0.0633 |    0.051  |  0.0341 |
        | 2019 |          0.0549 |    0.0433 |  0.0284 |
        | 2020 |          0.0935 |    0.0399 |  0.0279 |
        | 2021 |          0.1003 |    0.0681 |  0.0256 |
        | 2022 |          0.1164 |    0.1181 |  0.0511 |
        | 2023 |          0.0775 |    0.091  |  0.0582 |
        """
        gmdb_source = gmdb_source if gmdb_source is not None else self._gmdb_source

        if gmdb_source:
            unemployment_rate = gmdb_model.get_unemployment_rate(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            unemployment_rate = oecd_model.get_unemployment_rate(
                period="yearly", start_date=self._start_date, end_date=self._end_date
            )

        inflation_rate = gmdb_model.get_inflation_rate(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        misery_index = unemployment_rate + inflation_rate

        return finalize_dataset(
            dataset=misery_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Misery Index",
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
    def get_labour_productivity(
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
        Get the labour productivity of a variety of countries: the GDP produced per hour worked.

        Labour productivity is the GDP produced per hour worked. It measures how efficiently labour input is combined
        with other factors of production and used in the production process, where labour input is the total hours worked
        of all persons engaged in production. It only partially reflects the productivity of labour in terms of the
        personal capacities of workers or the intensity of their effort: the ratio between output and labour input
        depends to a large degree on the presence and use of other inputs, such as capital, intermediate inputs,
        technical, organisational and efficiency change, and economies of scale.

        The formula is as follows:

        - Labour Productivity = Real GDP / Total Hours Worked

        The OECD publishes it yearly for the total economy, as a level in US dollars per hour worked at constant prices
        (referenced to 2020), converted with Purchasing Power Parities (PPPs) so that it is comparable across countries.
        A value of 61.36 means 61.36 PPP-converted US dollars of GDP produced per hour worked.

        For more information, see the following source:

        - OECD, GDP per hour worked: https://www.oecd.org/en/data/indicators/gdp-per-hour-worked.html

        Also known as: labor productivity, GDP per hour worked, output per hour.

        Data source:
        - OECD, Productivity database, GDP per hour worked (DSD_PDB@DF_PDB, GDPHRS):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_PDB%40DF_PDB&df[ag]=OECD.SDD.TPS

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
            pd.DataFrame: A DataFrame containing the Labour Productivity.

        Notes:
        - The level is the OECD's own figure (the source's calculation).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(end_date="2025-12-31")

        economics.get_labour_productivity(countries=['Bulgaria', 'Croatia', 'Spain'])
        ```

        Which returns:

        |      |   Bulgaria |   Croatia |   Spain |
        |:-----|-----------:|----------:|--------:|
        | 2016 |    28.0515 |   37.5651 | 60.3429 |
        | 2017 |    28.3199 |   37.9134 | 60.7889 |
        | 2018 |    28.9871 |   38.9686 | 60.7456 |
        | 2019 |    30.5046 |   39.5761 | 60.8858 |
        | 2020 |    30.7971 |   37.1191 | 60.9134 |
        | 2021 |    32.9483 |   41.2317 | 60.6022 |
        | 2022 |    33.9708 |   43.6926 | 61.3551 |
        | 2023 |    33.3439 |   44.313  | 61.2281 |
        | 2024 |    34.8229 |   43.9879 | 61.9601 |
        | 2025 |            |   45.0352 | 62.42   |
        """
        labour_productivity = oecd_model.get_labour_productivity(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=labour_productivity,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Labour Productivity",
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
    def get_unit_labour_costs(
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
        Get the unit labour costs of a variety of countries: what an economy pays its employees per unit of output, a
        measure of cost pressure and competitiveness.

        Unit labour costs are the average cost of labour per unit of output: what an economy pays its employees for
        producing one unit of real GDP. They link wages to labour productivity: pay rising faster than output per hour
        worked raises unit labour costs, which firms either pass on in prices or absorb in their margins.
        That makes them a measure of domestic cost pressure and, compared between countries, of cost competitiveness; the
        European Union's macroeconomic imbalance procedure, for example, watches their growth over three years.

        The OECD compiles them for the total economy, employment based, from the national accounts: the compensation of
        employees per employee divided by real GDP per person employed (OECD Compendium of Productivity Indicators).

        The formula is as follows:

        - Unit Labour Costs = (Compensation of Employees / Employees) / (Real GDP / Total Employment)

        They are published quarterly, seasonally adjusted, as an index with 2015 = 100 in national currency.

        Compare the growth of unit labour costs rather than their level between countries. The growth over a lag of 4
        gives the change on the same quarter a year earlier as a decimal.

        Also known as: unit labor costs, ULC, labour cost per unit of output.

        Data source:
        - OECD, Unit labour costs, quarterly (DSD_PDB@DF_PDB_ULC_Q, ULCE):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_PDB%40DF_PDB_ULC_Q&df[ag]=OECD.SDD.TPS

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
            pd.DataFrame: A DataFrame containing the Unit Labour Costs (index, 2015 = 100).

        Notes:
        - The index is the OECD's own figure (the source's calculation).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2026-09-30')

        economics.get_unit_labour_costs(
            countries=['United States', 'Germany', 'Japan', 'United Kingdom']
        )
        ```

        Which returns:

        |        |   United States |   Germany |   Japan |   United Kingdom |
        |:-------|----------------:|----------:|--------:|-----------------:|
        | 2024Q1 |         123.636 |   130.876 | 110.592 |          129.865 |
        | 2024Q2 |         124.092 |   132.198 | 112.014 |          130.988 |
        | 2024Q3 |         124.5   |   133.416 | 112.228 |          133.209 |
        | 2024Q4 |         125.343 |   134.974 | 112.874 |          136.223 |
        | 2025Q1 |         127.233 |   136.405 | 112.925 |          137.779 |
        | 2025Q2 |         126.863 |   137.912 | 113.68  |          138.804 |
        | 2025Q3 |         127.209 |   139.548 | 115.082 |          141.405 |
        | 2025Q4 |         127.89  |   140.455 | 115.908 |          142.565 |
        | 2026Q1 |         128.219 |   140.494 | 116.313 |          145.51  |
        | 2026Q2 |         128.821 |   141.639 | 118.368 |                  |
        """
        unit_labour_costs = oecd_model.get_unit_labour_costs(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=unit_labour_costs,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Unit Labour Costs",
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
    def get_income_inequality(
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
        Get the income inequality of a variety of countries: how unevenly household disposable income is spread across
        the population.

        Income inequality describes how unevenly household disposable income is spread across the population, measured
        here with the Gini coefficient. It answers whether the income an economy generates is shared broadly or
        concentrated in few hands, after the government's taxes and cash transfers.

        The Gini coefficient, introduced by Gini (1912), compares the cumulative proportions of the population with the
        cumulative proportions of income they receive: plotted against each other they give the Lorenz curve, which runs
        along the diagonal under perfect equality.

        The formula for the Gini coefficient is as follows:

        - Gini Coefficient = A / (A + B)

        Where A is the area between the diagonal of perfect equality and the Lorenz curve, and B the area below the Lorenz
        curve. It ranges from 0 in the case of perfect equality to 1 in the case of perfect inequality. The OECD publishes
        it in its Income Distribution Database per country, yearly, for the total population, on its income definition in
        use since 2012.

        A higher Gini means a more unequal distribution of disposable income. Comparing it with the Gini before taxes and
        transfers shows how much the government redistributes, and it compares best with the country's own history and
        with countries of a similar income level and welfare system.

        For more information, see the following sources:

        - OECD, Income inequality: https://www.oecd.org/en/data/indicators/income-inequality.html
        - OECD (2013). OECD Framework for Statistics on the Distribution of Household Income, Consumption and Wealth. OECD
          Publishing, Paris.
        - Gini, C. (1912). Variabilità e mutabilità. Tipografia di Paolo Cuppini, Bologna.
        - Atkinson, A. B. (1970). "On the Measurement of Inequality." Journal of Economic Theory, 2(3), 244-263.

        Also known as: Gini coefficient, income distribution.

        Data source:
        - OECD, Income Distribution Database, Gini coefficient of disposable income (DSD_WISE_IDD@DF_IDD, INC_DISP_GINI):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_WISE_IDD%40DF_IDD&df[ag]=OECD.WISE.INE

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
            pd.DataFrame: A DataFrame containing the Income Inequality.

        Notes:
        - The other inequality measures published alongside the Gini coefficient in the same dataflow (the P90/P10,
          P90/P50 and P50/P10 decile ratios, the Palma ratio and the S80/S20 quintile share) are not returned.
        - One number cannot rank every distribution: when two Lorenz curves cross, one country can be more unequal at
          the bottom and less at the top, and Atkinson (1970) shows that the ranking then depends on how much weight a
          measure gives to each part of the distribution. The Gini reacts most to changes in the middle and less to the
          very top, which household surveys also capture poorly, as the richest households are rarely sampled and often
          underreport. Income leaves out wealth, imputed rent and public services such as health care and education, and
          the figures come from surveys and registers with different methods and years across countries, often with a
          lag of two or more years.
        - Close relatives are the poverty rate, the labour share, the real GDP per capita and the household savings
          rate.
        - For the Gini coefficient, income is household disposable income in a particular year: earnings, self-employment
          and capital income and public cash transfers, less the income taxes and social security contributions households
          pay. The income of a household is attributed to each of its members, with an adjustment for the different needs
          of households of different sizes (the OECD divides by the square root of the number of members).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2013-01-01', end_date='2021-12-31')

        economics.get_income_inequality(countries=['United States', 'Germany', 'Japan'])
        ```

        Which returns:

        |      |   United States |   Germany |   Japan |
        |:-----|----------------:|----------:|--------:|
        | 2013 |          0.396  |    0.2922 |         |
        | 2014 |          0.3938 |    0.2887 |         |
        | 2015 |          0.3896 |    0.2932 |         |
        | 2016 |          0.3912 |    0.2944 |         |
        | 2017 |          0.3899 |    0.2892 |         |
        | 2018 |          0.3927 |    0.2893 |   0.334 |
        | 2019 |          0.3949 |    0.2959 |         |
        | 2020 |          0.3773 |    0.3026 |         |
        | 2021 |          0.3752 |    0.3125 |   0.338 |
        """
        income_inequality = oecd_model.get_income_inequality(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=income_inequality,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Income Inequality",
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
    def get_population_statistics(
        self,
        countries: list[str] | str | None = None,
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
        Get the population statistics of a variety of countries: the number of people who usually live in a country
        and how it grows.

        The population of a country is the number of people who usually live in it. Nationals who are abroad only for a
        while count, as do foreigners who have settled in the country and displaced persons living there; the country's
        own armed forces, diplomats and merchant seamen abroad count at home, while foreign armed forces, foreign
        diplomats and foreigners on a short stay do not. Its growth is the yearly change from births, deaths and net
        migration.

        Population is the denominator of every per-person measure, such as GDP per capita, so a fast-growing population
        needs faster GDP growth for incomes to rise. Its growth and age structure shape the labour force, potential
        growth and the demand for housing, pensions and health care, and they change slowly, so the series is read over
        decades rather than years.

        The Global Macro Database (GMDB) publishes a single total population series per country, in millions of people.
        The OECD breaks the total down by gender, with a Population, Men and Women series for each country, as a plain
        count of persons. Both are annual.

        For more information, see the following source:

        - OECD, Population: https://www.oecd.org/en/data/indicators/population.html

        Also known as: total population, resident population.

        Data source:
        - Global Macro Database, Population (pop):
          https://www.globalmacrodata.com/documentation.html
        - OECD, Historical population data (DSD_POPULATION@DF_POP_HIST, POP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_POPULATION%40DF_POP_HIST&df[ag]=OECD.ELS.SAE

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            gmdb_source (bool | None, optional): Whether to get the data from the Global Macro Database (GMDB).
                Defaults to None, which falls back to the gmdb_source set on the Economics class (True by default).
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
            pd.DataFrame: A DataFrame containing the Population Statistics.

        Notes:
        - By default the data comes from the GMDB. The OECD source uses the historical (observed) series rather than
          its projections.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2010-01-01', end_date='2019-01-01')

        economics.get_population_statistics(countries='Japan')
        ```

        Which returns:

        |      |   Japan |
        |:-----|--------:|
        | 2010 | 128.043 |
        | 2011 | 127.831 |
        | 2012 | 127.552 |
        | 2013 | 127.333 |
        | 2014 | 127.262 |
        | 2015 | 127.11  |
        | 2016 | 126.933 |
        | 2017 | 126.706 |
        | 2018 | 126.443 |
        | 2019 | 126.167 |
        """
        gmdb_source = gmdb_source if gmdb_source is not None else self._gmdb_source

        if gmdb_source:

            population_statistics_df = gmdb_model.get_population(
                gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
            )
        else:
            population_statistics = {}

            population_statistics["Population"] = oecd_model.get_population(
                start_date=self._start_date, end_date=self._end_date
            )
            population_statistics["Men"] = oecd_model.get_population(
                gender="men", start_date=self._start_date, end_date=self._end_date
            )
            population_statistics["Women"] = oecd_model.get_population(
                gender="women", start_date=self._start_date, end_date=self._end_date
            )

            population_statistics_df = pd.concat(population_statistics, axis=0).unstack(
                level=0
            )

        return finalize_dataset(
            dataset=population_statistics_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Population Statistics",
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
    def get_under_five_mortality_rate(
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
        Get the under-five mortality rate of a variety of countries: the deaths of children before their fifth birthday, per
        1,000 live births.

        The under-five mortality rate is the probability that a child born in a year dies before reaching the age of five,
        per 1,000 live births. It is the main indicator of child survival (Sustainable Development Goal 3.2, which asks
        for a rate of at most 25 per 1,000 in every country by 2030) and reflects the state of health care, nutrition,
        sanitation and income: it falls fast as a country develops, and its level is one of the clearest differences
        between rich and poor countries.

        The figures are modelled estimates of the United Nations Inter-agency Group for Child Mortality Estimation, which
        combines the household surveys, censuses and registration data of each country into a smooth series with an
        uncertainty range, so the latest years are projections of the trend where new data is missing and the figures are
        revised with every release. The rate is published for both sexes together.

        A lower under-five mortality rate means more children survive to their fifth birthday, and a fall of the
        same number of deaths is a far larger step where the rate is already low. Compare countries at a similar
        income, and do not read a small yearly change in the modelled figures as a measured one.

        Close relatives are the maternal mortality ratio, the life tables and the poverty rate.

        For more information, see the following sources:

        - United Nations Inter-agency Group for Child Mortality Estimation (UN IGME), Levels and Trends in Child Mortality: https://childmortality.org
        - United Nations Statistics Division, SDG indicator 3.2.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-03-02-01.pdf

        Also known as: child mortality, infant mortality, U5MR, child survival.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series SH_DYN_MORT (SDG indicator 3.2.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Under-Five Mortality Rate.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The rate is in deaths per 1,000 live births, as published, for both sexes.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2023-12-31")

        economics.get_under_five_mortality_rate(countries=['Netherlands', 'United States', 'Vietnam'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   Vietnam |
        |:-----|--------------:|----------------:|----------:|
        | 2010 |        4.4442 |          7.3059 |   23.1132 |
        | 2011 |        4.3328 |          7.1665 |   22.8129 |
        | 2012 |        4.2428 |          7.0423 |   22.5459 |
        | 2013 |        4.1713 |          6.9345 |   22.2512 |
        | 2014 |        4.1168 |          6.839  |   21.9513 |
        | 2015 |        4.0785 |          6.7529 |   21.6353 |
        | 2016 |        4.055  |          6.6741 |   21.2857 |
        | 2017 |        4.0421 |          6.6023 |   20.8883 |
        | 2018 |        4.0321 |          6.54   |   20.4683 |
        | 2019 |        4.0209 |          6.4939 |   20.0095 |
        | 2020 |        4.0048 |          6.4699 |   19.4923 |
        | 2021 |        3.982  |          6.465  |   18.9442 |
        | 2022 |        3.9532 |          6.4733 |   18.3796 |
        | 2023 |        3.9202 |          6.4826 |   17.8254 |
        """
        under_five_mortality_rate_df = un_sdg_model.get_under_five_mortality_rate(
            countries=countries
        )

        return finalize_dataset(
            dataset=under_five_mortality_rate_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Under-Five Mortality Rate",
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
    def get_maternal_mortality_ratio(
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
        Get the maternal mortality ratio of a variety of countries: the deaths of women from pregnancy and childbirth, per
        100,000 live births.

        The maternal mortality ratio is the number of women who die from pregnancy-related causes during pregnancy or
        within 42 days of its end, per 100,000 live births. It measures the safety of childbirth and so the reach and
        quality of health care for women (Sustainable Development Goal 3.1, which asks for fewer than 70 per 100,000 live
        births in every country by 2030).

        The formula is as follows:

        - Maternal Mortality Ratio = Maternal Deaths / Live Births * 100000

        The figures are modelled estimates of the United Nations Maternal Mortality Estimation Inter-Agency Group (the
        World Health Organization, UNICEF, UNFPA, the World Bank Group and the United Nations Population Division),
        which adjusts for the underreporting and misclassification of maternal deaths in civil registration. They are
        revised with each round and the ratio of a country with few births moves strongly from year to year.

        A higher maternal mortality ratio means childbirth is more dangerous, which points to weak access to skilled
        care. Read the trend over several years rather than one year, above all for a country with few births.

        Close relatives are the under-five mortality rate, the life tables and the poverty rate.

        For more information, see the following sources:

        - World Health Organization, Trends in maternal mortality 2000 to 2023: https://www.who.int/publications/i/item/9789240108462
        - United Nations Statistics Division, SDG indicator 3.1.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-03-01-01.pdf

        Also known as: maternal deaths, MMR, childbirth mortality.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series SH_STA_MORT (SDG indicator 3.1.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Maternal Mortality Ratio.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The ratio is in deaths per 100,000 live births, as published.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2022-12-31")

        economics.get_maternal_mortality_ratio(countries=['Netherlands', 'United States', 'Vietnam'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   Vietnam |
        |:-----|--------------:|----------------:|----------:|
        | 2010 |        6.4446 |         14.5839 |   62.3189 |
        | 2011 |        6.5866 |         15.3436 |   61.0552 |
        | 2012 |        6.0639 |         15.6815 |   60.4216 |
        | 2013 |        5.6158 |         16.0628 |   59.6567 |
        | 2014 |        5.4729 |         16.5358 |   59.0146 |
        | 2015 |        5.1286 |         17.0217 |   57.6287 |
        | 2016 |        5.2649 |         17.7895 |   56.0467 |
        | 2017 |        5.0108 |         17.8565 |   54.7343 |
        | 2018 |        4.7895 |         17.5501 |   53.1889 |
        | 2019 |        4.814  |         17.519  |   52.2033 |
        | 2020 |        3.8157 |         22.4582 |   51.3338 |
        | 2021 |        4.9279 |         31.2146 |   52.2359 |
        | 2022 |        4.4097 |         20.0367 |   49.1046 |
        """
        maternal_mortality_ratio_df = un_sdg_model.get_maternal_mortality_ratio(
            countries=countries
        )

        return finalize_dataset(
            dataset=maternal_mortality_ratio_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Maternal Mortality Ratio",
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
    def get_women_in_parliament(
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
        Get the share of women in parliament of a variety of countries: the seats of the national parliament that women hold.

        The proportion of seats held by women in national parliaments is the number of seats held by women over the total
        number of seats, on 1 February of the year (Sustainable Development Goal 5.5.1). It is the standard measure of
        the political representation of women, and tracks wider differences in the position of women in society and in
        the economy.

        The formula is as follows:

        - Women in Parliament = Seats Held by Women / Total Number of Seats

        For a parliament with two chambers the figure covers the lower chamber, or the single chamber, as the
        Inter-Parliamentary Union reports it. A quota system raises the share quickly, so the level reflects the rules of
        the electoral system as much as the attitudes of voters, and it can fall in the year of an election.

        Close relatives are the labour force participation, the labour share and the income inequality.

        For more information, see the following sources:

        - Inter-Parliamentary Union, Women in national parliaments: https://data.ipu.org/women-ranking
        - United Nations Statistics Division, SDG indicator 5.5.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-05-05-01a.pdf

        Also known as: female representation, women in politics, gender parity in parliament.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series SG_GEN_PARL (SDG indicator 5.5.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Women in Parliament.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The figure is the share of the seats on 1 February of each year, as the Inter-Parliamentary Union reports it.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2024-12-31")

        economics.get_women_in_parliament(countries=['Netherlands', 'United States', 'Vietnam'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   Vietnam |
        |:-----|--------------:|----------------:|----------:|
        | 2015 |        0.3733 |          0.1935 |    0.243  |
        | 2016 |        0.3733 |          0.1935 |    0.243  |
        | 2017 |        0.38   |          0.1908 |    0.2672 |
        | 2018 |        0.36   |          0.1949 |    0.2672 |
        | 2019 |        0.3133 |          0.2356 |    0.2672 |
        | 2020 |        0.3333 |          0.2343 |    0.2672 |
        | 2021 |        0.3333 |          0.2725 |    0.2672 |
        | 2022 |        0.4067 |          0.2771 |    0.3026 |
        | 2023 |        0.4067 |          0.2943 |    0.3026 |
        | 2024 |        0.3867 |          0.291  |    0.3063 |
        """
        women_in_parliament_df = un_sdg_model.get_women_in_parliament(
            countries=countries
        )

        return finalize_dataset(
            dataset=women_in_parliament_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Women in Parliament",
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
    def get_internet_usage(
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
        Get the internet usage of a variety of countries: the share of the population that uses the internet.

        The proportion of individuals using the internet is the number of people who used the internet in the last three
        months over the population (Sustainable Development Goal 17.8.1; the International Telecommunication Union is its
        custodian). It measures the digital reach of an economy, and with it the market for online services and the
        access to information and finance.

        The formula is as follows:

        - Internet Usage = Individuals Using the Internet / Population

        The estimate comes from household surveys, which most countries run only every few years, so the years between
        them and the latest years are modelled and the figure is revised when a new survey arrives. The internet can be
        accessed from any device, so the measure includes mobile use.

        A higher share of internet users means more of the population can be reached online, with less room left for
        the number of users to grow. It counts any use in the last three months, so it does not say how good or
        affordable the connection is.

        Close relatives are the labour productivity, the education completion rate and the electricity access.

        For more information, see the following sources:

        - International Telecommunication Union, Measuring digital development: https://www.itu.int/en/ITU-D/Statistics/Pages/default.aspx
        - United Nations Statistics Division, SDG indicator 17.8.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-17-08-01.pdf

        Also known as: internet penetration, internet users, digital access, online population.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series IT_USE_ii99 (SDG indicator 17.8.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Internet Usage.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The share is the publisher's own figure for both sexes, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2024-12-31")

        economics.get_internet_usage(countries=['Netherlands', 'United States', 'Vietnam'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   Vietnam |
        |:-----|--------------:|----------------:|----------:|
        | 2015 |         0.917 |           0.746 |     0.45  |
        | 2016 |         0.904 |           0.855 |     0.53  |
        | 2017 |         0.932 |           0.873 |     0.581 |
        | 2018 |         0.919 |           0.885 |     0.698 |
        | 2019 |         0.933 |           0.894 |     0.687 |
        | 2020 |         0.913 |           0.903 |     0.703 |
        | 2021 |         0.921 |           0.913 |     0.742 |
        | 2022 |         0.925 |           0.927 |     0.786 |
        | 2023 |         0.97  |           0.935 |     0.781 |
        | 2024 |         0.97  |           0.947 |     0.842 |
        """
        internet_usage_df = un_sdg_model.get_internet_usage(countries=countries)

        return finalize_dataset(
            dataset=internet_usage_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Internet Usage",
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
    def get_homicide_rate(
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
        Get the homicide rate of a variety of countries: the victims of intentional homicide per 100,000 people.

        The intentional homicide rate is the number of victims of the unlawful death inflicted on a person with the intent
        to cause death or serious injury, per 100,000 people (Sustainable Development Goal 16.1.1; the United Nations
        Office on Drugs and Crime is its custodian). It is the best-measured indicator of violence and a proxy for
        security and the rule of law, which investors weigh in the risk of a country.

        The formula is as follows:

        - Homicide Rate = Victims of Intentional Homicide / Population * 100000

        The figures come from the criminal justice or public health records of the countries, which classify homicide in
        different ways, and a country with few homicides shows a rate that moves with a handful of cases. A country that
        does not report to the United Nations Office on Drugs and Crime has no value.

        Close relatives are the poverty rate, the income inequality and the unemployment rate.

        For more information, see the following sources:

        - United Nations Office on Drugs and Crime, Global Study on Homicide: https://www.unodc.org/unodc/en/data-and-analysis/global-study-on-homicide.html
        - United Nations Statistics Division, SDG indicator 16.1.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-16-01-01.pdf

        Also known as: murder rate, violent crime, intentional homicide.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series VC_IHR_PSRC (SDG indicator 16.1.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Homicide Rate.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The rate is in victims per 100,000 people, as published, for both sexes.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_homicide_rate(countries=['Netherlands', 'Germany', 'Brazil'])
        ```

        Which returns:

        |      |   Netherlands |   Germany |   Brazil |
        |:-----|--------------:|----------:|---------:|
        | 2015 |          0.61 |      0.83 |    28.85 |
        | 2016 |          0.55 |      1.16 |    30.12 |
        | 2017 |          0.76 |      0.98 |    31.16 |
        | 2018 |          0.57 |      0.95 |    27.16 |
        | 2019 |          0.71 |      0.75 |    21.24 |
        | 2020 |          0.69 |      0.94 |    22.87 |
        | 2021 |          0.71 |      0.83 |    21.74 |
        | 2022 |          0.8  |      0.82 |    21.1  |
        | 2023 |          0.69 |      0.91 |    20.58 |
        """
        homicide_rate_df = un_sdg_model.get_homicide_rate(countries=countries)

        return finalize_dataset(
            dataset=homicide_rate_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Homicide Rate",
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
    def get_education_completion_rate(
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
        level: str = "upper_secondary",
    ):
        """
        Get the education completion rate of a variety of countries: the share of young people who finish primary, lower
        secondary or upper secondary school.

        The completion rate is the share of children and young people three to five years older than the intended age of
        entry into the last grade of a level who have completed that level (Sustainable Development Goal 4.1.2; the
        UNESCO Institute for Statistics is its custodian). It measures how many people finish school rather than only how
        many enrol, and so the human capital of the future labour force.

        The formula is as follows:

        - Completion Rate = Completers / Age Group Population

        The figure comes from household and labour force surveys, so many countries have a value only for the survey years.
        It covers both sexes, all areas and all wealth groups together; the
        rate can exceed the share who finish on time, because the age group sits three to five years above the intended
        age.

        Close relatives are the labour force participation, the labour productivity and the poverty rate.

        For more information, see the following sources:

        - UNESCO Institute for Statistics, SDG 4 data and indicators: https://uis.unesco.org
        - United Nations Statistics Division, SDG indicator 4.1.2 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-04-01-02.pdf

        Also known as: school completion, graduation rate, educational attainment, schooling.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series SE_TOT_CPLR (SDG indicator 4.1.2): https://unstats.un.org/sdgs/dataportal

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
            level (str, optional): The education level. Options are: "primary" (primary education), "lower_secondary"
                (lower secondary education), "upper_secondary" (upper secondary education). Defaults to "upper_secondary".

        Returns:
            pd.DataFrame: A DataFrame containing the Education Completion Rate.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The rate is the publisher's own figure for both sexes, all areas and all wealth quintiles, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2023-12-31")

        economics.get_education_completion_rate(countries=['United States', 'Vietnam', 'Brazil'])
        ```

        Which returns:

        |      |   United States |   Vietnam |   Brazil |
        |:-----|----------------:|----------:|---------:|
        | 2010 |          0.9012 |           |          |
        | 2011 |                 |    0.4839 |    0.587 |
        | 2012 |                 |           |    0.586 |
        | 2013 |          0.9153 |           |    0.601 |
        | 2014 |                 |    0.5511 |    0.611 |
        | 2015 |          0.9299 |           |    0.633 |
        | 2016 |          0.9359 |           |    0.64  |
        | 2017 |          0.9396 |           |    0.642 |
        | 2018 |          0.9264 |           |    0.663 |
        | 2019 |          0.934  |           |    0.693 |
        | 2020 |          0.9504 |           |    0.73  |
        | 2021 |          0.9458 |    0.5789 |    0.734 |
        | 2022 |          0.9254 |           |    0.735 |
        | 2023 |          0.9285 |           |    0.737 |
        """
        education_completion_rate_df = un_sdg_model.get_education_completion_rate(
            countries=countries, level=level
        )

        return finalize_dataset(
            dataset=education_completion_rate_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Education Completion Rate",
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
    def get_poverty_rate(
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
        Get the poverty rate of a variety of countries: the share of people whose income falls below the poverty line.

        The poverty rate is the share of people whose income falls below the poverty line, taken as half the median
        household disposable income of the total population. It answers how many people live with an income far below what
        is usual in their own country, a relative measure of poverty rather than one of absolute deprivation.

        Disposable income is the household's earnings, self-employment and capital income and public cash transfers,
        less the income taxes and social security contributions it pays. Each household's income is divided by the
        square root of the number of its members, the OECD's equivalence scale, so that households of different sizes
        compare, and every member counts as a person with that income. The rate is a decimal fraction of the population
        (0.1808 for 18.08%).

        The OECD publishes the poverty rate in its Income Distribution Database, yearly, after taxes and transfers, for
        the total population and on the OECD's income definition in use since 2012.

        A higher rate means more people fall far behind the middle of the income distribution, which taxes and transfers
        can narrow; comparing it with the rate before taxes and transfers shows how much the welfare state reduces
        poverty. The rate compares best with the country's own history and with countries of a similar income level,
        alongside the income inequality, which describes the whole distribution rather than its lower part.

        For more information, see the following sources:

        - OECD, Poverty rate: https://www.oecd.org/en/data/indicators/poverty-rate.html
        - OECD (2013). OECD Framework for Statistics on the Distribution of Household Income, Consumption and Wealth. OECD
          Publishing, Paris.
        - Foster, J., Greer, J. and Thorbecke, E. (1984). "A Class of Decomposable Poverty Measures." Econometrica, 52(3),
          761-766.

        Also known as: poverty rate, income poverty.

        Data source:
        - OECD, Income Distribution Database, poverty rate after taxes and transfers (DSD_WISE_IDD@DF_IDD, PR_INC_DISP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_WISE_IDD%40DF_IDD&df[ag]=OECD.WISE.INE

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
            pd.DataFrame: A DataFrame containing the Poverty Rates.

        Notes:
        - Because the poverty line moves with the median, the rate is about distance rather than hardship: if all
          incomes rise or fall in step it does not change, and in a recession that lowers the median it can fall while
          the poor are no better off. Two countries with the same poverty rate may still differ in the relative income
          level of the poor, since the rate counts heads below the line and not how far below they are; Foster, Greer
          and Thorbecke (1984) define the poverty gap measures that capture that depth. Income leaves out wealth,
          imputed rent and public services such as health care and education, which matter most for low-income
          households. The figures come from household surveys and tax records with different years and methods across
          countries, often with a lag of two or more years and not for every year, and Eurostat's line at 60% of the
          median gives materially higher rates.
        - Close relatives are the income inequality, the unemployment rate, the household savings rate and the misery
          index.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2012-01-01', end_date='2020-01-01')

        economics.get_poverty_rate(countries='Portugal')
        ```

        Which returns:

        |      |   Portugal |
        |:-----|-----------:|
        | 2012 |     0.1295 |
        | 2013 |     0.135  |
        | 2014 |     0.135  |
        | 2015 |     0.1255 |
        | 2016 |     0.1246 |
        | 2017 |     0.1067 |
        | 2018 |     0.1038 |
        | 2019 |     0.1058 |
        | 2020 |     0.1279 |
        """
        poverty_rate = oecd_model.get_poverty_rate(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=poverty_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Poverty Rate",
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
    def get_nonfarm_payrolls(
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
        Get the total nonfarm payroll employment of the United States from the Bureau of Labor Statistics: the number
        of jobs outside farming, the headline jobs figure.

        Nonfarm payrolls are the number of paid jobs in the United States outside farming, in private businesses,
        non-profit organisations and government. They answer how many jobs the economy has and, from one month to the
        next, how many it adds or loses, the most closely followed figure of the monthly employment report.

        The Bureau of Labor Statistics estimates them in its Current Employment Statistics survey of businesses and
        government agencies, counting everyone on a payroll for any part of the pay period that includes the 12th of the
        month. The series is the monthly level of employment in thousands of jobs, seasonally adjusted, so 156857 means
        156.857 million jobs. It is not the monthly change the headline "jobs added" number refers to; the growth gives
        that change.

        Payrolls rise in expansions and fall in recessions, and they are one of the monthly indicators the NBER's Business
        Cycle Dating Committee dates recessions from. The monthly change compares best with its own recent average, with
        the growth of the labour force (which sets how many jobs an economy needs to add to keep unemployment steady) and
        with the household survey, which counts employed people rather than jobs.

        For more information, see the following sources:

        - U.S. Bureau of Labor Statistics, Handbook of Methods, Current Employment Statistics:
          https://www.bls.gov/opub/hom/ces/home.htm
        - National Bureau of Economic Research, Business Cycle Dating Procedure: Frequently Asked Questions:
          https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions

        Also known as: NFP, nonfarm employment, the "jobs report".

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), All Employees, Total Nonfarm (PAYEMS):
          https://fred.stlouisfed.org/series/PAYEMS
        - U.S. Bureau of Labor Statistics, All employees, total nonfarm, seasonally adjusted (CES0000000001):
          https://data.bls.gov/timeseries/CES0000000001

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
            pd.DataFrame: A single-column ("United States") DataFrame of nonfarm payroll
            employment, in thousands of persons.

        Notes:
        - Without a FRED API key the data comes from the Bureau of Labor Statistics' API, which gives the same
          figures but only for about the last three years. The full history, from 1939, comes from FRED when a FRED
          API key is set on the Economics class.
        - The nonfarm payroll count excludes proprietors, the unincorporated self-employed, unpaid volunteers, farm
          employees and private household employees.
        - FRED republishes the series from 1939; without a FRED key the BLS gives about the last three years.
        - The nonfarm payroll series counts jobs, not people, so someone with two jobs counts twice, and it misses the
          self-employed and gig workers. The first estimate for a month is revised in each of the two following months as
          more businesses report, and once a year the level is benchmarked to the near-complete count of jobs from
          unemployment insurance tax records, which can move it noticeably. Jobs at businesses that open or close between
          samples are estimated with a model, which errs most at turning points. Strikes, storms and the timing of the
          survey week can shift a month, and the monthly change carries a sampling error that the BLS publishes with its
          estimates, so single months say less than a trend.
        - Close relatives are the household survey, the unemployment rate, the initial and continuing jobless claims, the
          recession indicator, the Sahm rule and the wage growth.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            fred_api_key='FRED_API_KEY',
            end_date="2025-12-31",
        )

        economics.get_nonfarm_payrolls()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |          158472 |
        | 2025-09-01 |          158548 |
        | 2025-10-01 |          158408 |
        | 2025-11-01 |          158449 |
        | 2025-12-01 |          158432 |
        """
        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise.
        nonfarm_payrolls = (
            fred_model.get_nonfarm_payrolls(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else bls_model.get_nonfarm_payrolls()
        )

        if (
            not self._fred_api_key
            and not nonfarm_payrolls.empty
            and nonfarm_payrolls.index.min().to_timestamp()
            > pd.Timestamp(self._start_date)
        ):
            logger.warning(
                "Without a FRED API key, nonfarm payrolls start in %s: the keyless BLS API "
                "only returns about the last three years. Set a FRED API key for the "
                "history from 1939.",
                nonfarm_payrolls.index.min().strftime("%Y-%m"),
            )

        return finalize_dataset(
            dataset=nonfarm_payrolls,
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
    def get_household_survey(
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
        Get the levels of the US household survey from the Bureau of Labor Statistics: how many people are in the
        labour force, employed, unemployed and outside the labour force each month.

        The household survey of the Bureau of Labor Statistics (the Current Population Survey) asks about 60,000
        households each month about the work of everyone aged 16 and over. Its levels count how many people are in the
        labour force, employed, unemployed and outside the labour force, from 1948. The labour force is the employed plus
        the unemployed, and the unemployment rate is the unemployed divided by the labour force.

        The survey is the source of the unemployment rate, while nonfarm payrolls come from a
        separate survey of employers, so the two employment counts can move apart in a month. The levels show what lies
        behind a change in the unemployment rate: a fall can come from more people employed or from fewer people looking
        for work, who then count as outside the labour force.

        The levels are in thousands of persons, seasonally adjusted, so 170000 is 170 million people. The growth or the
        difference gives the change from month to month.

        For more information, see the following source:

        - U.S. Bureau of Labor Statistics, Concepts and Definitions (CPS): https://www.bls.gov/cps/definitions.htm

        Also known as: Current Population Survey, CPS, household employment, civilian labor force.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Civilian Labor Force Level (CLF16OV):
          https://fred.stlouisfed.org/series/CLF16OV
        - FRED (Federal Reserve Bank of St. Louis), Employment Level (CE16OV):
          https://fred.stlouisfed.org/series/CE16OV
        - FRED (Federal Reserve Bank of St. Louis), Unemployment Level (UNEMPLOY):
          https://fred.stlouisfed.org/series/UNEMPLOY
        - FRED (Federal Reserve Bank of St. Louis), Not in Labor Force (LNS15000000):
          https://fred.stlouisfed.org/series/LNS15000000
        - U.S. Bureau of Labor Statistics, Labor force status, seasonally adjusted (LNS11000000,
          LNS12000000, LNS13000000, LNS15000000): https://www.bls.gov/cps/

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
            pd.DataFrame: The levels in thousands of persons, a column per level ("Labour Force",
            "Employed", "Unemployed", "Not in Labour Force"), indexed by month.

        Notes:
        - Without a FRED API key the data comes from the Bureau of Labor Statistics' API, which gives the same
          figures but only for about the last three years. The full history, from 1948, comes from FRED when a FRED
          API key is set on the Economics class.
        - The difference from month to month is transform="diff".

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2025-01-01',
            fred_api_key='FRED_API_KEY',
            end_date="2025-12-31",
        )

        economics.get_household_survey()
        ```

        Which returns:

        |         |   Labour Force |   Employed |   Unemployed |   Not in Labour Force |
        |:--------|---------------:|-----------:|-------------:|----------------------:|
        | 2025-01 |         170696 |     163831 |         6865 |                101989 |
        | 2025-02 |         170441 |     163338 |         7104 |                102405 |
        | 2025-03 |         170641 |     163509 |         7132 |                102382 |
        | 2025-04 |         171054 |     163898 |         7155 |                102143 |
        | 2025-05 |         170492 |     163244 |         7248 |                102893 |
        | 2025-06 |         170380 |     163327 |         7054 |                103205 |
        | 2025-07 |         170412 |     163140 |         7272 |                103373 |
        | 2025-08 |         170750 |     163370 |         7380 |                103251 |
        | 2025-09 |         171261 |     163656 |         7605 |                102964 |
        | 2025-10 |                |            |              |                       |
        | 2025-11 |         171541 |     163760 |         7781 |                103092 |
        | 2025-12 |         171495 |     163992 |         7503 |                103321 |
        """
        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise.
        household_survey = (
            fred_model.get_household_survey(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else bls_model.get_household_survey()
        )

        if (
            not self._fred_api_key
            and not household_survey.empty
            and household_survey.index.min().to_timestamp()
            > pd.Timestamp(self._start_date)
        ):
            logger.warning(
                "Without a FRED API key, the household survey starts in %s: the keyless BLS "
                "API only returns about the last three years. Set a FRED API key for the "
                "history from 1948.",
                household_survey.index.min().strftime("%Y-%m"),
            )

        return finalize_dataset(
            dataset=household_survey,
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

    def _get_weekly_claims(
        self,
        fred_source,
        dol_source,
        description: str,
        period: str | None,
        aggregation: str,
        rolling: int | None,
        trailing: int | None,
        transform: str | list[str] | None,
        growth: bool,
        lag: int,
        standardize: bool,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        Retrieves a weekly series of the Department of Labor's claims report, from FRED
        when a FRED API key is set and from the report otherwise, as weeks or combined
        into months, quarters or years (see `aggregate_weekly_series`), and applies the
        rolling, trailing, growth and standardize options to that series.

        Args:
            fred_source (Callable): The FRED function of the series, taking the start date,
                end date and API key.
            dol_source (Callable): The Department of Labor function of the series.
            description (str): The name of the series, used in the error messages.
            period (str | None): "weekly", "monthly", "quarterly" or "yearly"; None is
                weekly, or quarterly when the class was initialized with quarterly=True.
            aggregation (str): "mean", "max", "min" or "last".
            rolling, trailing, transform, growth, lag, standardize, rounding: see finalize_dataset.

        Returns:
            pd.DataFrame: A single "United States" column.
        """
        period = validate_period(
            self._default_period(period, "weekly"),
            ["weekly", "monthly", "quarterly", "yearly"],
            description,
        )

        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise. FRED is asked for the full history, as the report gives,
        # so the first period and the growth and rolling windows of the first rows shown
        # are the same with or without a key.
        weekly = (
            fred_source(
                f"{dol_model.FIRST_YEAR}-01-01", self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else dol_source()
        )

        # The report's database can stay weeks behind the news release, which FRED follows.
        if not self._fred_api_key and not weekly.empty:
            last_week = weekly.index[-1].end_time.normalize()
            asked_until = min(pd.Timestamp(self._end_date), pd.Timestamp.today())
            if asked_until - last_week > CLAIMS_REPORT_DELAY:
                logger.warning(
                    "The claims report of the Department of Labor goes up to the week of %s, so the %s "
                    "end there. Set a FRED API key for the weeks since, see "
                    "https://fred.stlouisfed.org/docs/api/api_key.html",
                    last_week.strftime("%Y-%m-%d"),
                    description,
                )

        return finalize_dataset(
            dataset=aggregate_weekly_series(weekly, period, aggregation),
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
    def get_initial_jobless_claims(
        self,
        period: str | None = None,
        aggregation: str = "mean",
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
        Get the weekly initial claims for unemployment insurance of the United States from the Department of Labor:
        how many people newly file for unemployment benefits.

        Initial jobless claims count the people filing for unemployment insurance in the United States for the first time
        in a given week. They answer how many workers are losing their jobs right now, the most timely official reading of
        layoffs.

        The Department of Labor compiles them from the state unemployment insurance programmes and publishes them weekly,
        seasonally adjusted, and FRED republishes them.

        Because initial claims are reported weekly, where nonfarm payrolls are monthly, they show a rise in layoffs
        within weeks. The continued claims of the same report count the people who keep receiving benefits.

        The formula for the monthly claims is as follows, with $$Claims_w$$ the claims of week w of the N weeks ending in
        the month:

        - Average Monthly Claims = sum(w=1..N, Claims_w) / N
        - Highest Monthly Claims = max(Claims_w)

        The average is the default.

        A sustained rise in claims signals that layoffs are spreading, while low and stable claims point to a labour
        market where few people lose their jobs. Initial claims measure inflows into unemployment and continued claims how
        long people stay there, so the two together show whether job losers find new work quickly. Claims compare best
        with their own recent level and their four-week average, which the Department of Labor reports to smooth single
        weeks.

        For more information, see the following source:

        - U.S. Department of Labor, Unemployment Insurance Weekly Claims Data: https://oui.doleta.gov/unemploy/claims.asp

        Also known as: initial claims, new unemployment claims, jobless claims, monthly
        average of initial claims.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Initial Claims (ICSA):
          https://fred.stlouisfed.org/series/ICSA
        - U.S. Department of Labor, Unemployment Insurance Weekly Claims, initial claims (ETA 539):
          https://oui.doleta.gov/unemploy/wkclaims/report.asp

        Args:
            period (str | None, optional): The frequency of the data. Options are: "weekly" (weekly data), "monthly"
                (monthly data), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is
                weekly, or quarterly when the Economics class was initialized with quarterly=True.
            aggregation (str, optional): How the weeks are combined into a month, quarter or year. Options
                are: "mean" (the average of its weeks), "max" (the highest week), "min" (the lowest week),
                "last" (the last week). Not used with weekly data. Defaults to
                "mean".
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
            pd.DataFrame: A single-column ("United States") DataFrame of initial jobless
            claims, seasonally adjusted: weekly, indexed by the Saturday each week ends, or
            per month, quarter or year.

        Notes:
        - A week belongs to the month, quarter or year its Saturday falls in, as FRED aggregates the weekly series, so
          a month has four or five weeks. A period is only returned once all of its weeks are published, so the month
          that is still running is left out rather than shown as the average of its first weeks.
        - The rolling, trailing, growth and lag options work on the combined series, so the growth over a lag of 12 on
          monthly data gives the change on the same month a year earlier.
        - Without a FRED API key the data comes from the Department of Labor's weekly claims report directly, which
          gives the same figures, although FRED adds the latest weeks before the report includes them. When a FRED API
          key is set on the Economics class, it comes from FRED.
        - Weekly figures are noisy: holidays, storms, the summer retooling of car plants and the seasonal factors
          themselves move single weeks, and the seasonal adjustment struggles when claims change as abruptly as in 2020.
          Claims cover only people eligible and willing to file: the self-employed, those who quit and new entrants to
          the labour force are not in them, and eligibility rules and the ease of filing differ by state and change over
          time, so the level compares poorly across decades. Fraudulent and duplicate claims can inflate the count, and
          the latest week is revised the week after.
        - Close relatives are the continuing jobless claims, the insured unemployment rate, the nonfarm payrolls, the
          unemployment rate, the Sahm rule and the recession indicator.
        - Each week of the initial claims is dated by the Saturday it ends, the week the claims were filed. On monthly,
          quarterly or yearly data the weeks are combined into that period: by default their average, as FRED converts its
          weekly series, or the highest, lowest or last week of the period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_initial_jobless_claims()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-11-29 |          216000 |
        | 2025-12-06 |          235000 |
        | 2025-12-13 |          224000 |
        | 2025-12-20 |          215000 |
        | 2025-12-27 |          203000 |
        """
        return self._get_weekly_claims(
            fred_model.get_initial_jobless_claims,
            dol_model.get_initial_jobless_claims,
            "initial jobless claims",
            period=period,
            aggregation=aggregation,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            standardize=standardize,
            rounding=rounding,
        )

    @handle_errors
    def get_continuing_jobless_claims(
        self,
        period: str | None = None,
        aggregation: str = "mean",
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
        Get the weekly continued claims (insured unemployment) of the United States from the Department of Labor: how
        many people keep receiving unemployment benefits.

        Continued claims count the people in the United States who already receive unemployment insurance and claim it
        for another week: the stock of insured unemployed, where initial claims (see the initial jobless claims) are the
        inflow.

        The Department of Labor publishes continued claims weekly, and FRED republishes them.

        The formula is as follows, with $$Claims_w$$ the continued claims of week w of the N weeks ending in the month:

        - Average Monthly Claims = sum(w=1..N, Claims_w) / N
        - Highest Monthly Claims = max(Claims_w)

        The average is the default.

        Rising continued claims with steady initial claims means that people who lose their jobs take longer to find new
        ones, since the level is a stock of insured unemployed and not a flow of new claims. Line each value up with the
        initial claims by the week of unemployment it covers rather than by the release date.

        The highest monthly claims are the largest weekly figure in the period, which catches a spike that the average
        smooths out, so read it beside the average when claims move in a short burst.

        Also known as: continuing claims, continued claims, insured unemployment, ongoing
        jobless claims.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Continued Claims (Insured Unemployment) (CCSA):
          https://fred.stlouisfed.org/series/CCSA
        - U.S. Department of Labor, Unemployment Insurance Weekly Claims, continued claims (ETA 539):
          https://oui.doleta.gov/unemploy/wkclaims/report.asp

        Args:
            period (str | None, optional): The frequency of the data. Options are: "weekly" (weekly data), "monthly"
                (monthly data), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is
                weekly, or quarterly when the Economics class was initialized with quarterly=True.
            aggregation (str, optional): How the weeks are combined into a month, quarter or year. Options
                are: "mean" (the average of its weeks), "max" (the highest week), "min" (the lowest week),
                "last" (the last week). Not used with weekly data. Defaults to
                "mean".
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
            pd.DataFrame: A single-column ("United States") DataFrame of continued jobless
            claims, seasonally adjusted: weekly, indexed by the Saturday ending the week of
            unemployment, or per month, quarter or year.

        Notes:
        - A week belongs to the month, quarter or year its Saturday falls in, and a period is only returned once all
          of its weeks are published. The rolling, trailing, growth and lag options work on the combined series.
        - Without a FRED API key the data comes from the Department of Labor's weekly claims report directly, which
          gives the same figures, although FRED adds the latest weeks before the report includes them. When a FRED API
          key is set on the Economics class, it comes from FRED.
        - Each week of the continued claims is dated by the Saturday ending the week of unemployment the claims count, as
          FRED dates CCSA and the Department of Labor's weekly claims report does. That week lies a week before the week
          the claims are filed, so the weekly news release reports the continued claims a week behind the initial claims:
          a release with the initial claims of the week ending November 14 gives the continued claims of the week ending
          November 7. On monthly, quarterly or yearly data the weeks are combined into that period as for the initial
          claims: by default their average, or the highest, lowest or last week.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_continuing_jobless_claims(period="monthly")
        ```

        Which returns:

        | Date    |   United States |
        |:--------|----------------:|
        | 2025-08 |         1941000 |
        | 2025-09 |         1922750 |
        | 2025-10 |         1947500 |
        | 2025-11 |         1932800 |
        | 2025-12 |         1889250 |
        """
        return self._get_weekly_claims(
            fred_model.get_continuing_jobless_claims,
            dol_model.get_continuing_jobless_claims,
            "continuing jobless claims",
            period=period,
            aggregation=aggregation,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            standardize=standardize,
            rounding=rounding,
        )

    @handle_errors
    def get_insured_unemployment_rate(
        self,
        period: str | None = None,
        aggregation: str = "mean",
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
        Get the weekly insured unemployment rate of the United States from the Department of Labor: the continued
        claims as a share of the employment covered by unemployment insurance.

        The insured unemployment rate is the continued claims (see the continuing jobless claims) as a share of the
        employment covered by unemployment insurance in the United States. It is narrower than the unemployment rate (see
        the unemployment rate), as it only counts the unemployed who receive state unemployment insurance, but it is
        published weekly. It is the trigger of the Extended Benefits program, which starts paying in a state once the
        state's insured unemployment rate is high enough.

        The formula is as follows:

        - Insured Unemployment Rate = Continued Claims / Covered Employment

        The Department of Labor publishes the rate weekly from 1971, in percent with one decimal, and FRED republishes
        it. As a decimal (0.012 for 1.2%) it moves in steps of 0.001. Covered employment is updated once a quarter.

        Each week is dated like the continued claims, by the Saturday ending the week of unemployment, as FRED dates
        IURSA. On monthly, quarterly or yearly data the weeks are combined into that period as for the initial claims: by
        default their average, or the highest, lowest or last week.

        The rate is narrower than the unemployment rate because it counts only people receiving state benefits, so a
        rise shows more people claiming benefits and not all unemployment. Compare it with the unemployment rate for the
        wider picture.

        Also known as: IUR, insured unemployment rate, covered unemployment rate.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Insured Unemployment Rate (IURSA):
          https://fred.stlouisfed.org/series/IURSA
        - U.S. Department of Labor, Unemployment Insurance Weekly Claims, insured unemployment rate (ETA 539):
          https://oui.doleta.gov/unemploy/wkclaims/report.asp

        Args:
            period (str | None, optional): The frequency of the data. Options are: "weekly" (weekly data), "monthly"
                (monthly data), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is
                weekly, or quarterly when the Economics class was initialized with quarterly=True.
            aggregation (str, optional): How the weeks are combined into a month, quarter or year. Options
                are: "mean" (the average of its weeks), "max" (the highest week), "min" (the lowest week),
                "last" (the last week). Not used with weekly data. Defaults to
                "mean".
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
            pd.DataFrame: A single-column ("United States") DataFrame of the insured
            unemployment rate as a decimal, seasonally adjusted: weekly, indexed by the
            Saturday ending the week of unemployment, or per month, quarter or year.

        Notes:
        - Without a FRED API key the data comes from the Department of Labor's weekly claims report directly, which
          gives the same figures, although FRED adds the latest weeks before the report includes them. When a FRED API
          key is set on the Economics class, it comes from FRED.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_insured_unemployment_rate()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-11-29 |           0.012 |
        | 2025-12-06 |           0.012 |
        | 2025-12-13 |           0.012 |
        | 2025-12-20 |           0.012 |
        | 2025-12-27 |           0.012 |
        """
        return self._get_weekly_claims(
            fred_model.get_insured_unemployment_rate,
            dol_model.get_insured_unemployment_rate,
            "insured unemployment rate",
            period=period,
            aggregation=aggregation,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            growth=growth,
            lag=lag,
            standardize=standardize,
            rounding=rounding,
        )

    @handle_errors
    def get_life_table(
        self,
        countries: list[str] | str | None = None,
        measure: str = "death_probability",
        sex: str = "total",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the life tables Eurostat compiles yearly for the countries of the European Economic Area: the mortality of
        a population by single year of age from 0 to 95.

        A life table describes the mortality of a population by single year of age. It is the basis of every pension,
        life insurance and annuity calculation, and of the mortality and longevity assumptions in scenario models.
        Eurostat compiles life tables yearly for the countries of the European Economic Area, from age 0 to 95, where the
        last age group is 95 and over, starting in 1960 for most countries.

        The measures are the probability of dying within the year (qx), the probability of surviving it (px), the
        age-specific death rate (mx), the number of survivors out of 100,000 births (lx), the number dying (dx), the
        person-years lived within the year (Lx) and above the age (Tx), and the life expectancy at the age (ex).
        Probabilities and rates are fractions; the others are counts or years.

        For countries outside Europe the UN World Population Prospects publish life tables for every country (bulk files
        at population.un.org/wpp), and the Human Mortality Database long national histories (with free registration).

        The drop in survivors from one age to the next is the number dying at that age, so the steps in lx show where
        deaths concentrate, and life expectancy at birth is ex at age 0. Probabilities and rates are fractions while
        survivors and years are counts, so check the measure before comparing levels across tables.

        Also known as: mortality table, qx table, survival table, actuarial table.

        Data source:
        - Eurostat, Life table by age and sex (`demo_mlifetable`):
          https://ec.europa.eu/eurostat/databrowser/view/demo_mlifetable/default/table

        Args:
            countries (list[str] | str | None, optional): The countries to include, e.g.
                'Germany' or ['Germany', 'France']. Defaults to None, which retrieves every country.
            measure (str, optional): The life table measure. Options are: "death_probability" (qx),
                "survival_probability" (px), "death_rate" (mx), "survivors" (lx), "deaths" (dx),
                "person_years" (Lx), "total_person_years" (Tx), "life_expectancy" (ex). Defaults to
                "death_probability".
            sex (str, optional): The sex of the population. Options are: "total" (everyone), "male"
                (men), "female" (women). Defaults to "total".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The measure, indexed by year with a column per country and age.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date="2025-12-31")

        life_table = economics.get_life_table(countries='Germany', sex='male')

        life_table['Germany'][[0, 30, 65, 80, 95]]
        ```

        Which returns:

        |      |      0 |     30 |     65 |     80 |   95 |
        |:-----|-------:|-------:|-------:|-------:|-----:|
        | 2020 | 0.0032 | 0.0005 | 0.0156 | 0.0575 |    1 |
        | 2021 | 0.0033 | 0.0006 | 0.0163 | 0.0559 |    1 |
        | 2022 | 0.0032 | 0.0005 | 0.016  | 0.0596 |    1 |
        | 2023 | 0.0033 | 0.0006 | 0.0153 | 0.0571 |    1 |
        | 2024 | 0.0035 | 0.0005 | 0.0151 | 0.0566 |    1 |
        """
        check_option("measure", measure, tuple(eurostat_model.LIFE_TABLE_MEASURES))
        check_option("sex", sex, tuple(eurostat_model.LIFE_TABLE_SEXES))

        requested = [countries] if isinstance(countries, str) else countries
        codes = None
        if requested:
            names_to_codes = {
                name: code for code, name in eurostat_model.COUNTRY_CODES.items()
            }
            codes = [
                names_to_codes[name] for name in requested if name in names_to_codes
            ]

            if unknown := [name for name in requested if name not in names_to_codes]:
                logger.warning("No life table is available for %s.", ", ".join(unknown))
            if not codes:
                return pd.DataFrame()

        life_table = eurostat_model.get_life_table(
            measure, sex, self._start_date, self._end_date, codes
        )

        return finalize_dataset(
            dataset=life_table,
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
        )
