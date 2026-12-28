"""Environment Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.economics.helpers import (
    buffered_start_date,
    resample_to_period,
    validate_period,
)
from financetoolkit.economics.sources import (
    eex_model,
    eurostat_model,
    ngfs_model,
    oecd_model,
    un_sdg_model,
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
class EnvironmentEconomics:
    """
    Environment and climate: renewable energy, the carbon footprint, greenhouse gas emissions, waste and recycling, circular material use,
    environmental taxes, energy intensity and import dependency, electricity access, safe drinking water, air pollution, water stress,
    the EU carbon price and the NGFS climate scenarios.
    """

    @handle_errors
    def get_renewable_energy(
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
        Get the renewable energy share of a variety of countries: how much of their primary energy supply comes from
        renewable sources.

        Renewable energy is the contribution of renewables to total primary energy supply (TPES). It answers how much of
        the energy a country uses comes from renewable sources rather than fossil fuels or nuclear power, a core measure
        of the energy transition.

        Renewables cover hydropower (without pumped storage), geothermal, solar, wind, tide and wave energy, and the
        biofuels: wood and other solid biomass, liquid biofuels such as ethanol and biodiesel, biogas and the renewable
        part of the municipal waste that is burned for heat or power. The OECD publishes the indicator yearly, from the
        energy balances of the International Energy Agency, as the renewable share of total primary energy supply, a
        decimal fraction (0.0872 for 8.72%).

        A rising share shows renewables replacing fossil fuels in the energy mix, and it compares with the country's own
        history and with the targets countries set themselves, many of which are defined on other bases. The share depends
        on natural endowments, such as rivers for hydropower, as much as on policy.

        For more information, see the following sources:

        - OECD, Renewable energy: https://www.oecd.org/en/data/indicators/renewable-energy.html
        - International Energy Agency, World Energy Balances:
          https://www.iea.org/data-and-statistics/data-product/world-energy-balances

        Also known as: clean energy, green energy, renewable energy share.

        Data source:
        - OECD, How's Life? Well-being, renewable energy share of total energy supply (DSD_HSL@DF_HSL_FWB, 12_10):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_HSL%40DF_HSL_FWB&df[ag]=OECD.WISE.WDP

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
            pd.DataFrame: A DataFrame containing the Renewable Energy Percentage.

        Notes:
        - In the renewable energy share, primary energy counts wind, solar and hydro at the electricity they produce,
          while fuels count at their full heat content, most of which is lost when they are burned to make electricity;
          the International Energy Agency's energy balances follow this physical energy content method. A unit of
          renewable electricity therefore weighs less in the share than the fossil fuel it replaces, so the share
          understates the role of renewables in electricity or in final energy use. Solid biofuels such as wood count as
          renewable whether or not the forests regrow, and in low-income countries traditional biomass can give a high
          share without any modern renewable capacity. Imported electricity and fuels shift the share without any change
          in what is consumed.
        - Close relatives are the carbon footprint, the carbon price and the climate scenario.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2010-01-01', end_date='2020-01-01')

        economics.get_renewable_energy(countries=['Austria', 'Germany', 'United States'])
        ```

        Which returns:

        |      |   Austria |   Germany |   United States |
        |:-----|----------:|----------:|----------------:|
        | 2010 |    0.2742 |    0.0933 |          0.0569 |
        | 2011 |    0.2696 |    0.102  |          0.0619 |
        | 2012 |    0.307  |    0.1137 |          0.0632 |
        | 2013 |    0.3011 |    0.1147 |          0.0666 |
        | 2014 |    0.3068 |    0.1192 |          0.0678 |
        | 2015 |    0.2985 |    0.1264 |          0.0678 |
        | 2016 |    0.3034 |    0.1253 |          0.071  |
        | 2017 |    0.2984 |    0.1332 |          0.0743 |
        | 2018 |    0.2944 |    0.1396 |          0.0767 |
        | 2019 |    0.3006 |    0.1485 |          0.078  |
        | 2020 |    0.3191 |    0.1637 |          0.0837 |
        """
        renewable_energy = oecd_model.get_renewable_energy(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=renewable_energy,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Renewable Energy",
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
    def get_carbon_footprint(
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
        Get the carbon footprint of a variety of countries: the greenhouse gases emitted to support human activities,
        in tonnes of CO2 equivalent per person.

        The carbon footprint is the total amount of greenhouse gases produced to support human activities, directly and
        indirectly, expressed in tonnes of carbon dioxide (CO2) equivalent. Per person, it answers how much greenhouse gas
        the consumption of a country's residents causes, wherever in the world the emissions take place.

        A higher footprint means a lifestyle that causes more emissions. Comparing it with territorial emissions per
        person shows whether a country imports or exports emissions: Davis and Caldeira (2010) find that a large share of
        the emissions of developing exporters such as China serve consumption in Western Europe and the United States,
        whose footprints exceed the emissions on their territory. The footprint compares with its own history, where a
        fall can come from cleaner production at home or abroad, and across countries of a similar income level.

        For more information, see the following sources:

        - Peters, G. P. (2008). "From Production-Based to Consumption-Based National Emission Inventories." Ecological
          Economics, 65(1), 13-23.
        - Davis, S. J. and Caldeira, K. (2010). "Consumption-Based Accounting of CO2 Emissions." Proceedings of the
          National Academy of Sciences, 107(12), 5687-5692.

        Also known as: CO2 emissions, carbon emissions, greenhouse gas.

        Data source:
        - OECD, How's Life? Well-being, carbon footprint per person (DSD_HSL@DF_HSL_FWB, 12_9):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_HSL%40DF_HSL_FWB&df[ag]=OECD.WISE.WDP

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
            pd.DataFrame: A DataFrame containing the Carbon Footprint.

        Notes:
        - The data is the OECD dataset `DSD_HSL@DF_HSL_FWB`, indicator 12_9. The series ends in 2020, so a date range
          that starts after 2020 gives an empty DataFrame and later years are absent rather than NaN.
        - The carbon footprint is a subset of the ecological footprint and of the more comprehensive Life Cycle
          Assessment (LCA). The carbon footprint of a person, nation or organization is measured with a greenhouse gas
          emissions assessment or another form of carbon accounting. For a country, a footprint follows the emissions
          along supply chains to the final demand that causes them: it adds the emissions embodied in imports and
          subtracts those embodied in exports, unlike the territorial emissions that countries report under the climate
          conventions. Peters (2008) sets out this consumption-based accounting and Davis and Caldeira (2010) apply it
          across countries. The figures are those of the OECD's How's Life? well-being database: tonnes of CO2
          equivalent per person, per year.
        - Footprints are model estimates: they rest on multi-regional input-output tables that assume one emission
          intensity per industry and country, so they miss differences between products and firms, and they are revised
          as the tables are. The tables come with a lag of several years, which is why the series ends years before the
          present. Converting gases into CO2 equivalents uses global warming potentials whose values and time horizon
          are conventions, and land use emissions are hard to attribute. Per person figures fall with population growth
          even when total emissions rise.
        - Close relatives are the renewable energy, the carbon price and the climate scenario.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2020-01-01")

        economics.get_carbon_footprint(countries=['Germany', 'United States', 'Poland'])
        ```

        Which returns:

        |      |   Germany |   United States |   Poland |
        |:-----|----------:|----------------:|---------:|
        | 2010 |    14.574 |          22.85  |   10.557 |
        | 2011 |    14.512 |          22.081 |   10.479 |
        | 2012 |    13.938 |          21.212 |   10.14  |
        | 2013 |    14.139 |          21.404 |    9.749 |
        | 2014 |    13.74  |          21.551 |    9.703 |
        | 2015 |    13.318 |          21.253 |    9.55  |
        | 2016 |    13.37  |          20.577 |    9.772 |
        | 2017 |    13.205 |          20.353 |   10.228 |
        | 2018 |    13.267 |          20.8   |   10.377 |
        | 2019 |    12.582 |          20.191 |    9.838 |
        | 2020 |    11.498 |          18.34  |    9.451 |
        """
        carbon_footprint_df = oecd_model.get_carbon_footprint(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=carbon_footprint_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Carbon Footprint",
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
    def get_electricity_access(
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
        Get the electricity access of a variety of countries: the share of the population with electricity.

        The proportion of the population with access to electricity is the number of people living in households with an
        electricity connection over the population (Sustainable Development Goal 7.1.1; the World Bank is its
        custodian). Access to electricity underpins health, education and productivity, and the investment needed to
        reach the people without it is a large part of the energy transition in developing countries.

        The formula is as follows:

        - Electricity Access = Population With Access to Electricity / Population

        The figures combine household surveys and censuses with a model that fills the years between them, so the
        latest years are estimates. The measure counts a connection, not the reliability or the quantity of the supply,
        and is published as 100% for the countries with universal access.

        Close relatives are the renewable energy, the carbon footprint and the safe drinking water.

        For more information, see the following sources:

        - World Bank, Tracking SDG 7: The Energy Progress Report: https://trackingsdg7.esmap.org
        - United Nations Statistics Division, SDG indicator 7.1.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-07-01-01.pdf

        Also known as: electrification, power access, energy access.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series EG_ACS_ELEC (SDG indicator 7.1.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Electricity Access.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The share is the publisher's own figure for urban and rural areas together, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2023-12-31")

        economics.get_electricity_access(countries=['Vietnam', 'Brazil', 'Nigeria'])
        ```

        Which returns:

        |      |   Vietnam |   Brazil |   Nigeria |
        |:-----|----------:|---------:|----------:|
        | 2010 |     0.974 |    0.986 |     0.48  |
        | 2011 |     0.99  |    0.993 |     0.559 |
        | 2012 |     0.979 |    0.995 |     0.53  |
        | 2013 |     0.985 |    0.996 |     0.556 |
        | 2014 |     0.992 |    0.997 |     0.542 |
        | 2015 |     0.993 |    0.997 |     0.525 |
        | 2016 |     0.992 |    0.997 |     0.593 |
        | 2017 |     1     |    0.998 |     0.544 |
        | 2018 |     1     |    0.997 |     0.565 |
        | 2019 |     0.994 |    0.998 |     0.554 |
        | 2020 |     0.998 |    0.997 |     0.554 |
        | 2021 |     1     |    0.995 |     0.595 |
        | 2022 |     1     |    1     |     0.605 |
        | 2023 |     0.998 |    0.998 |     0.612 |
        """
        electricity_access_df = un_sdg_model.get_electricity_access(countries=countries)

        return finalize_dataset(
            dataset=electricity_access_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Electricity Access",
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
    def get_safe_drinking_water(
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
        Get the safe drinking water of a variety of countries: the share of the population using safely managed drinking
        water services.

        The proportion of the population using safely managed drinking water services is the share who use an improved
        source on their premises, available when needed and free of contamination (Sustainable Development Goal 6.1.1;
        the World Health Organization and UNICEF are its custodians). Clean water is basic to public health and its
        provision is a large infrastructure investment.

        The formula is as follows:

        - Safe Drinking Water = Population Using Safely Managed Drinking Water / Population

        The estimates come from the Joint Monitoring Programme of the two agencies, which fits a smooth trend through
        the household surveys and censuses, so the latest years are estimates. A basic improved source that is not on the
        premises or not free of contamination does not count, which is why the figures are below the older measure of
        access to an improved source.

        Close relatives are the electricity access, the water stress and the poverty rate.

        For more information, see the following sources:

        - WHO/UNICEF Joint Monitoring Programme for Water Supply, Sanitation and Hygiene: https://washdata.org
        - United Nations Statistics Division, SDG indicator 6.1.1 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-06-01-01.pdf

        Also known as: clean water, drinking water, water supply, water services.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series SH_H2O_SAFE (SDG indicator 6.1.1): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Safe Drinking Water.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The share is the publisher's own figure for urban and rural areas together, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2023-12-31")

        economics.get_safe_drinking_water(countries=['United States', 'Vietnam', 'Brazil'])
        ```

        Which returns:

        |      |   United States |   Vietnam |   Brazil |
        |:-----|----------------:|----------:|---------:|
        | 2010 |          0.9556 |    0.5116 |   0.7925 |
        | 2011 |          0.9572 |    0.517  |   0.7948 |
        | 2012 |          0.9589 |    0.5225 |   0.797  |
        | 2013 |          0.9605 |    0.5279 |   0.8047 |
        | 2014 |          0.9621 |    0.5334 |   0.8123 |
        | 2015 |          0.9637 |    0.5388 |   0.8199 |
        | 2016 |          0.9654 |    0.5442 |   0.8273 |
        | 2017 |          0.9669 |    0.5495 |   0.835  |
        | 2018 |          0.9685 |    0.5548 |   0.8426 |
        | 2019 |          0.9701 |    0.5601 |   0.8501 |
        | 2020 |          0.9716 |    0.5653 |   0.8574 |
        | 2021 |          0.9732 |    0.5705 |   0.8643 |
        | 2022 |          0.9747 |    0.5756 |   0.8712 |
        | 2023 |          0.9757 |    0.5807 |   0.8795 |
        """
        safe_drinking_water_df = un_sdg_model.get_safe_drinking_water(
            countries=countries
        )

        return finalize_dataset(
            dataset=safe_drinking_water_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Safe Drinking Water",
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
    def get_air_pollution(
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
        Get the air pollution of a variety of countries: the annual mean level of fine particulate matter (PM2.5), weighted by
        population, in micrograms per cubic metre.

        Fine particulate matter is the airborne particles smaller than 2.5 micrometres, which reach deep into the lungs
        and cause heart and lung disease. The annual mean level, weighted by where people live, is the exposure of the
        average resident (Sustainable Development Goal 11.6.2). The World Health Organization's air quality guideline for
        the annual mean is 5 micrograms per cubic metre, and higher levels link a country's growth to health costs.

        The levels combine satellite observations and ground monitors in a model, so they are estimates for the whole
        country area; a rural or urban breakdown is available from the source but not used here, so the value covers all
        areas together.

        A higher level means the average resident breathes more fine particles, and a level above the guideline of 5
        micrograms per cubic metre carries added health risk. A national figure can hide a heavily polluted city,
        and dust or wildfire smoke can move a single year without any change in policy.

        Close relatives are the carbon footprint, the renewable energy and the safe drinking water.

        For more information, see the following sources:

        - World Health Organization, WHO global air quality guidelines: https://www.who.int/publications/i/item/9789240034228
        - United Nations Statistics Division, SDG indicator 11.6.2 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-11-06-02.pdf

        Also known as: PM2.5, particulate matter, smog, air quality.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series EN_ATM_PM25 (SDG indicator 11.6.2): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Air Pollution.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The unit is micrograms per cubic metre, as published, for all areas together.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2012-01-01", end_date="2023-12-31")

        economics.get_air_pollution(countries=['Netherlands', 'United States', 'India'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   India |
        |:-----|--------------:|----------------:|--------:|
        | 2012 |       13.2553 |          8.9551 | 55.6119 |
        | 2013 |       12.8163 |          8.7841 | 57.5208 |
        | 2014 |       12.3346 |          8.7582 | 56.3463 |
        | 2015 |       12.1544 |          8.4289 | 56.5021 |
        | 2016 |       11.1817 |          7.6822 | 59.4098 |
        | 2017 |       11.1327 |          8.015  | 54.2748 |
        | 2018 |       11.125  |          8.2865 | 53.31   |
        | 2019 |       10.3873 |          7.4651 | 46.7109 |
        | 2020 |        9.3797 |          7.8229 | 41.9974 |
        | 2021 |        9.462  |          8.253  | 44.7699 |
        | 2022 |        9.6455 |          7.957  | 43.037  |
        | 2023 |        9.0322 |          9.8307 | 42.4967 |
        """
        air_pollution_df = un_sdg_model.get_air_pollution(countries=countries)

        return finalize_dataset(
            dataset=air_pollution_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Air Pollution",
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
    def get_water_stress(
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
        Get the water stress of a variety of countries: the freshwater withdrawn as a share of the freshwater available.

        The level of water stress is the total freshwater withdrawn by all sectors over the total renewable freshwater
        resources, after taking the environmental flow requirements into account (Sustainable Development Goal 6.4.2;
        the Food and Agriculture Organization is its custodian). A high level means demand presses on supply, a risk for
        agriculture, industry and cities that depend on the water.

        The formula is as follows:

        - Water Stress = Total Freshwater Withdrawal / (Total Renewable Freshwater Resources - Environmental Flow Requirements)

        The ratio is a national average, which hides the difference between regions and seasons: a country with plenty of
        water in one basin and scarcity in another shows a moderate figure. A value above 100% means the withdrawals
        exceed the renewable resources, usually from the use of groundwater that is not replenished or of desalination.

        Close relatives are the safe drinking water, the electricity access and the carbon footprint.

        For more information, see the following sources:

        - Food and Agriculture Organization of the United Nations, AQUASTAT: https://www.fao.org/aquastat/en/
        - United Nations Statistics Division, SDG indicator 6.4.2 metadata: https://unstats.un.org/sdgs/metadata/files/Metadata-06-04-02.pdf

        Also known as: water scarcity, water withdrawal, water use.

        Data source:
        - United Nations Statistics Division, Global SDG Indicators Database, series ER_H2O_STRESS (SDG indicator 6.4.2): https://unstats.un.org/sdgs/dataportal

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
            pd.DataFrame: A DataFrame containing the Water Stress.

        Notes:
        - The database answers a request for every country slowly, up to a minute the first time (the answer is then kept for a week), and a request for a few countries within seconds, so name the countries wanted.
        - The level is the publisher's own figure for all sectors, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2010-01-01", end_date="2022-12-31")

        economics.get_water_stress(countries=['Netherlands', 'United States', 'India'])
        ```

        Which returns:

        |      |   Netherlands |   United States |   India |
        |:-----|--------------:|----------------:|--------:|
        | 2010 |        0.2075 |          0.2654 |  0.6649 |
        | 2011 |        0.1935 |          0.2614 |  0.6643 |
        | 2012 |        0.2035 |          0.2574 |  0.6637 |
        | 2013 |        0.202  |          0.2534 |  0.6631 |
        | 2014 |        0.1802 |          0.2494 |  0.6624 |
        | 2015 |        0.1597 |          0.2454 |  0.6618 |
        | 2016 |        0.1523 |          0.2454 |  0.6612 |
        | 2017 |        0.1503 |          0.2454 |  0.6606 |
        | 2018 |        0.1637 |          0.2454 |  0.6599 |
        | 2019 |        0.17   |          0.2454 |  0.6593 |
        | 2020 |        0.168  |          0.2454 |  0.6587 |
        | 2021 |        0.1608 |          0.2454 |  0.6587 |
        | 2022 |        0.1666 |          0.2454 |  0.6587 |
        """
        water_stress_df = un_sdg_model.get_water_stress(countries=countries)

        return finalize_dataset(
            dataset=water_stress_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Water Stress",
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
    def get_greenhouse_gas_emissions(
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
        per_capita: bool = False,
    ):
        """
        Get the greenhouse gas emissions of a variety of countries: the gases released on their territory in a year, in
        million tonnes of CO2 equivalent or in tonnes per person.

        Greenhouse gas emissions are the carbon dioxide, methane, nitrous oxide and fluorinated gases a country releases
        into the atmosphere, each weighted by its global warming potential into CO2 equivalents. These are territorial
        emissions: they count what is emitted within the borders, whoever consumes the goods, which sets them apart from
        the consumption-based carbon footprint. They are the figures countries report in their national inventories under
        the United Nations Framework Convention on Climate Change and, for the European Union, Regulation (EU) 2018/1999,
        and the base of the EU's targets for 2030 and 2050.

        The emissions exclude land use, land use change and forestry (LULUCF), the sinks and sources of forests and soils,
        so the total shows what the economy releases rather than what the land absorbs. A fall in the emissions with
        growing output means the economy decarbonises, which the emissions per person and the energy intensity put in
        context. The latest year is a first estimate that the inventory of the following year revises.

        The GWP weights are conventions of the reporting rules: the emissions of methane, for example, are far more
        sensitive to the time horizon than those of carbon dioxide. Per person figures fall with population growth even
        when the total rises.

        Close relatives are the carbon footprint, the renewable energy, the energy intensity and the carbon price.

        For more information, see the following sources:

        - United Nations Framework Convention on Climate Change, Reporting requirements for national greenhouse gas
          inventories: https://unfccc.int/process-and-meetings/transparency-and-reporting/reporting-and-review-under-the-convention
        - Regulation (EU) 2018/1999 on the Governance of the Energy Union and Climate Action: https://eur-lex.europa.eu/eli/reg/2018/1999/oj
        - Eurostat, Greenhouse gas emissions by source sector (`env_air_gge`), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/env_air_gge_esms.htm

        Also known as: CO2 emissions, carbon emissions, GHG emissions, territorial emissions.

        Data source:
        - Eurostat, Net greenhouse gas emissions, Sustainable Development Goals indicator 13.10 (`sdg_13_10`):
          https://ec.europa.eu/eurostat/databrowser/view/sdg_13_10/default/table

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
            per_capita (bool, optional): Whether to return the tonnes per person instead of the million tonnes of the whole
                country. Defaults to False.

        Returns:
            pd.DataFrame: A DataFrame containing the Greenhouse Gas Emissions.

        Notes:
        - The emissions are the total without LULUCF and memo items, in million tonnes of CO2 equivalent, or tonnes per person
          when the per person figures are chosen. Eurostat covers the European Union, its members, the other European countries and the
          candidates that report.
        - The series ends with a first estimate of the latest year, which later inventories revise.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_greenhouse_gas_emissions(countries=['Germany', 'France', 'Netherlands'], per_capita=True)
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |      11   |      6.9 |          11.5 |
        | 2016 |      10.9 |      7   |          11.5 |
        | 2017 |      10.7 |      7   |          11.2 |
        | 2018 |      10.3 |      6.7 |          10.9 |
        | 2019 |       9.6 |      6.5 |          10.5 |
        | 2020 |       8.8 |      5.9 |           9.5 |
        | 2021 |       9.2 |      6.2 |           9.6 |
        | 2022 |       9   |      5.9 |           8.7 |
        | 2023 |       8   |      5.5 |           8   |
        """
        greenhouse_gas_emissions_df = eurostat_model.get_greenhouse_gas_emissions(
            start_date=self._start_date,
            end_date=self._end_date,
            per_capita=per_capita,
        )

        return finalize_dataset(
            dataset=greenhouse_gas_emissions_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Greenhouse Gas Emissions",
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
    def get_municipal_waste(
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
        Get the municipal waste of a variety of countries: the waste a person leaves behind in a year, in kilograms.

        Municipal waste is the waste collected by or for municipalities: what households throw away and similar waste from
        shops, offices and public institutions. Generation per person is the measure the EU waste policy follows, because
        prevention (producing less waste) comes first in the waste hierarchy of the Waste Framework Directive, ahead of
        reuse, recycling, recovery and disposal.

        A high figure points to high consumption and a throwaway economy, but also to a wide collection system, since
        countries differ in what municipalities collect and in how tourism and commerce add to it. Compare a country with
        its own history and with countries that define municipal waste the same way, and read it next to the recycling
        rate and the circular material use rate.

        The definitions of what counts as municipal waste harmonised in 2019 (Implementing Decision (EU) 2019/1004), and
        older figures follow the national definitions, so a break in the series can reflect the method rather than the
        waste. Per person figures use the population of the year, which tourism and migration make a rough denominator.

        Close relatives are the municipal recycling rate, the circular material use rate and the environmental taxes.

        For more information, see the following sources:

        - Commission Implementing Decision (EU) 2019/1004 laying down rules for the calculation, verification and reporting
          of data on waste: https://eur-lex.europa.eu/eli/dec_impl/2019/1004/oj
        - Eurostat, Municipal waste statistics (`env_wasmun`), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/env_wasmun_esms.htm

        Also known as: household waste, waste generation, rubbish per person.

        Data source:
        - Eurostat, Municipal waste by waste management operations (`env_wasmun`, waste generated, kilograms per capita):
          https://ec.europa.eu/eurostat/databrowser/view/env_wasmun/default/table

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
            pd.DataFrame: A DataFrame containing the Municipal Waste.

        Notes:
        - The figure is kilograms per person per year, for the European Union, its members and the other European countries
          that report to Eurostat.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_municipal_waste(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |       632 |      516 |           523 |
        | 2016 |       633 |      553 |           520 |
        | 2017 |       627 |      558 |           513 |
        | 2018 |       606 |      557 |           511 |
        | 2019 |       609 |      555 |           508 |
        | 2020 |       641 |      534 |           533 |
        | 2021 |       648 |      564 |           513 |
        | 2022 |       608 |      534 |           473 |
        | 2023 |       613 |      526 |           465 |
        """
        municipal_waste_df = eurostat_model.get_municipal_waste(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=municipal_waste_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Municipal Waste",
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
    def get_municipal_recycling_rate(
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
        Get the municipal recycling rate of a variety of countries: the share of municipal waste that is recycled.

        The recycling rate is the amount of municipal waste that is recycled, as materials or through composting and
        digestion, over the municipal waste generated. It is the measure behind the EU targets of 55% by 2025, 60% by 2030
        and 65% by 2035 (Waste Framework Directive, Directive 2008/98/EC as amended in 2018). A rising rate means
        less waste ends in landfill or incineration and more of it returns as material.

        The formula is as follows:

        - Recycling Rate = Municipal Waste Recycled / Municipal Waste Generated

        Both are taken per person, so the population cancels. Preparing for reuse is counted as recycling. The rate is a
        reporting measure: it counts the waste sent to recycling, while losses in the sorting and recycling process vary,
        and since 2020 the EU counts the waste that enters the final recycling step, which lowers the figures of countries
        that previously counted collected waste. Countries also differ in what they count as municipal waste.

        A higher recycling rate means a larger share of municipal waste returns as material, to be compared with the
        EU targets and with how much waste a country generates per person. A jump or drop can come from a change in
        what is counted rather than in what households do.

        Close relatives are the municipal waste and the circular material use rate.

        For more information, see the following sources:

        - Directive 2008/98/EC on waste (Waste Framework Directive): https://eur-lex.europa.eu/eli/dir/2008/98/oj
        - Commission Implementing Decision (EU) 2019/1004 laying down rules for the calculation, verification and reporting
          of data on waste: https://eur-lex.europa.eu/eli/dec_impl/2019/1004/oj

        Also known as: recycling, waste recycling, recycled share.

        Data source:
        - Eurostat, Municipal waste by waste management operations (`env_wasmun`, recycling and waste generated, kilograms
          per capita): https://ec.europa.eu/eurostat/databrowser/view/env_wasmun/default/table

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
            pd.DataFrame: A DataFrame containing the Municipal Recycling Rate.

        Notes:
        - The rate is the recycling over the waste generated, both from Eurostat. A country that does not report both has no
          rate for that year.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_municipal_recycling_rate(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |    0.6677 |   0.407  |        0.5182 |
        | 2016 |    0.6714 |   0.3978 |        0.5346 |
        | 2017 |    0.6715 |   0.4014 |        0.5458 |
        | 2018 |    0.6716 |   0.4075 |        0.5597 |
        | 2019 |    0.6667 |   0.4108 |        0.5689 |
        | 2020 |    0.7036 |   0.3933 |        0.5704 |
        | 2021 |    0.713  |   0.4078 |        0.5789 |
        | 2022 |    0.6974 |   0.4007 |        0.5751 |
        | 2023 |    0.6868 |   0.403  |        0.5806 |
        """
        municipal_recycling_rate_df = eurostat_model.get_municipal_recycling_rate(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=municipal_recycling_rate_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Municipal Recycling Rate",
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
    def get_circular_material_use_rate(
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
        Get the circular material use rate of a variety of countries: the share of the materials an economy uses that
        comes from recycled waste.

        The circular material use rate (CMU) is the part of the material used in the economy that stems from recycled
        waste instead of from extraction. A higher rate means the economy replaces primary raw materials with secondary
        ones, which lowers the extraction, the dependence on imported resources and the waste that is lost. It is one of
        the indicators of the EU's circular economy monitoring framework.

        The formula is as follows:

        - Circular Material Use Rate = Circular Use of Materials / Overall Material Use

        The overall material use is the domestic material consumption plus the circular use of materials, so the rate is
        a share of all material use. It depends on the structure of the economy: a country that builds and mines a lot
        uses large amounts of materials that recycling cannot replace, so a low rate does not by itself mean a poor
        recycling system, and a high rate can come from a small total material use.

        Close relatives are the municipal recycling rate, the municipal waste and the energy intensity.

        For more information, see the following sources:

        - European Commission, Circular economy monitoring framework: https://environment.ec.europa.eu/topics/circular-economy/monitoring-framework_en
        - Eurostat, Circular material use rate (`env_ac_cur`), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/env_ac_cur_esms.htm

        Also known as: CMU, circularity rate, circular economy.

        Data source:
        - Eurostat, Circular material use rate (`env_ac_cur`):
          https://ec.europa.eu/eurostat/databrowser/view/env_ac_cur/default/table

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
            pd.DataFrame: A DataFrame containing the Circular Material Use Rate.

        Notes:
        - The rate is the publisher's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_circular_material_use_rate(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |     0.117 |    0.19  |         0.274 |
        | 2016 |     0.118 |    0.196 |         0.297 |
        | 2017 |     0.117 |    0.19  |         0.285 |
        | 2018 |     0.121 |    0.199 |         0.28  |
        | 2019 |     0.125 |    0.174 |         0.259 |
        | 2020 |     0.129 |    0.166 |         0.261 |
        | 2021 |     0.123 |    0.162 |         0.277 |
        | 2022 |     0.126 |    0.181 |         0.261 |
        | 2023 |     0.128 |    0.181 |         0.302 |
        """
        circular_material_use_rate_df = eurostat_model.get_circular_material_use_rate(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=circular_material_use_rate_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Circular Material Use Rate",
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
    def get_environmental_taxes(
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
        Get the environmental taxes of a variety of countries: the tax revenue on energy, transport, pollution and resources
        as a share of the gross domestic product.

        Environmental taxes are taxes whose base is a physical unit of something with a proven negative effect on the
        environment, such as fuel, vehicles, emissions or the extraction of resources (Regulation (EU) No 691/2011).
        Their revenue over GDP shows how far a country prices pollution: a high share means the tax system leans on
        taxing the use of energy and resources, a low share means it leans on labour and consumption.

        The formula is as follows:

        - Environmental Taxes = Revenue from Environmental Taxes / Gross Domestic Product

        Energy taxes, mostly on fuels, make up the largest part, so the share also follows fuel prices and consumption:
        the revenue falls when people drive less or switch to electric vehicles, and countries with high excise duties on
        fuel show high shares without having a stricter environmental policy. The revenue is not a measure of how much is
        spent on the environment, and the carbon price of an emissions trading system is outside it.

        Close relatives are the carbon price, the greenhouse gas emissions and the energy intensity.

        For more information, see the following sources:

        - Regulation (EU) No 691/2011 on European environmental economic accounts: https://eur-lex.europa.eu/eli/reg/2011/691/oj
        - Eurostat, Environmental tax revenues (`env_ac_tax`), metadata: https://ec.europa.eu/eurostat/cache/metadata/en/env_ac_tax_esms.htm

        Also known as: green taxes, eco taxes, energy taxes, pollution taxes.

        Data source:
        - Eurostat, Environmental tax revenues (`env_ac_tax`, total environmental taxes, percentage of GDP):
          https://ec.europa.eu/eurostat/databrowser/view/env_ac_tax/default/table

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
            pd.DataFrame: A DataFrame containing the Environmental Taxes.

        Notes:
        - The share is the publisher's own figure, published in percent and divided by 100 here.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_environmental_taxes(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |    0.0262 |   0.0214 |        0.0366 |
        | 2016 |    0.0258 |   0.0223 |        0.0368 |
        | 2017 |    0.0256 |   0.023  |        0.0364 |
        | 2018 |    0.0246 |   0.0237 |        0.0363 |
        | 2019 |    0.0242 |   0.0231 |        0.0361 |
        | 2020 |    0.024  |   0.0213 |        0.0357 |
        | 2021 |    0.0223 |   0.0216 |        0.0343 |
        | 2022 |    0.0183 |   0.0203 |        0.029  |
        | 2023 |    0.0168 |   0.0181 |        0.0287 |
        """
        environmental_taxes_df = eurostat_model.get_environmental_taxes(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=environmental_taxes_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Environmental Taxes",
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
    def get_energy_intensity(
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
        Get the energy intensity of a variety of countries: the energy an economy uses per unit of output, in kilograms of oil
        equivalent per thousand euro of gross domestic product.

        The energy intensity of the economy is the gross inland energy consumption over the gross domestic product. It
        shows how much energy is needed to produce a unit of output: a falling intensity means the economy gets more
        output from the same energy, through efficiency or a shift towards less energy-hungry activities such as
        services. It is the energy side of decoupling growth from resource use.

        The formula is as follows:

        - Energy Intensity = Gross Inland Energy Consumption / Gross Domestic Product

        The output is measured in purchasing power standards, which removes price level differences between countries so
        that they can be compared; the intensity in chain-linked euro volumes suits the comparison of one country over
        time. The level depends on the structure of the economy (heavy industry, climate, transport distances), so
        compare a country with its own history and with similar economies.

        Close relatives are the energy import dependency, the greenhouse gas emissions and the renewable energy.

        For more information, see the following sources:

        - Regulation (EC) No 1099/2008 on energy statistics: https://eur-lex.europa.eu/eli/reg/2008/1099/oj

        Also known as: energy efficiency, energy use per GDP, energy consumption per output.

        Data source:
        - Eurostat, Energy intensity of the economy (`nrg_ind_ei`, in purchasing power standards):
          https://ec.europa.eu/eurostat/databrowser/view/nrg_ind_ei/default/table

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
            pd.DataFrame: A DataFrame containing the Energy Intensity.

        Notes:
        - The unit is kilograms of oil equivalent per thousand euro in purchasing power standards; the countries and the
          European Union as Eurostat covers them.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_energy_intensity(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |    112.1  |   133.83 |        142.56 |
        | 2016 |    109.14 |   129.54 |        143.2  |
        | 2017 |    105.09 |   126.05 |        138.18 |
        | 2018 |     99.49 |   121.51 |        129.79 |
        | 2019 |     96.01 |   113.09 |        124.62 |
        | 2020 |     91.06 |   105.13 |        120.1  |
        | 2021 |     88.84 |   107.07 |        111.77 |
        | 2022 |     78.89 |    92.18 |         91.74 |
        | 2023 |     67.68 |    86.44 |         85.51 |
        """
        energy_intensity_df = eurostat_model.get_energy_intensity(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=energy_intensity_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Energy Intensity",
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
    def get_energy_import_dependency(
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
        Get the energy import dependency of a variety of countries: the share of the energy a country uses that it imports.

        The energy import dependency is the net imports of energy, all products together, over the gross available energy
        (the gross inland consumption plus the bunkers). A dependency of 60% means that net imports cover 60% of the
        energy the country uses; a negative value means the country is a net exporter of energy. It is a measure of
        energy security: a high dependency on a few suppliers exposes a country to price shocks and supply cuts.

        The formula is as follows:

        - Energy Import Dependency = Net Imports / (Gross Inland Energy Consumption + International Maritime Bunkers)

        The share is taken for all energy products, so it hides the mix: oil, gas and coal are not equally replaceable,
        and a country can depend on imports for gas alone. Stock changes enter through the gross inland consumption in the denominator, so a year of
        large stock building lowers it and raises the figure.

        Close relatives are the energy intensity, the renewable energy and the greenhouse gas emissions.

        For more information, see the following sources:

        - Regulation (EC) No 1099/2008 on energy statistics: https://eur-lex.europa.eu/eli/reg/2008/1099/oj

        Also known as: energy dependence, energy security, net energy imports.

        Data source:
        - Eurostat, Energy import dependency (`nrg_ind_id`, all products):
          https://ec.europa.eu/eurostat/databrowser/view/nrg_ind_id/default/table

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
            pd.DataFrame: A DataFrame containing the Energy Import Dependency.

        Notes:
        - The dependency is the publisher's own figure, published in percent and divided by 100 here. A country that
          exports more energy than it uses (Norway) has a negative dependency.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2015-01-01", end_date="2023-12-31")

        economics.get_energy_import_dependency(countries=['Germany', 'France', 'Netherlands'])
        ```

        Which returns:

        |      |   Germany |   France |   Netherlands |
        |:-----|----------:|---------:|--------------:|
        | 2015 |    0.6213 |   0.4593 |        0.4842 |
        | 2016 |    0.6375 |   0.4736 |        0.4588 |
        | 2017 |    0.6396 |   0.4874 |        0.517  |
        | 2018 |    0.6348 |   0.4677 |        0.5952 |
        | 2019 |    0.6706 |   0.4758 |        0.643  |
        | 2020 |    0.6368 |   0.4443 |        0.6803 |
        | 2021 |    0.634  |   0.4405 |        0.5845 |
        | 2022 |    0.6865 |   0.5189 |        0.803  |
        | 2023 |    0.6683 |   0.4485 |        0.7081 |
        """
        energy_import_dependency_df = eurostat_model.get_energy_import_dependency(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=energy_import_dependency_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Energy Import Dependency",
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
    def get_carbon_price(
        self,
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
        Get the price of emitting one tonne of CO2 under the EU Emissions Trading System (EU ETS): the clearing price
        of the primary auctions of EU emission allowances (EUAs).

        The carbon price is the price of emitting one tonne of CO2 under the EU Emissions Trading System (EU ETS). It
        answers what emitters in the covered sectors pay for each tonne they emit, and so how strongly the market pushes
        power producers and industry towards cleaner technologies.

        A higher price raises the cost of emitting, favouring gas over coal in power generation and investment in
        low-carbon technologies. The price moves with the expected scarcity of allowances, from the cap and the reserve
        that withdraws surplus allowances, with energy prices, as the gap between gas and coal prices sets the cost of
        switching, and with economic activity, which drives emissions. Ellerman and Buchner (2007) describe how the price
        fell sharply in the first trading period once the first verified emissions showed that more allowances had been
        issued than emitters needed. The price compares with its own history and with the projected paths of climate
        scenarios.

        For more information, see the following sources:

        - European Union, Directive 2003/87/EC establishing a scheme for greenhouse gas emission allowance trading:
          https://eur-lex.europa.eu/eli/dir/2003/87/oj
        - Ellerman, A. D. and Buchner, B. K. (2007). "The European Union Emissions Trading Scheme: Origins, Allocation,
          and Early Results." Review of Environmental Economics and Policy, 1(1), 66-87.

        Also known as: EU ETS price, EUA price, CO2 price, emission allowance price.

        Data source:
        - European Energy Exchange, EUA Primary Auction Report, auction price of general allowances (T3PA):
          https://www.eex.com/en/markets/environmental-markets/eu-ets-auctions

        Args:
            period (str, optional): The frequency of the data. Options are: "daily" (daily data), "weekly"
                (weekly data), "monthly" (monthly data). Defaults to "daily".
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
            pd.DataFrame: The price in euro per tonne of CO2, indexed by date with a "European
            Union" column.

        Notes:
        - Weekly and monthly periods take the price of the last auction of each period.
        - The EU ETS is a cap-and-trade system set up by Directive 2003/87/EC: the European Union caps the emissions of
          power plants, energy-intensive industry and aviation, and lowers the cap over time; emitters must surrender
          one allowance per tonne of CO2 equivalent and can buy and sell allowances. Most allowances are sold in the
          primary auctions of EU emission allowances (EUAs), which the European Energy Exchange holds almost every
          trading day for the European Union, Germany and Poland. The price of a day is the average clearing price of
          its auctions of general allowances, in euro per tonne of CO2, daily from 2020, or weekly and monthly.
        - The carbon price covers only the sectors in the EU ETS, so it is not a price on all European emissions, and
          other systems, from the UK ETS to those of China and California, trade at very different prices. Auction
          prices follow the secondary market, where futures trade, closely but not exactly, and auction days and volumes
          vary. A market price reflects policy and the supply of allowances, not the damage a tonne of CO2 causes, the
          social cost of carbon. The series is nominal, in euros, and starts in 2020.
        - Close relatives are the climate scenario, the carbon footprint, the renewable energy and the commodity prices.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        economics.get_carbon_price(period='monthly', rounding=2)
        ```

        Which returns:

        |         |   European Union |
        |:--------|-----------------:|
        | 2026-04 |            71.8  |
        | 2026-05 |            79.37 |
        | 2026-06 |            78.13 |
        | 2026-07 |            81.22 |
        | 2026-08 |            82.39 |
        | 2026-09 |            84.41 |
        """
        period = validate_period(period, ["daily", "weekly", "monthly"], "carbon price")
        carbon_price = resample_to_period(
            eex_model.get_carbon_price(
                buffered_start_date(self._start_date, period), self._end_date
            ),
            period,
        )
        if not carbon_price.empty:
            carbon_price.index.name = None

        return finalize_dataset(
            dataset=carbon_price,
            indicator_name="Carbon Price",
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
    def get_climate_scenario(
        self,
        variable: str = "long_term_interest_rate",
        scenario: str = "Net Zero 2050",
        model: str = "REMIND-MAgPIE",
        countries: list[str] | str | None = None,
        risk: str = "combined",
        deviation: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the path of an economic or financial variable in an NGFS climate scenario: how GDP, inflation, interest
        rates or the carbon price develop under a climate transition.

        A climate scenario of the Network for Greening the Financial System (NGFS) is a projected path of the economy
        under a climate transition. Central banks and supervisors use these scenarios for climate stress tests. They run
        yearly from 2022 to 2050 for around fifty countries and regions.

        The variables come in the units of the NGFS. GDP, domestic demand, exports and imports are in billions of 2017 PPP
        US dollars, equity prices are an index with 2017 = 100 and the effective exchange rate is an index. The oil price
        is in US dollars per barrel, the gas and coal prices in US dollars per barrel of oil equivalent, and rates are
        decimal fractions (0.041 for 4.1%). The carbon price comes from the integrated assessment model of the scenario:
        US dollars of 2010 per tonne of CO2 for the world and the model's regions, every five years to 2100 (every ten
        years after 2060 for some models).

        A level is the baseline of NiGEM, the macroeconomic model of the scenarios, a world without further climate change
        and policy (the Baseline scenario), with the scenario's deviation applied. The deviation from the baseline shows
        the effect of the scenario itself: relative for levels (-0.034 for 3.4% lower GDP) and in decimal points for rates
        (0.0094 for 0.94 percentage points higher).

        Also known as: NGFS scenarios, climate stress test scenarios, transition risk,
        physical risk, carbon price path.

        Data source:
        - NGFS, NGFS Climate Scenarios Phase 5 (NiGEM and REMIND-MAgPIE, GCAM, MESSAGEix-GLOBIOM):
          https://www.ngfs.net/ngfs-scenarios-portal/

        Args:
            variable (str, optional): The variable, in the units above. Options are: "gdp" (Gross Domestic
                Product), "inflation" (inflation rate), "long_term_interest_rate" (long-term interest rate),
                "long_term_real_interest_rate" (long-term real interest rate), "policy_rate" (central bank
                policy rate), "unemployment_rate" (unemployment rate), "equity_prices" (equity prices),
                "effective_exchange_rate" (effective exchange rate), "domestic_demand" (domestic demand),
                "exports" (exports of goods and services), "imports" (imports of goods and services),
                "oil_price" (oil price), "gas_price" (gas price), "coal_price" (coal price), "carbon_price"
                (carbon price of the integrated assessment model). Defaults to "long_term_interest_rate".
            scenario (str, optional): The NGFS scenario. Options are: "Net Zero 2050" (Net Zero 2050),
                "Below 2°C" (Below 2°C), "Low demand" (Low Demand), "Delayed transition" (Delayed
                Transition), "Nationally Determined Contributions (NDCs)" (Nationally Determined
                Contributions), "Current Policies" (Current Policies), "Fragmented World" (Fragmented World),
                "Baseline" (the NiGEM baseline without further climate change and policy). Defaults to
                "Net Zero 2050".
            model (str, optional): The integrated assessment model behind the scenario. Options are:
                "REMIND-MAgPIE" (REMIND-MAgPIE), "GCAM" (GCAM), "MESSAGEix-GLOBIOM" (MESSAGEix-GLOBIOM).
                Defaults to "REMIND-MAgPIE".
            countries (list[str] | str | None, optional): The countries or regions to
                include. Defaults to None, which includes all of them.
            risk (str, optional): The climate risk. Options are: "combined" (transition and physical risk),
                "transition" (the transition to a low-carbon economy), "physical" (the damage of climate
                change). Current Policies has
                physical risk only, which is also its combined risk. Defaults to "combined".
            deviation (bool, optional): Whether to return the deviation from the baseline
                instead of the level. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The path of the variable, indexed by year with a column per
            country or region.

        Notes:
        - The data is the Phase 5 vintage (November 2024), hosted by IIASA. The NGFS licence allows commercial use
          with attribution but not the redistribution of substantial parts, so it is retrieved when needed rather than
          stored with the Finance Toolkit.
        - Each scenario combines two models. An integrated assessment model (REMIND-MAgPIE, GCAM or MESSAGEix-GLOBIOM)
          projects the energy system, emissions and the carbon price. NiGEM, the macroeconometric model of the National
          Institute of Economic and Social Research, then translates the scenario into GDP, inflation, interest rates,
          equity prices, exchange rates and energy prices. NiGEM separates the transition risk (the policies and
          technologies of the move to a low-carbon economy), the physical risk (the damage of climate change) and both
          together, the combined risk.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(end_date="2025-12-31")

        climate_scenario = economics.get_climate_scenario(
            variable='long_term_interest_rate',
            scenario='Net Zero 2050',
            countries=['United States', 'Germany', 'United Kingdom', 'Japan'],
        )

        climate_scenario.loc[['2025', '2030', '2035', '2040', '2045', '2050']]
        ```

        Which returns:

        |      |   United States |   Germany |   United Kingdom |   Japan |
        |:-----|----------------:|----------:|-----------------:|--------:|
        | 2025 |          0.0492 |    0.0346 |           0.0435 |  0.0175 |
        | 2030 |          0.0428 |    0.041  |           0.041  |  0.0277 |
        | 2035 |          0.0378 |    0.0405 |           0.0393 |  0.0348 |
        | 2040 |          0.0349 |    0.0393 |           0.0405 |  0.0375 |
        | 2045 |          0.0341 |    0.0387 |           0.0413 |  0.0372 |
        | 2050 |          0.0341 |    0.0386 |           0.0412 |  0.0371 |
        """
        variables = [*ngfs_model.NIGEM_VARIABLES, "carbon_price"]
        check_option("variable", variable, variables)
        check_option("scenario", scenario, [*ngfs_model.SCENARIOS, "Baseline"])
        check_option("model", model, ngfs_model.MODELS)
        check_option("risk", risk, ngfs_model.RISKS)

        if variable == "carbon_price":
            if deviation:
                logger.info(
                    "The carbon price is projected by the integrated assessment model, not "
                    "relative to a baseline, so deviation is not used."
                )
            climate_scenario = ngfs_model.get_carbon_price(scenario, model)
        else:
            # Current Policies has no transition (that is the scenario), so NGFS publishes
            # its physical risk only, which is then also its combined risk.
            if scenario == "Current Policies" and risk == "combined":
                risk = "physical"
            elif scenario == "Current Policies" and risk == "transition":
                raise InvalidArgumentError(
                    "Current Policies has no transition risk: it is the scenario without a "
                    "transition. Use risk='physical' or 'combined' for its physical risk."
                )
            climate_scenario = ngfs_model.get_nigem_scenario(
                variable, scenario, model, risk, deviation
            )

        if countries is not None and not climate_scenario.empty:
            requested = [countries] if isinstance(countries, str) else list(countries)
            if unavailable := [
                country
                for country in requested
                if country not in climate_scenario.columns
            ]:
                logger.warning(
                    "The NGFS %s has no %s. It covers %s.",
                    variable,
                    ", ".join(unavailable),
                    ", ".join(climate_scenario.columns),
                )
            climate_scenario = climate_scenario[
                [
                    country
                    for country in requested
                    if country in climate_scenario.columns
                ]
            ]

        # A scenario runs into the future, so it is not cut at the dates.
        return finalize_dataset(
            dataset=climate_scenario,
            start_date=None,
            end_date=None,
            default_rounding=self._rounding,
            rounding=rounding,
            apply_slice=False,
            dropna=True,
        )
