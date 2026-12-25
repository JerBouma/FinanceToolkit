"""Long-Run Data and Scenarios Module"""

__docformat__ = "google"

import warnings
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit import helpers, historical_model, yfinance_model
from financetoolkit.economics.helpers import (
    buffered_start_date,
    resample_to_period,
    validate_period,
)
from financetoolkit.economics.history import stock_market_model
from financetoolkit.economics.prices.prices_controller import PricesEconomics
from financetoolkit.economics.sources import (
    boe_model,
    damodaran_model,
    dnb_model,
    macrohistory_model,
    shiller_model,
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

# The listed funds that track asset classes without a public return index, by asset class.
ASSET_CLASS_PROXIES = {
    "Private Equity": "PSP",
    "Infrastructure": "IGF",
    "Hedge Funds": "QAI",
    "Merger Arbitrage": "MNA",
    "Private Credit": "BIZD",
    "Real Estate": "VNQ",
    "Investment Grade Credit": "LQD",
    "High Yield Credit": "HYG",
}


@filter_shown_columns
@track_sources
class HistoryEconomics(PricesEconomics):
    """
    Long-run data and scenario sets: long-run asset returns, the Bank of England's millennium of macroeconomic data, Shiller's stock market data with the Excess CAPE Yield and the equity-bond yield gap, DNB's pension scenario set and asset class proxies.
    """

    @handle_errors
    def get_long_run_asset_returns(
        self,
        asset_class: str = "equity",
        countries: list[str] | str | None = None,
        real: bool = False,
        accept_licence: bool = False,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the yearly total returns of equity, housing, government bonds and bills of 18 advanced economies from
        1870, from the Jordà-Schularick-Taylor Macrohistory Database.

        The Jordà-Schularick-Taylor Macrohistory Database holds the yearly total returns of the main asset classes of 18
        advanced economies from 1870 to 2020. It is the database of Jordà, Knoll, Kuvshinov, Schularick and Taylor (2019,
        "The Rate of Return on Everything, 1870-2015", Quarterly Journal of Economics). A century and a half of returns
        across wars, depressions and inflations is what calibrates the long-run trend, the equity and housing risk premia
        and the cycles of scenario generators for 50 to 100-year horizons.

        The asset classes are equity (dividends reinvested), housing (rental income included), long-term government bonds
        (coupons included), short-term government bills, risky assets (a wealth-weighted mix of equity and housing), safe
        assets (a mix of bonds and bills) and wealth (all of them weighted by their share of national wealth). The
        countries are Australia, Belgium, Canada, Denmark, Finland, France, Germany, Ireland, Italy, Japan, the
        Netherlands, Norway, Portugal, Spain, Sweden, Switzerland, the United Kingdom and the United States, with gaps in
        the war years.

        Returns are decimal fractions (0.08 for 8%) in local currency, and in real terms they are deflated by consumer
        price inflation.

        The database is licensed under CC BY-NC-SA 4.0: it may be used for non-commercial purposes with attribution, and
        its authors expressly exclude commercial data providers. Accepting the licence confirms that the use is
        non-commercial.

        The long-run asset returns are yearly total returns, with dividends, rents and coupons reinvested, so they
        compound into the long-run growth of each asset class. Read the equity and housing returns against the bills and
        bonds to see the premium each asset earned over the safer assets, and read a single decade against the full
        history, since wars and inflations dominate some periods. The sample covers 18 countries, so compare countries
        over the years they all cover.

        Also known as: rate of return on everything, long-run returns, JST macrohistory,
        historical equity premium.

        Data source:
        - Jordà-Schularick-Taylor Macrohistory Database, JST Macrohistory Database (R6):
          https://www.macrohistory.net/database/

        Args:
            asset_class (str, optional): The asset class. Options are: "equity" (dividends reinvested),
                "housing" (rental income included), "bonds" (long-term government bonds, coupons included),
                "bills" (short-term government bills), "risky" (a wealth-weighted mix of equity and housing),
                "safe" (a mix of bonds and bills), "wealth" (all of them weighted by their share of national
                wealth). Defaults to "equity".
            countries (list[str] | str | None, optional): The countries to include. Defaults
                to None, which includes all of them.
            real (bool, optional): Whether to deflate the returns by consumer price
                inflation. Defaults to False.
            accept_licence (bool, optional): Confirms that the data is used for
                non-commercial purposes, as its licence (CC BY-NC-SA 4.0) requires. Defaults
                to False, which returns nothing.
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
            pd.DataFrame: The returns as decimals, indexed by year with a column per country.

        Notes:
        - The data is retrieved from macrohistory.net when needed and is not distributed with the Finance Toolkit.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2011-01-01', end_date='2020-12-31')

        economics.get_long_run_asset_returns(
            asset_class='equity',
            countries=['United States', 'United Kingdom', 'Germany', 'Japan'],
            real=True,
            accept_licence=True,
        )
        ```

        Which returns:

        |      |   United States |   United Kingdom |   Germany |   Japan |
        |:-----|----------------:|-----------------:|----------:|--------:|
        | 2011 |         -0.0085 |          -0.0755 |   -0.1688 | -0.0456 |
        | 2012 |          0.1448 |           0.0906 |    0.2654 | -0.0431 |
        | 2013 |          0.2767 |           0.1752 |    0.2475 |  0.7158 |
        | 2014 |          0.1389 |          -0.0026 |    0.0231 |  0.0742 |
        | 2015 |          0.0193 |           0.0106 |    0.1058 |  0.1029 |
        | 2016 |          0.0233 |           0.1465 |    0.0529 |  0.0063 |
        | 2017 |          0.1679 |           0.1107 |    0.1442 |  0.2135 |
        | 2018 |          0.1149 |          -0.1176 |   -0.1843 | -0.16   |
        | 2019 |          0.0624 |           0.1629 |    0.2113 |  0.1793 |
        | 2020 |          0.1115 |          -0.1025 |    0.0719 |  0.0786 |
        """
        if not accept_licence:
            raise InvalidArgumentError(
                "The Jordà-Schularick-Taylor Macrohistory Database is licensed under CC "
                "BY-NC-SA 4.0, for non-commercial use with attribution. Pass "
                "accept_licence=True to confirm the use is non-commercial."
            )
        check_option("asset_class", asset_class, macrohistory_model.ASSET_CLASSES)

        asset_returns = macrohistory_model.get_asset_returns(asset_class, real)

        return finalize_dataset(
            dataset=asset_returns,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Long Run Asset Returns",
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
    def get_millennium_of_macroeconomic_data(
        self,
        series: list[str] | str | None = None,
        deflate_with: str | None = None,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the headline annual series of the Bank of England's "A millennium of macroeconomic data for the UK":
        British output, prices, rates and asset prices over centuries.

        "A millennium of macroeconomic data for the UK" is the Bank of England's collection of British economic history
        (Thomas and Dimsdale, version 3.1). It holds around eighty series of output, population, employment, prices,
        wages, interest rates, asset prices, exchange rates, money, credit and public finances, from as early as 1086
        (GDP and population), 1209 (consumer prices), 1694 (Bank Rate) and 1700 (share prices) to 2016. It is the longest
        consistent record of interest rates, inflation and asset prices of any economy, which makes it the reference for
        calibrating the very long-run behaviour of scenario generators. The dataset is not updated anymore.

        The series keep the names of the dataset, such as "Bank Rate", "Consols / long-term government bond yields",
        "Corporate bond yields", "Share prices", "Consumer price index", "Consumer price inflation", "House price index"
        and "$/£ exchange rate". Rates, growth rates and shares of GDP are decimal fractions (0.05 for 5%); levels,
        indices and exchange rates are as published.

        Deflated with a country's prices, every series is in real terms: in the money of the latest year of that
        country's yearly consumer price index up to the end date. The dollar oil price ("$
        Oil prices") in 2025 dollars, deflated with the United States, compares the oil price of 1864 with that of 2008.
        Only series in money, such as prices, in the currency of that country should be deflated: rates, indices and
        growth rates are not amounts of money.

        The formula is as follows, with $$CPI_Latest$$ the index of the latest year:

        - Real Value = Value * CPI_Latest / CPI

        The headline series are the Bank of England's long records of British output, prices, rates and asset prices, so
        a move over decades shows the regime of an era, while a single year is read within its own history. Rates and
        growth rates are decimal fractions and the levels are as published, so check the unit of a series before
        comparing it with another. The dataset is no longer updated, so a recent change needs another source, and the
        real series depend on the deflator used across the whole history.

        Also known as: three centuries of macroeconomic data, BoE millennium dataset, long
        run UK data.

        Data source:
        - Bank of England, A millennium of macroeconomic data for the UK (A1. Headline series):
          https://www.bankofengland.co.uk/statistics/research-datasets
        - Global Macro Database, Consumer price index (CPI):
          https://www.globalmacrodata.com/documentation.html

        Args:
            series (list[str] | str | None, optional): The series to include, matched on
                (part of) their name without regard to case, e.g. "Bank Rate" or ["consols",
                "share prices"]. Defaults to None, which includes all of them.
            deflate_with (str | None, optional): The country whose yearly consumer price index
                the series are deflated with, e.g. "United States" for the dollar oil price
                or "United Kingdom" for sterling series. Defaults to None, which returns the
                series as published.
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
            pd.DataFrame: The series, indexed by year with a column per series.

        Notes:
        - A second column of a series, such as its growth rate or its share of GDP, carries that unit in brackets.
        - A year before the first year of the consumer price index has no real value.
        - The workbook is large (around 28 MB), so it is cached for a year.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='1700-01-01', end_date='2016-12-31')

        millennium = economics.get_millennium_of_macroeconomic_data(
            series=['Bank Rate', 'Consols', 'Consumer price inflation', 'Share prices']
        )

        millennium.loc[['1720', '1815', '1914', '1974', '2008']]
        ```

        Which returns:

        |      |   Bank Rate |   Consols / long-term government bond yields |   Consumer price inflation |   Share prices |
        |:-----|------------:|---------------------------------------------:|---------------------------:|---------------:|
        | 1720 |       0.05  |                                       0.04   |                     0.0515 |         2.416  |
        | 1815 |       0.05  |                                       0.0504 |                    -0.144  |         1.0776 |
        | 1914 |       0.05  |                                       0.0348 |                     0.0255 |        42.7811 |
        | 1974 |       0.115 |                                       0.1517 |                     0.1573 |        65.26   |
        | 2008 |       0.02  |                                       0.0459 |                     0.036  |      2128.8    |
        """
        millennium = boe_model.get_millennium_data()

        if series is not None and not millennium.empty:
            terms = [series] if isinstance(series, str) else list(series)
            selected = []

            for term in terms:
                # An exact name takes only that series; otherwise every series whose name
                # contains the term, except their second columns (growth rates and shares).
                matches = (
                    [term]
                    if term in millennium.columns
                    else [
                        column
                        for column in millennium.columns
                        if term.lower() in column.lower() and not column.endswith(")")
                    ]
                )
                if not matches:
                    logger.warning(
                        "The millennium dataset has no series named like %r.", term
                    )
                selected += [column for column in matches if column not in selected]

            millennium = millennium[selected]

        if deflate_with is not None:
            consumer_price_index = self.get_consumer_price_index(
                countries=deflate_with, period="yearly", rounding=None
            )
            if consumer_price_index.empty:
                raise ValueError(
                    f"There is no yearly consumer price index for {deflate_with} to deflate "
                    "the series with."
                )
            millennium = helpers.deflate_with_price_index(
                millennium, consumer_price_index.iloc[:, 0]
            )

        return finalize_dataset(
            dataset=millennium,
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
    def get_scenario_set(
        self,
        authority: str = "dnb",
        measure: str = "real_world",
        variables: list[str] | str | None = None,
        quantiles: list[float] | None = None,
        scenarios: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get a regulator's published scenario set: the thousands of simulated paths of interest rates, equity returns
        and inflation that pension funds or insurers must use.

        A regulator's scenario set is the thousands of simulated paths of interest rates, equity returns and inflation
        that pension funds or insurers must use. The paths come from a documented and reviewed economic scenario
        generator, which makes the set a reference to calibrate and validate an own scenario generator against, both for
        the real-world distribution and for the market-consistent one.

        The set available is that of De Nederlandsche Bank (DNB), which Dutch pension funds use for their feasibility
        test and the transition to the new pension contract. It holds 20,000 scenarios over a horizon of 100 years,
        generated every quarter with the model the Commissie Parameters 2022 specified, under the real-world measure (the
        P-set) and under the market-consistent measure (the Q-set, arbitrage-free and calibrated to market prices
        including swaptions).

        The variables are decimals per year of the horizon, where year 0 is the end of the quarter the set is for. They
        are the annually compounded nominal zero rates "Nominal rate 1Y", "5Y", "10Y", "20Y" and "30Y" and the euro area
        "Real rate EU 10Y", derived from the model's term structure, and the annual "Equity return", "Inflation EU" and
        "Inflation NL" (from year 1).

        The distribution per year, the quantiles of the 20,000 scenarios and their mean, summarises the set; every single
        scenario is available as well (20,000 columns per variable).

        The scenario set holds decimal rates and returns for each year of the horizon, where year 0 is the end of the
        quarter the set is for, so the value at a horizon is the rate that many years ahead along each path. Read the
        real-world set and the market-consistent set separately, since the first describes expected outcomes and the
        second is calibrated to market prices, so their averages and tails differ for that reason. Judge a result by the
        distribution across the thousands of scenarios rather than by any single path.

        Also known as: DNB scenarioset, uniform scenario set, CP2022 scenarios, P-set,
        Q-set, regulatory economic scenario generator.

        Data source:
        - De Nederlandsche Bank, Scenario set for pension funds, P and Q scenario sets (cp2022 scenarioset-20k):
          https://www.dnb.nl/voor-de-sector/open-boek-toezicht/sectoren/pensioenfondsen/

        Args:
            authority (str, optional): The regulator. Options are: "dnb" (De Nederlandsche Bank). Defaults
                to "dnb".
            measure (str, optional): The probability measure. Options are: "real_world" (the P-set),
                "market_consistent" (the Q-set). Defaults to "real_world".
            variables (list[str] | str | None, optional): The variables to include. Options are:
                "Nominal rate 1Y", "Nominal rate 5Y", "Nominal rate 10Y", "Nominal rate 20Y",
                "Nominal rate 30Y", "Real rate EU 10Y", "Equity return", "Inflation EU" and
                "Inflation NL". Defaults to None, which includes all of them.
            quantiles (list[float] | None, optional): The quantiles of the distribution
                per year. Defaults to None, which is [0.01, 0.05, 0.25, 0.5, 0.75, 0.95,
                0.99].
            scenarios (bool, optional): Whether to return every scenario instead of the
                distribution. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Indexed by the year of the horizon, with a column per variable and
            quantile (or "Mean"), or per variable and scenario with every scenario.

        Notes:
        - The set is a large workbook (around 180 MB) that takes a minute or two to download and read the first
          time; it is cached for 30 days.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(end_date="2025-12-31")

        scenario_set = economics.get_scenario_set(
            measure='real_world', variables='Nominal rate 10Y', quantiles=[0.05, 0.5, 0.95]
        )

        scenario_set['Nominal rate 10Y'].loc[[0, 1, 5, 10, 30, 100]]
        ```

        Which returns:

        |   Horizon |      5% |    50% |    95% |   Mean |
        |----------:|--------:|-------:|-------:|-------:|
        |         0 |  0.0293 | 0.0293 | 0.0293 | 0.0293 |
        |         1 |  0.0203 | 0.0281 | 0.0363 | 0.0282 |
        |         5 |  0.0139 | 0.028  | 0.0435 | 0.0283 |
        |        10 |  0.0069 | 0.0235 | 0.0416 | 0.0238 |
        |        30 | -0.0001 | 0.0178 | 0.037  | 0.018  |
        |       100 |  0.0024 | 0.0197 | 0.039  | 0.0201 |
        """
        check_option("authority", authority, ("dnb",))
        check_option("measure", measure, tuple(dnb_model.MEASURES))

        quantiles = (
            [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
            if quantiles is None
            else quantiles
        )
        if any(not 0 <= quantile <= 1 for quantile in quantiles):
            raise InvalidArgumentError(
                f"The quantiles must lie between 0 and 1, not {quantiles}."
            )

        scenario_set = dnb_model.get_scenario_set(measure)

        if scenario_set.empty:
            return scenario_set

        available = list(dict.fromkeys(scenario_set.columns.get_level_values(0)))
        requested = (
            available
            if variables is None
            else [variables] if isinstance(variables, str) else list(variables)
        )
        if unavailable := [
            variable for variable in requested if variable not in available
        ]:
            raise InvalidArgumentError(
                f"The scenario set has no {', '.join(unavailable)}. It has "
                f"{', '.join(available)}."
            )

        scenario_set = scenario_set[requested]

        if not scenarios:
            distribution = {}

            # Returns and inflation have no value in year 0, which numpy warns about.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for variable in requested:
                    values = scenario_set[variable].to_numpy(dtype=float)
                    for quantile in quantiles:
                        distribution[(variable, f"{quantile:.0%}")] = np.nanquantile(
                            values, quantile, axis=1
                        )
                    distribution[(variable, "Mean")] = np.nanmean(values, axis=1)

            scenario_set = pd.DataFrame(distribution, index=scenario_set.index)
            scenario_set.columns.names = ["Variable", "Statistic"]

        return finalize_dataset(
            dataset=scenario_set.astype(float),
            start_date=None,
            end_date=None,
            default_rounding=self._rounding,
            rounding=rounding,
            apply_slice=False,
        )

    @handle_errors
    def get_asset_class_proxies(
        self,
        asset_classes: list[str] | str | None = None,
        period: str = "daily",
        returns: bool = True,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the total returns of listed funds that track asset classes without a public return index, such as private
        equity, infrastructure, hedge funds and private credit.

        Asset class proxies are listed funds that track asset classes without a public return index, such as private
        equity, infrastructure, hedge funds and private credit: their total returns approximate those of the asset
        classes for calibrating a scenario generator. There are two caveats. Listed prices are marked to market daily,
        so they are more volatile and more correlated with equities than the appraisal-based returns of private funds,
        and they include the funds' fees.

        The asset classes and the funds that track them, with the start of their history:
        - "Private Equity": the Invesco Global Listed Private Equity ETF (PSP), from 2006.
        - "Infrastructure": the iShares Global Infrastructure ETF (IGF), from 2007.
        - "Hedge Funds": the IQ Hedge Multi-Strategy Tracker ETF (QAI), which replicates the
          returns of hedge fund indices, from 2009.
        - "Merger Arbitrage": the IQ Merger Arbitrage ETF (MNA), from 2009.
        - "Private Credit": the VanEck BDC Income ETF (BIZD), business development companies
          that lend to private companies, from 2013.
        - "Real Estate": the Vanguard Real Estate ETF (VNQ), US REITs, from 2004.
        - "Investment Grade Credit": the iShares iBoxx $ Investment Grade Corporate Bond ETF
          (LQD), from 2002.
        - "High Yield Credit": the iShares iBoxx $ High Yield Corporate Bond ETF (HYG), from
          2007.

        A return is the change of the dividend-adjusted price over each period, as a decimal, in US dollars. The prices
        come from FinancialModelingPrep when an API key is set on the Economics class and from Yahoo Finance otherwise.

        The proxy returns are the total returns of listed funds that track an asset class, so they are marked to market
        daily and include the funds' fees. Listed prices move more and correlate more with equities than the appraisal-
        based returns of private funds do, so a high correlation with equities partly reflects the listing and not only
        the asset. Each proxy starts at a different date, so compare returns over the period all of them cover, and not
        the full history of one proxy against another.

        Also known as: private market proxies, listed private equity, alternative asset
        returns, hedge fund replication.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data, PSP, IGF, QAI, MNA, BIZD, VNQ, LQD and HYG
          (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - Yahoo Finance, historical prices (PSP, IGF, QAI, MNA, BIZD, VNQ, LQD, HYG):
          https://finance.yahoo.com/quote/PSP/history/

        Args:
            asset_classes (list[str] | str | None, optional): The asset classes to include. Options are:
                "Private Equity", "Infrastructure", "Hedge Funds", "Merger Arbitrage",
                "Private Credit", "Real Estate", "Investment Grade Credit" and "High Yield
                Credit". Defaults to None, which includes all of them.
            period (str, optional): The frequency of the data. Options are: "daily" (daily data), "weekly" (weekly
                data), "monthly" (monthly data). Defaults to "daily".
            returns (bool, optional): Whether to return the total return per period instead
                of the dividend-adjusted price. Defaults to True.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
            moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of daily and weekly, two years of monthly
                and three years of quarterly data before the start date, so a longer window needs
                an earlier start_date. Defaults to None.
            standardize (bool, optional): Whether to standardize (Z-Score) the result.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The returns (or prices), indexed by date with a column per asset
            class.

        Notes:
        - Without returns the dividend-adjusted price itself is returned.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        economics.get_asset_class_proxies(
            asset_classes=['Private Equity', 'Infrastructure', 'Hedge Funds', 'Private Credit'],
            period='monthly',
        )
        ```

        Which returns:

        |         |   Private Equity |   Infrastructure |   Hedge Funds |   Private Credit |
        |:--------|-----------------:|-----------------:|--------------:|-----------------:|
        | 2026-04 |           0.0778 |           0.0228 |        0.046  |           0.0675 |
        | 2026-05 |           0.001  |          -0.0282 |        0.0202 |          -0.0395 |
        | 2026-06 |          -0.0688 |           0.0141 |        0.0052 |           0.0024 |
        | 2026-07 |           0.0711 |           0.0032 |       -0.0142 |          -0.0017 |
        | 2026-08 |           0.0734 |          -0.025  |        0.0083 |           0.0895 |
        | 2026-09 |          -0.1149 |          -0.055  |       -0.0093 |          -0.0459 |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "asset class proxies"
        )

        requested = (
            list(ASSET_CLASS_PROXIES)
            if asset_classes is None
            else (
                [asset_classes]
                if isinstance(asset_classes, str)
                else list(asset_classes)
            )
        )
        if unavailable := [
            name for name in requested if name not in ASSET_CLASS_PROXIES
        ]:
            raise InvalidArgumentError(
                f"There is no proxy for {', '.join(unavailable)}. The asset classes are "
                f"{', '.join(ASSET_CLASS_PROXIES)}."
            )

        tickers = [ASSET_CLASS_PROXIES[name] for name in requested]
        start_date = buffered_start_date(self._start_date, period)
        # yfinance logs every ticker without prices; they are reported in one line below.
        with yfinance_model.quiet_yfinance():
            historical_data, _ = historical_model.get_historical_data(
                tickers,
                api_key=self._api_key or None,
                start=start_date,
                end=self._end_date,
                fill_nan=False,
                show_ticker_separation=False,
                cache=self._cache,
            )

        prices = (
            historical_data["Adj Close"]
            if not historical_data.empty and "Adj Close" in historical_data.columns
            else pd.DataFrame()
        )
        prices = prices[[ticker for ticker in tickers if ticker in prices.columns]]

        if missing := [
            name
            for name in requested
            if ASSET_CLASS_PROXIES[name] not in prices
            or prices[ASSET_CLASS_PROXIES[name]].isna().all()
        ]:
            logger.error(
                "No prices could be retrieved for the proxies of %s.",
                ", ".join(missing),
            )

        if prices.empty:
            return pd.DataFrame()

        prices = prices.rename(
            columns={ticker: name for name, ticker in ASSET_CLASS_PROXIES.items()}
        )
        prices = resample_to_period(prices.dropna(how="all"), period)
        prices.columns.name = None

        # The return of a period runs from the last price of the previous period.
        proxies = prices.pct_change(fill_method=None) if returns else prices

        return finalize_dataset(
            dataset=proxies,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rolling=rolling,
            transform=transform,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_errors
    def get_shiller_stock_market_data(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get Robert Shiller's monthly US stock market data from 1871: the S&P Composite price, dividends, earnings,
        interest rates and the CAPE ratio, nominal and real.

        Robert Shiller's US stock market data is the monthly history of the S&P Composite from 1871: its price,
        dividends, earnings, interest rates and the CAPE ratio, nominal and real. It is the data behind "Irrational
        Exuberance" and the CAPE ratio. It holds the trailing price-earnings ratio (P/E), over the earnings of the last
        twelve months, and the cyclically adjusted price-earnings ratio (CAPE), over the average of ten years of real
        earnings, over more than 150 years of history.

        Prices are monthly averages of daily closes and dividends and earnings are trailing twelve-month totals. The long
        interest rate is a decimal fraction (0.0475 for 4.75%).

        The CAPE is a long-run valuation gauge. Across the history of the data, higher starting CAPE
        ratios have gone with lower average returns over the following ten years, while saying little about returns over
        the next year, so it is not a timing tool. Comparisons with the distant past are imperfect, as accounting rules,
        payout policy (buybacks instead of dividends) and the composition of the index have changed. The Total Return
        CAPE corrects for the shift in payout policy.

        The CAPE is the price divided by ten years of average real earnings, and the trailing P/E is the price divided
        by the last twelve months of earnings, so a higher CAPE means the market price is high relative to long-run
        earnings. The trailing P/E moves sharply in a recession when earnings fall, while the CAPE smooths that out, so
        read the two together. The CAPE is a long-horizon valuation gauge and not a short-term timing signal, and
        comparisons with the distant past need the caveat that accounting and inflation have changed.

        For more information, see the following sources:

        - Shiller, R. J. (2015). Irrational Exuberance (3rd ed.). Princeton University Press.

        Also known as: Shiller data, CAPE, Shiller PE, long-run stock returns.

        Data source:
        - Robert Shiller (Yale), U.S. Stock Markets 1871-Present and CAPE Ratio (ie_data):
          https://shillerdata.com/

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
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
            pd.DataFrame: One column per measure, indexed by month.

        Notes:
        - The dividends and earnings of the latest months are not yet published.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-01-01', end_date='2026-09-30')

        economics.get_shiller_stock_market_data(show_columns=['Price', 'Earnings', 'P/E', 'CAPE'])
        ```

        Which returns:

        |         |   Price |   Earnings |     P/E |    CAPE |
        |:--------|--------:|-----------:|--------:|--------:|
        | 2026-01 | 6929.12 |    237.839 | 29.1336 | 39.6591 |
        | 2026-02 | 6893.81 |    239.865 | 28.7403 | 39.0501 |
        | 2026-03 | 6654.42 |    241.891 | 27.51   | 37.0914 |
        | 2026-04 | 6957.01 |    248.79  | 27.9633 | 38.2345 |
        | 2026-05 | 7412.55 |    255.69  | 28.9904 | 40.246  |
        | 2026-06 | 7450.03 |    262.589 | 28.3715 | 40.3455 |
        | 2026-07 | 7481.34 |    273.565 | 27.3475 | 40.2609 |
        | 2026-08 | 7711.32 |    284.542 | 27.1008 | 41.0871 |
        | 2026-09 | 7669.41 |    295.518 | 25.9524 | 40.2683 |
        """
        stock_market_data = shiller_model.get_stock_market_data()

        return finalize_dataset(
            dataset=stock_market_data,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            transform=transform,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_implied_equity_risk_premium(
        self,
        period: Literal["monthly", "yearly"] | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the implied equity risk premium of the US stock market: the return above the 10-year Treasury bond rate
        that investors expect from the S&P 500 at its current level, given the cash it is expected to pay out.

        The implied equity risk premium is the return above the 10-year Treasury bond rate that investors expect from the
        S&P 500 at its current level, given the cash it is expected to pay out. Rather than averaging past returns, which
        depends on the period chosen and moves the wrong way (a crash lowers the historical premium just when investors
        demand more), it solves for the discount rate at which the expected cash flows to shareholders, dividends and
        buybacks, are worth the index today.

        Aswath Damodaran (NYU Stern) estimates it at the start of every month since September 2008 and at the end of
        every year since 1960.

        The formula is as follows, with Index Level the level of the S&P 500 and r the expected return that solves the
        equation of the Index Level:

        - Index Level = sum(t=1..5, Cash Flow * (1 + g)^t / (1 + r)^t) + Cash Flow * (1 + g)^5 *
          (1 + Treasury Bond Rate) / ((r - Treasury Bond Rate) * (1 + r)^5)
        - Implied Equity Risk Premium = r - Treasury Bond Rate

        The Cash Flow is the dividends and buybacks of the trailing twelve months in index points and g the expected
        growth of the earnings over the next five years (the analysts' consensus), after which the cash flows grow at the
        Treasury bond rate. The Expected Return is the Treasury bond rate plus the premium.

        The variants replace the trailing cash flow by one that the company can sustain (the earnings times the payout
        that the expected growth leaves, $$1 - g / ROE$$), by the average of the last ten years (normalized), or by the
        ten-year average payout with the average growth of the last ten years (smoothed). The yearly series also has the
        premium of the dividends alone.

        The premium rises when prices fall for the same cash flows, as in late 2008 (above 6%), and falls in a rally.

        For more information, see the following sources:

        - Damodaran, A. (2025). "Equity Risk Premiums (ERP): Determinants, Estimation and Implications." SSRN Working
          Paper 5168609, updated yearly.

        Also known as: implied ERP, forward-looking equity risk premium.

        Data source:
        - Aswath Damodaran (NYU Stern), Implied Equity Risk Premiums for the US market (ERPbymonth, histimpl):
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/implpr.html

        Args:
            period (str | None, optional): The frequency. Options are: "monthly" (the start of each month,
                since September 2008), "yearly" (the end of each year, since 1960). Defaults to None, which is
                "monthly".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            growth (bool, optional): Whether to return the growth data or the actual data. Defaults to False.
            lag (int, optional): The number of periods to lag the growth data by. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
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
            pd.DataFrame: The S&P 500, the Treasury Bond Rate, the Cash Flow, the Expected Growth Rate, the
            Implied Equity Risk Premium and its variants and, monthly, the Expected Return, as decimals, indexed
            by month or year.

        Notes:
        - The monthly figures are those of the first day of the month, the yearly ones of the last day of the
          year. Damodaran keeps each estimate as he made it, with the cash flows and growth known then, so the
          series has no look-ahead.
        - Not every column goes back as far: yearly, the Cash Flow with buybacks and the premium with a
          sustainable payout start in 2001 and the Expected Growth Rate in 1985, while the premium itself starts
          in 1961; monthly, the Cash Flow and Expected Growth Rate start in January 2009, the smoothed premium in
          2012, the normalized one in October 2015 and the one with a sustainable payout in 2016.
        - The premium is the one a company in the United States (a mature market) uses in the Capital Asset
          Pricing Model; the market risk premium adds the country risk premium of other countries.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2026-01-01", end_date="2026-12-31")

        economics.get_implied_equity_risk_premium(
            show_columns=["S&P 500", "Treasury Bond Rate", "Implied Equity Risk Premium", "Expected Return"]
        )
        ```

        Which returns:

        |         |   S&P 500 |   Treasury Bond Rate |   Implied Equity Risk Premium |   Expected Return |
        |:--------|----------:|---------------------:|------------------------------:|------------------:|
        | 2026-01 |   6846    |               0.0418 |                        0.0423 |            0.0841 |
        | 2026-02 |   6939    |               0.0426 |                        0.0425 |            0.0851 |
        | 2026-03 |   6879    |               0.0395 |                        0.0437 |            0.0832 |
        | 2026-04 |   6528    |               0.0432 |                        0.0477 |            0.0909 |
        | 2026-05 |   7209    |               0.044  |                        0.0436 |            0.0876 |
        | 2026-06 |   7580    |               0.0444 |                        0.0431 |            0.0875 |
        | 2026-07 |   7499    |               0.0445 |                        0.042  |            0.0865 |
        | 2026-08 |   7490    |               0.0474 |                        0.0423 |            0.0897 |
        | 2026-09 |   7686.14 |               0.0475 |                        0.0409 |            0.0884 |
        | 2026-10 |   7652    |               0.0529 |                        0.037  |            0.0899 |
        | 2026-11 |   7580    |               0.0494 |                        0.0379 |            0.0873 |
        | 2026-12 |   7345    |               0.0496 |                        0.0397 |            0.0893 |
        TABLE
        """
        period = self._default_period(period, "monthly", quarterly_available=False)
        check_option("period", period, ("monthly", "yearly"))

        premium = damodaran_model.get_implied_equity_risk_premium(period)

        return finalize_dataset(
            dataset=premium,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            transform=transform,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_excess_cape_yield(
        self,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Excess CAPE Yield of the US stock market: the earnings yield of the cyclically adjusted
        price-earnings ratio (CAPE) above the real 10-year Treasury yield, how much more stocks earn than bonds after
        inflation.

        The Excess CAPE Yield is the earnings yield of the cyclically adjusted price-earnings ratio (CAPE) above the real
        10-year Treasury yield. Shiller, Black and Jivraj (2020) introduced it because the CAPE alone ignores the level
        of interest rates: a high CAPE is less stretched when real bond yields are low. It tracks the subsequent ten
        years of US stock returns over bonds more closely than the CAPE does.

        The real bond yield takes the annualized inflation of the previous ten years as the expected inflation. The
        formula is as follows, with CPI(t-120) the index of 120 months earlier:

        - CAPE Yield = 1 / CAPE
        - Trailing Inflation = (CPI / CPI(t-120))^(1 / 10) - 1
        - Real Bond Yield = Long Interest Rate - Trailing Inflation
        - Excess CAPE Yield = CAPE Yield - Real Bond Yield

        The inputs are those of Robert Shiller's data (see the Shiller stock market data): the CAPE of the S&P Composite,
        the consumer price index and the 10-year Treasury yield, monthly from 1881, when ten years of inflation are
        available. The result equals the Excess CAPE Yield of Shiller's own file. Every value is a decimal (0.03 for 3%),
        and the trailing inflation is annually compounded.

        The excess CAPE yield is a decimal difference between the earnings yield of US stocks and the real 10-year
        Treasury yield, so a higher value means stocks offer more earnings than bonds after inflation and look
        relatively cheap. A low or negative value means bonds pay more than the stocks' earnings yield. The real bond
        yield subtracts the inflation of the previous ten years, not an expectation, so the measure reacts to past
        inflation, and it is a decade-long signal rather than a yardstick for the next year.

        For more information, see the following source:

        - Shiller, R. J., Black, L. and Jivraj, F. (2020). "CAPE and the COVID-19 Pandemic Effect." Project
          Syndicate, November 2020.

        Also known as: ECY, excess CAPE yield, CAPE yield spread, real equity risk premium.

        Data source:
        - Robert Shiller (Yale), U.S. Stock Markets 1871-Present and CAPE Ratio (ie_data):
          https://shillerdata.com/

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
            pd.DataFrame: The CAPE Yield, Trailing Inflation, Real Bond Yield and Excess CAPE Yield per month.

        Notes:
        - The 10-year Treasury yield is GS10, a monthly average of bond-equivalent yields.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-01-01', end_date='2026-11-30')

        economics.get_excess_cape_yield()
        ```

        Which returns:

        |         |   CAPE Yield |   Trailing Inflation |   Real Bond Yield |   Excess CAPE Yield |
        |:--------|-------------:|---------------------:|------------------:|--------------------:|
        | 2026-01 |       0.0252 |               0.0322 |            0.0099 |              0.0153 |
        | 2026-02 |       0.0256 |               0.0326 |            0.0087 |              0.0169 |
        | 2026-03 |       0.027  |               0.0332 |            0.0093 |              0.0177 |
        | 2026-04 |       0.0262 |               0.0336 |            0.0096 |              0.0166 |
        | 2026-05 |       0.0248 |               0.0339 |            0.0109 |              0.0139 |
        | 2026-06 |       0.0248 |               0.0332 |            0.0115 |              0.0132 |
        | 2026-07 |       0.0248 |               0.0333 |            0.0127 |              0.0121 |
        | 2026-08 |       0.0243 |               0.0335 |            0.0133 |              0.0111 |
        | 2026-09 |       0.0248 |               0.0341 |            0.0158 |              0.009  |
        | 2026-10 |       0.0249 |               0.0343 |            0.017  |              0.008  |
        | 2026-11 |       0.0254 |               0.0347 |            0.0141 |              0.0113 |
        """
        stock_market_data = shiller_model.get_stock_market_data()

        if stock_market_data.empty:
            raise ValueError("Shiller's stock market data could not be retrieved.")

        excess_cape_yield = stock_market_model.get_excess_cape_yield(
            stock_market_data["CAPE"],
            stock_market_data["Consumer Price Index"],
            stock_market_data["Long Interest Rate"],
        )

        return finalize_dataset(
            dataset=excess_cape_yield,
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
    def get_equity_bond_yield_gap(
        self,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the equity-bond yield gap of the US stock market: the earnings yield of the S&P Composite minus the
        10-year Treasury yield, the comparison known as the Fed model.

        The equity-bond yield gap is the earnings yield of the S&P Composite minus the 10-year Treasury yield. It answers
        whether stocks are cheap or expensive against bonds by comparing what each pays per dollar invested. The
        comparison became known as the Fed model after the Federal Reserve's Humphrey-Hawkins report of July 1997, which
        noted that the two had moved together.

        The earnings are those of the twelve months up to the month. The formula for the equity-bond yield gap is as
        follows:

        - Earnings Yield = Earnings / Price
        - Equity Bond Yield Gap = Earnings Yield - Long Interest Rate

        Where the inputs are those of Robert Shiller's data: the S&P Composite's monthly average price, its trailing
        twelve-month earnings and the 10-year Treasury yield. Every value is a decimal (0.05 for 5%).

        A positive gap means stocks earn more per dollar than bonds yield, which in the Fed model's reading makes stocks
        cheap against bonds, and a negative gap the opposite. The gap compares with its own history, with the excess CAPE
        yield and with the implied equity risk premium.

        Asness (2003) showed that it compares a real yield (earnings grow with inflation) with a nominal one and does not
        predict long-term stock returns; the excess CAPE yield compares with a real bond yield instead. Modigliani and
        Cohn (1979) argued that investors discount real earnings at nominal rates and so undervalue stocks when inflation
        is high; a model that ties earnings yields to nominal bond yields builds this money illusion in. Trailing earnings
        fall sharply in recessions, through write-offs and losses, so the earnings yield drops just when prices are low
        and the gap then signals that stocks are dear. Reported earnings follow accounting rules that have changed over
        the decades, and the monthly average price lags the moves within the month. The data cover the United States only.

        Close relatives are the excess CAPE yield, the implied equity risk premium, the market risk premium, the Shiller
        stock market data and the long-term interest rate.

        For more information, see the following sources:

        - Asness, C. S. (2003). "Fight the Fed Model." The Journal of Portfolio Management, 30(1), 11-24.
        - Modigliani, F. and Cohn, R. A. (1979). "Inflation, Rational Valuation and the Market." Financial Analysts
          Journal, 35(2), 24-44.

        Also known as: Fed model, equity risk premium proxy, earnings yield gap, yield gap.

        Data source:
        - Robert Shiller (Yale), U.S. Stock Markets 1871-Present and CAPE Ratio (ie_data):
          https://shillerdata.com/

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
            pd.DataFrame: The Earnings Yield, Bond Yield and Equity-Bond Yield Gap per month.

        Notes:
        - The Equity Bond Yield Gap is the column Equity-Bond Yield Gap.
        - The earnings of the latest months are not published yet, so they are empty.
        - The 10-year Treasury yield is GS10, a monthly average of bond-equivalent yields.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date='2025-12-31')

        economics.get_equity_bond_yield_gap()
        ```

        Which returns:

        |         |   Earnings Yield |   Bond Yield |   Equity-Bond Yield Gap |
        |:--------|-----------------:|-------------:|------------------------:|
        | 2025-01 |           0.0355 |       0.0463 |                 -0.0108 |
        | 2025-02 |           0.0355 |       0.0445 |                 -0.009  |
        | 2025-03 |           0.0381 |       0.0428 |                 -0.0047 |
        | 2025-04 |           0.0407 |       0.0428 |                 -0.0021 |
        | 2025-05 |           0.038  |       0.0442 |                 -0.0062 |
        | 2025-06 |           0.0369 |       0.0438 |                 -0.0069 |
        | 2025-07 |           0.036  |       0.0439 |                 -0.0079 |
        | 2025-08 |           0.036  |       0.0426 |                 -0.0066 |
        | 2025-09 |           0.0357 |       0.0412 |                 -0.0055 |
        | 2025-10 |           0.035  |       0.0406 |                 -0.0056 |
        | 2025-11 |           0.035  |       0.0409 |                 -0.0059 |
        | 2025-12 |           0.0344 |       0.0414 |                 -0.007  |
        """
        stock_market_data = shiller_model.get_stock_market_data()

        if stock_market_data.empty:
            raise ValueError("Shiller's stock market data could not be retrieved.")

        equity_bond_yield_gap = stock_market_model.get_equity_bond_yield_gap(
            stock_market_data["Price"],
            stock_market_data["Earnings"],
            stock_market_data["Long Interest Rate"],
        )

        return finalize_dataset(
            dataset=equity_bond_yield_gap,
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
