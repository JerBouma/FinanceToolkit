"""Economic Activity Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit import helpers
from financetoolkit.economics.helpers import (
    average_monthly_index,
    buffered_start_date,
    check_period_type,
    normalize_requested_countries,
    validate_period,
)
from financetoolkit.economics.sources import (
    bea_model,
    census_model,
    eurostat_model,
    fmp_model as economics_fmp_model,
    frb_model,
    fred_model,
    nber_model,
    nyfed_model,
    oecd_model,
    portwatch_model,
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
class ActivityEconomics:
    """
    Activity and sentiment: consumer and business confidence, the composite leading indicator, share prices, retail sales, industrial production, capacity utilization, housing starts, real personal income, the recession indicator, the Chicago Fed National Activity Index, the Atlanta Fed's GDPNow nowcast, supply chain pressure, chokepoint transits and the economic calendar.
    """

    @handle_errors
    def get_consumer_confidence_index(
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
        Get the Consumer Confidence Index of a variety of countries: how optimistic households are about the economy
        and their own finances, and so how willing they are to spend.

        The Consumer Confidence Index measures how optimistic households are about the economy and their own finances. It
        answers how willing households are to spend, especially on large purchases, a survey reading that arrives before
        the data on consumption.

        The OECD builds it from national household surveys that ask about the expected financial situation of the
        household, the general economic situation, unemployment and the capability of saving. It harmonises the answers
        across countries and adjusts their amplitude so that each series oscillates around a long-run average of 100,
        monthly.

        A value above 100, the long-run average, signals more confidence in the future economic situation than usual:
        consumers are less prone to save and more inclined to spend money on major purchases in the next 12 months. A
        value below the long-run average points to a more pessimistic attitude than usual towards future developments in
        the economy, which may lead households to save more and consume less. Turning points and the direction say more
        than the level, and the index compares best with its own history and with consumption, retail sales and the
        household savings rate of the same country.

        Confidence and spending do not move one for one. Ludvigson (2004) finds that consumer confidence surveys hold some
        information about future consumer spending, but that much of it is also contained in other economic indicators
        such as income, interest rates and stock prices. Answers react to news headlines, petrol prices and politics, so
        confidence can fall sharply without households cutting their spending, and the gap between what people say and
        what they do is widest in such moments. The answers are qualitative balances that show how many households feel
        better or worse, not by how much. The amplitude adjustment is re-estimated as new data arrive, so recent values
        are revised, and the level of 100 is relative to each country's own history, so levels of confidence do not
        compare across countries.

        Close relatives are the business confidence index, the composite leading indicator, the consumer inflation
        expectations, the household savings rate, the retail sales and the total consumption.

        For more information, see the following sources:

        - OECD, Consumer confidence index (CCI):
          https://www.oecd.org/en/data/indicators/consumer-confidence-index-cci.html
        - Ludvigson, S. C. (2004). "Consumer Confidence and Consumer Spending." Journal of Economic Perspectives, 18(2),
          29-50.

        Also known as: consumer sentiment, spending outlook.

        Data source:
        - OECD, Consumer confidence indicator (DSD_STES@DF_CLI, CCICP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_CLI&df[ag]=OECD.SDD.STES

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
            pd.DataFrame: A DataFrame containing the Consumer Confidence Index.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2008-09-01', end_date='2009-03-01')

        economics.get_consumer_confidence_index(countries=['Germany', 'France', 'Portugal'])
        ```

        Which returns:

        |         |   Germany |   France |   Portugal |
        |:--------|----------:|---------:|-----------:|
        | 2008-09 |   98.3529 |  97.6684 |    98.0214 |
        | 2008-10 |   98.228  |  97.6761 |    97.8728 |
        | 2008-11 |   98.1059 |  97.7517 |    97.4371 |
        | 2008-12 |   97.9237 |  97.7033 |    96.956  |
        | 2009-01 |   97.8036 |  97.6175 |    96.6248 |
        | 2009-02 |   97.7333 |  97.5525 |    96.6024 |
        | 2009-03 |   97.7251 |  97.6748 |    96.9086 |
        """
        consumer_confidence_index = oecd_model.get_consumer_confidence_index(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=consumer_confidence_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Consumer Confidence Index",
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
    def get_business_confidence_index(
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
        Get the Business Confidence Index of a variety of countries: how optimistic manufacturers are about
        production, orders and stocks, an early sign of turning points in output.

        The Business Confidence Index measures how optimistic manufacturers are about the months ahead. It answers how
        businesses themselves see production, orders and stocks developing, a survey reading that arrives before the hard
        data on output.

        The OECD builds it from national business tendency surveys of the industry sector, which ask managers about recent
        and expected developments in production, orders and stocks of finished goods; the answers are balances of the
        shares of firms reporting a rise and a fall. The OECD harmonises these balances across countries and adjusts their
        amplitude so that each series oscillates around a long-run average of 100, monthly.

        A value above 100, the long-run average, suggests more confidence in near future business performance than
        usual, and a value below it more pessimism than usual. The direction and the turning points matter more than the
        level: a fall from well above the long-run average is a warning even while the index still reads above it. It is
        used to monitor output growth and to anticipate turning points in economic activity, so it compares best with
        industrial production and the composite leading indicator of the same country, and with its own history. Santero
        and Westerlund (1996) study how such confidence indicators relate to changes in economic activity across OECD
        countries.

        The index covers manufacturing, while services make up most of the output of advanced economies, so it can miss a
        slowdown or recovery that starts elsewhere. Surveys record opinions, which can react to news and politics without
        a change in orders, and the answers are qualitative balances: a reading says how many firms see things improving,
        not by how much. The amplitude adjustment and the long-run average are re-estimated as new data arrive, so recent
        values are revised, and the level of 100 is relative to a country's own history, so it does not compare levels of
        confidence across countries.

        Close relatives are the consumer confidence index, the composite leading indicator, the industrial production
        index, the capacity utilization and the supply chain pressure index.

        For more information, see the following sources:

        - OECD, Business confidence index (BCI):
          https://www.oecd.org/en/data/indicators/business-confidence-index-bci.html
        - Santero, T. and Westerlund, N. (1996). "Confidence Indicators and Their Relationship to Changes in Economic
          Activity." OECD Economics Department Working Papers, No. 170.

        Also known as: BCI, business sentiment.

        Data source:
        - OECD, Business confidence indicator (DSD_STES@DF_CLI, BCICP):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_CLI&df[ag]=OECD.SDD.STES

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
            pd.DataFrame: A DataFrame containing the Business Confidence Index.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2022-09-01', end_date='2023-03-01')

        economics.get_business_confidence_index(countries=['Brazil', 'Canada', 'Costa Rica'])
        ```

        Which returns:

        |         |   Brazil |   Canada |   Costa Rica |
        |:--------|---------:|---------:|-------------:|
        | 2022-09 | 100.2    | 100.557  |      100.704 |
        | 2022-10 |  99.8479 | 100.162  |      100.693 |
        | 2022-11 |  99.5281 |  99.8368 |      100.689 |
        | 2022-12 |  99.3767 |  99.541  |      100.708 |
        | 2023-01 |  99.3373 |  99.2389 |      100.763 |
        | 2023-02 |  99.3642 |  98.909  |      100.879 |
        | 2023-03 |  99.4444 |  98.5588 |      101.063 |
        """
        business_confidence_index = oecd_model.get_business_confidence_index(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=business_confidence_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Business Confidence Index",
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
    def get_composite_leading_indicator(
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
        Get the Composite Leading Indicator (CLI) of a variety of countries: early signals of turning points in the
        business cycle, with values above 100 pointing to growth above the long-term trend.

        The Composite Leading Indicator (CLI) is designed to give early signals of turning points in the business cycle,
        the fluctuation of economic activity around its long-term potential level. It shows short-term economic movements
        in qualitative rather than quantitative terms.

        The OECD publishes it as a harmonised, amplitude-adjusted index at monthly frequency, oscillating around a
        long-run average of 100, for around 22 countries and aggregates. A reading
        above 100 points to above-trend activity ahead and a reading below 100 to below-trend activity.

        The CLI is read for its direction and turning points rather than its level: a reading below 100 that is still
        rising signals a recovery ahead, one above 100 that is falling a slowdown. The latest months are estimated from
        incomplete data and are revised, sometimes enough to change the signal, so a turning point is usually only
        confirmed after several months. It is used alongside business confidence and PMIs to anticipate changes in GDP
        growth by about six to nine months.

        For more information, see the following source:

        - OECD, Composite leading indicator (CLI):
          https://www.oecd.org/en/data/indicators/composite-leading-indicator-cli.html

        Also known as: CLI, leading economic indicator.

        Data source:
        - OECD, Composite leading indicator (DSD_STES@DF_CLI, LI):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_CLI&df[ag]=OECD.SDD.STES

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
            pd.DataFrame: A DataFrame containing the Composite Leading Indicator.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2023-06-01', end_date='2023-12-01')

        economics.get_composite_leading_indicator(countries=['United States', 'United Kingdom', 'Japan'])
        ```

        Which returns:

        |         |   United States |   United Kingdom |   Japan |
        |:--------|----------------:|-----------------:|--------:|
        | 2023-06 |         98.6692 |          98.2998 | 99.8519 |
        | 2023-07 |         98.7456 |          98.5586 | 99.8473 |
        | 2023-08 |         98.8022 |          98.7914 | 99.8444 |
        | 2023-09 |         98.8351 |          99.0011 | 99.8342 |
        | 2023-10 |         98.8582 |          99.1736 | 99.8154 |
        | 2023-11 |         98.9029 |          99.3102 | 99.7915 |
        | 2023-12 |         98.9852 |          99.4431 | 99.7713 |
        """
        composite_leading_indicator = oecd_model.get_composite_leading_indicator(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=composite_leading_indicator,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Composite Leading Indicator",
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
    def get_share_prices(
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
        Get the share price index of a variety of countries: how the prices of the shares traded on each country's
        stock exchanges move over time.

        A share price index measures how the prices of the shares traded on a country's stock exchanges move over time. It
        answers how the stock market of a country has performed in its own currency, in a form that lines up with other
        monthly economic statistics.

        Each country's index is a broad index of its common shares, usually compiled by its stock exchange from daily
        closing prices, and the monthly value is the average of the daily values. It is a price index: it follows the
        market value of the shares in the index and leaves out the dividends a return index would reinvest. The OECD
        publishes it with 2015 = 100, monthly by default or quarterly and yearly.

        Share prices look ahead: they move with expected profits and with the discount rate investors apply, so they often
        turn before the economy does. Fama (1990) finds that the growth of production in the following year explains a
        large part of the variation in annual US stock returns. A level of 120 means prices are 20% above their 2015
        average, so the index compares with its own history and, in growth rates, across countries.

        As a predictor of the economy the stock market is unreliable: Stock and Watson (2003) find that the forecasting
        power of asset prices for output and inflation is unstable, working in some countries and periods and not in
        others. The index leaves out dividends, which understates the return to investors, most of all in markets with
        high dividend yields. It is nominal and in national currency, so inflation and the exchange rate have to be taken
        out before comparing real returns across countries. Monthly averaging smooths and delays the moves of daily
        prices. National indices are dominated by their largest companies, which may earn most of their profits abroad, so
        the index can say more about a few sectors or the world economy than about the country.

        Close relatives are the Shiller stock market data, the long-run asset returns, the equity-bond yield gap, the
        excess CAPE yield, the implied volatility and the consumer confidence index.

        For more information, see the following sources:

        - OECD, Share prices: https://www.oecd.org/en/data/indicators/share-prices.html
        - Fama, E. F. (1990). "Stock Returns, Expected Returns, and Real Activity." The Journal of Finance, 45(4),
          1089-1108.
        - Stock, J. H. and Watson, M. W. (2003). "Forecasting Output and Inflation: The Role of Asset Prices." Journal of
          Economic Literature, 41(3), 788-829.

        Also known as: stock market index, equity index, market performance.

        Data source:
        - OECD, Share prices (DSD_STES@DF_FINMARK, SHARE):
          https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "monthly" (monthly data),
                "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None, which is quarterly when
                the Economics class was initialized with quarterly=True and monthly otherwise.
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
            pd.DataFrame: A DataFrame containing the Share Prices.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2013-01-01", end_date="2025-12-31")

        economics.get_share_prices(countries=['Turkey', 'Belgium', 'Australia'], period='yearly')
        ```

        Which returns:

        |      |    Turkey |   Belgium |   Australia |
        |:-----|----------:|----------:|------------:|
        | 2013 |   96.6029 |   74.3936 |     92.3054 |
        | 2014 |   93.2354 |   87.8382 |     98.611  |
        | 2015 |  100      |  100      |    100      |
        | 2016 |   95.6644 |   95.2324 |     96.0699 |
        | 2017 |  122.746  |  101.514  |    105.648  |
        | 2018 |  126.263  |   96.5515 |    109.205  |
        | 2019 |  123.056  |   92.6847 |    117.326  |
        | 2020 |  140.511  |   77.8758 |    111.188  |
        | 2021 |  187.146  |   91.6789 |    130.475  |
        | 2022 |  369.298  |   93.0484 |    128.367  |
        | 2023 |  785.903  |   97.9468 |    131.286  |
        | 2024 | 1190.71   |  106.289  |    143.996  |
        | 2025 | 1272.13   |  115.355  |    154.686  |
        """
        check_period_type(period)

        period = self._default_period(period, "monthly")

        share_prices = oecd_model.get_share_prices(
            period=period, start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=share_prices,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Share Prices",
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
    def get_retail_sales(
        self,
        inflation_adjusted: bool = False,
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
        Get the advance retail sales (retail and food services) of the United States from the Census Bureau: what
        consumers spend in shops and restaurants each month.

        Retail sales measure nominal spending at retail and food-service establishments, what consumers spend in shops
        and restaurants each month. As a monthly measure of consumer spending, it is one of the inputs of real-time
        (nowcast) GDP estimates such as the Federal Reserve Bank of Atlanta's GDPNow (Higgins, 2014).

        The Census Bureau publishes the advance retail sales of the United States, in millions of US dollars, seasonally
        adjusted, covering retail trade and food services. FRED republishes the same figures.

        The series is nominal, so its growth mixes volume and price changes together. Adjusted for inflation, the sales
        are deflated by the US Consumer Price Index for All Urban Consumers, all items, of the same month (see
        the consumer price index), in the money of its latest month, so their growth is the real change: the change in
        volume. The growth is taken of the deflated level, so the real growth equals (1 + nominal growth) / ($$1 + CPI$$
        growth) - 1 over the same months.

        The formula is as follows, with $$CPI_Latest$$ the index of the latest month:

        - Real Retail Sales = Retail Sales * CPI_Latest / CPI

        The retail sales are a monthly level in millions of US dollars, seasonally adjusted, and the month to month and
        year over year changes are the growth to read; the nominal series includes the price effect. The real series
        divides out the consumer price index so that every month is in the money of the latest month, and its growth is
        the change in volume, which is the figure to set against the change in consumer spending. The series covers
        retail trade and food services only, so it leaves out most spending on services.

        For more information, see the following source:

        - Higgins, P. C. (2014). "GDPNow: A Model for GDP 'Nowcasting'." Federal Reserve Bank of Atlanta Working Paper
          2014-7.

        Also known as: retail trade, consumer spending (proxy).

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Advance Retail Sales: Retail Trade and Food Services (RSAFS):
          https://fred.stlouisfed.org/series/RSAFS
        - U.S. Census Bureau, Advance Monthly Retail Trade and Food Services (adv44X72):
          https://www.census.gov/retail/marts/www/adv44X72.txt
        - U.S. Bureau of Labor Statistics, CPI-U, all items, not seasonally adjusted (CUUR0000SA0):
          https://data.bls.gov/timeseries/CUUR0000SA0
        - Bank for International Settlements, Consumer prices, United States (WS_LONG_CPI):
          https://data.bis.org/topics/CPI

        Args:
            inflation_adjusted (bool, optional): Whether to return the sales deflated by the US
                consumer price index (real sales, in the money of the index's latest month)
                instead of the nominal sales; not available with point_in_time, as the latest
                month's prices were not known before. Defaults to False.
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
            pd.DataFrame: A single-column ("United States") DataFrame of total retail
            and food services sales, in millions of dollars (of the latest month of the
            consumer price index when adjusted for inflation).

        Notes:
        - The data comes from the Census Bureau directly without a FRED API key, and from FRED when a FRED API key is
          set on the Economics class; both give the same figures.
        - The consumer price index is not seasonally adjusted, so the real change is best read over 12 months (a lag
          of 12), and a month without a published index, such as October 2025 or a month whose index is not released
          yet, has no real value.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_retail_sales()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |          700407 |
        | 2025-09-01 |          700948 |
        | 2025-10-01 |          700790 |
        | 2025-11-01 |          705453 |
        | 2025-12-01 |          706264 |
        """
        if inflation_adjusted and self._point_in_time:
            raise InvalidArgumentError(
                "inflation_adjusted=True expresses the retail sales in the prices of the latest "
                "month, which were not known at the earlier publication days. With "
                "point_in_time=True, leave inflation_adjusted out and deflate with "
                "get_consumer_price_index() if needed."
            )

        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise.
        retail_sales = (
            fred_model.get_retail_sales(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else census_model.get_retail_sales()
        )

        if inflation_adjusted:
            consumer_price_index = self._get_consumer_price_index(
                countries=["United States"], period="monthly"
            )
            if "United States" not in consumer_price_index.columns:
                raise ValueError(
                    "There is no monthly US consumer price index to deflate the retail "
                    "sales with."
                )
            price_index = consumer_price_index["United States"].dropna()
            # The sales are dated on the first day of each month and deflated with the
            # index of that month. A month without an index (skipped, or not released yet)
            # has no real value rather than one deflated with the prices of another month.
            months = (
                retail_sales.index.asfreq("M")
                if isinstance(retail_sales.index, pd.PeriodIndex)
                else pd.DatetimeIndex(retail_sales.index).to_period("M")
            )
            retail_sales = retail_sales.mul(
                price_index.iloc[-1] / price_index.reindex(months).to_numpy(), axis=0
            )

        return finalize_dataset(
            dataset=retail_sales,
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
    def get_industrial_production_index(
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
        Get the Industrial Production Index of the United States from the Federal Reserve's G.17 release: the real
        output of manufacturing, mining and utilities.

        The Industrial Production Index measures the real output of manufacturing, mining, and electric and gas utilities
        in the United States. It answers how much the goods-producing part of the economy produces each month, a hard,
        quantity-based measure of physical production rather than a survey of sentiment.

        The Federal Reserve publishes it monthly in its G.17 release, seasonally adjusted, as an index with 2017 = 100,
        and FRED republishes it; without a FRED key it comes from the Federal Reserve's own file, from 1919. The index
        combines several hundred individual series, from tonnes of steel to megawatt hours of electricity, weighted by
        each industry's value added. Where an industry's output cannot be counted directly, the Federal Reserve estimates
        it from inputs such as hours worked or electricity used.

        The index rises in expansions and falls in recessions, and its monthly changes come out within weeks of the
        month's end. The NBER's Business Cycle Dating Committee counts it among the indicators it weighs most when it
        dates US recessions, alongside real personal income less transfers, nonfarm payroll employment, real personal
        consumption expenditures, real manufacturing and trade sales and employment as measured by the household survey.
        Its growth on the same month a year earlier compares with its own history; set against the capacity of the same
        industries it gives the capacity utilization.

        Industry, mining and utilities make up a small and shrinking share of the US economy, so the index can fall while
        services carry the economy forward, and the reverse. Utilities' output follows the weather: a cold winter or a hot
        summer moves it without any change in economic activity. Mining follows oil and gas drilling, and through that the
        oil price. Estimates based on hours worked mix output with productivity. The figures are revised in the following
        months and in an annual revision, which can change the path of recent years.

        Close relatives are the capacity utilization, the business confidence index, the nonfarm payrolls, the real
        personal income, the national activity index and the recession indicator.

        For more information, see the following sources:

        - Board of Governors of the Federal Reserve System, Industrial Production and Capacity Utilization (G.17), About:
          https://www.federalreserve.gov/releases/g17/about.htm
        - National Bureau of Economic Research, Business Cycle Dating Procedure: Frequently Asked Questions:
          https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions

        Also known as: IP index, industrial output.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Industrial Production: Total Index (INDPRO):
          https://fred.stlouisfed.org/series/INDPRO
        - Federal Reserve Board, G.17 Industrial Production, total index (B50001):
          https://www.federalreserve.gov/releases/g17/Current/ipdisk/ip_sa.txt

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
            pd.DataFrame: A single-column ("United States") DataFrame of the
            Industrial Production Index (2017 = 100).

        Notes:
        - The data comes from the Federal Reserve's G.17 release directly without a FRED API key, and from FRED when a
          FRED API key is set on the Economics class; both give the same figures.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date="2025-12-31")

        economics.get_industrial_production_index()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |         101.625 |
        | 2025-09-01 |         101.668 |
        | 2025-10-01 |         101.219 |
        | 2025-11-01 |         101.034 |
        | 2025-12-01 |         101.494 |
        """
        # FRED republishes these figures, so it is used when a key is set and
        # the Federal Reserve Board otherwise.
        industrial_production_index = (
            fred_model.get_industrial_production_index(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else frb_model.get_industrial_production_index()
        )

        return finalize_dataset(
            dataset=industrial_production_index,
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
    def get_capacity_utilization(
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
        Get the capacity utilization of industry: how much of its productive capacity is in use, a sign of slack or of
        inflationary pressure.

        Capacity utilization is the share of the productive capacity of industry that is in use. Output close to capacity
        means firms have little slack: they raise prices sooner and invest to expand. A high utilization rate therefore
        points to inflationary pressure and future investment, while a low one points to slack and, with the output gap,
        to an economy producing below its potential. It moves with the business cycle alongside
        industrial production.

        The two publishers measure it differently, so compare each country with its own history rather than levels
        between the United States and Europe:

        - The Federal Reserve for the United States (G.17 release, the source of FRED's TCU
          series): the capacity utilization of total industry (manufacturing, mining and
          electric and gas utilities), monthly from 1967. It is computed rather than
          surveyed, as the industrial production index over the Federal Reserve's index
          of capacity, the sustainable maximum output, which it estimates from industry
          capacity data and surveys of plant utilization.
        - Eurostat for the euro area, the European Union and around 30 European countries:
          the capacity utilization of manufacturing from the quarterly business survey of
          the Joint Harmonised EU Programme of Business and Consumer Surveys (indicator
          BS-ICU-PC), quarterly from 1980. It is surveyed: manufacturers answer at what
          percentage of full capacity their company operates in the first month of the
          quarter, so the value of a quarter is known in that month.

        Both are seasonally adjusted and a decimal fraction of capacity (0.764 for 76.4%).

        The formula of the Federal Reserve's rate is as follows:

        - Capacity Utilization = Industrial Production Index / Capacity Index

        The capacity utilization is a decimal share of productive capacity in use, so 0.764 is 76.4%. A high share means
        little slack, and firms are more likely to raise prices and invest, while a low share means slack and output
        below potential. The United States and the euro area measure it differently, so read each country against its
        own history rather than against the other's level.

        For more information, see the following sources:

        - Federal Reserve Board, Industrial Production and Capacity Utilization (G.17), About:
          https://www.federalreserve.gov/releases/g17/About.htm
        - European Commission, Business and consumer surveys:
          https://economy-finance.ec.europa.eu/economic-forecast-and-surveys/business-and-consumer-surveys_en

        Also known as: capacity utilisation, plant utilization, TCU, industrial slack.

        Data source:
        - Federal Reserve Board, G.17 Capacity Utilization, total industry (B50001):
          https://www.federalreserve.gov/releases/g17/Current/ipdisk/utl_sa.txt
        - Eurostat, Current level of capacity utilization in manufacturing (ei_bsin_q_r2, BS-ICU-PC):
          https://ec.europa.eu/eurostat/databrowser/view/ei_bsin_q_r2/default/table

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
            pd.DataFrame: A DataFrame containing the Capacity Utilization per country.

        Notes:
        - The rates are the publishers' own figures, published in percent and divided by 100 here.
        - The quarterly US value is the average of its three months, for complete quarters only.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date='2026-09-30')

        economics.get_capacity_utilization(
            countries=['United States', 'Euro Area', 'Germany', 'France']
        )
        ```

        Which returns:

        |        |   United States |   Euro Area |   Germany |   France |
        |:-------|----------------:|------------:|----------:|---------:|
        | 2024Q1 |          0.7629 |       0.789 |     0.809 |    0.809 |
        | 2024Q2 |          0.7664 |       0.787 |     0.797 |    0.807 |
        | 2024Q3 |          0.76   |       0.777 |     0.779 |    0.816 |
        | 2024Q4 |          0.7547 |       0.773 |     0.768 |    0.801 |
        | 2025Q1 |          0.7599 |       0.772 |     0.768 |    0.815 |
        | 2025Q2 |          0.7606 |       0.777 |     0.769 |    0.822 |
        | 2025Q3 |          0.7618 |       0.779 |     0.772 |    0.825 |
        | 2025Q4 |          0.7555 |       0.781 |     0.778 |    0.803 |
        | 2026Q1 |          0.7556 |       0.778 |     0.776 |    0.809 |
        | 2026Q2 |          0.7624 |       0.785 |     0.782 |    0.824 |
        | 2026Q3 |          0.7649 |       0.782 |     0.782 |    0.821 |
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
            "capacity utilization",
        )

        if period == "monthly":
            capacity_utilization = frb_model.get_capacity_utilization()

            # Every country was requested, so the quarterly ones are left out as well.
            if requested is None:
                logger.warning(
                    "The capacity utilization is published monthly for the United States alone, the "
                    "other countries quarterly: use period='quarterly' for them."
                )
            elif other := [
                country for country in requested if country != "United States"
            ]:
                logger.warning(
                    "The capacity utilization of %s is published quarterly, not monthly: "
                    "use period='quarterly' for it.",
                    ", ".join(other),
                )
        else:
            capacity_utilization = self._combine_sources_for(
                [
                    (
                        lambda: eurostat_model.get_capacity_utilization(
                            buffered_start_date(self._start_date, "quarterly"),
                            self._end_date,
                        ),
                        None,
                    ),
                    (
                        lambda: average_monthly_index(
                            frb_model.get_capacity_utilization(), "quarterly"
                        ),
                        "United States",
                    ),
                ],
                countries,
            )

        return finalize_dataset(
            dataset=capacity_utilization,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Capacity Utilization",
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
    def get_housing_starts(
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
        Get the housing starts (new privately-owned housing units started) of the United States from the Census
        Bureau, a leading indicator of construction and the housing market.

        Housing starts count the new privately-owned housing units whose construction began in a month. They answer how
        much new housing builders are putting in the ground, the earliest hard reading of residential investment and of
        the housing market's response to mortgage rates and demand.

        The Census Bureau estimates them in its Survey of Construction from a sample of building permits and of areas that
        issue no permits. A unit counts as started when excavation for the footings or foundation begins, and every unit
        in a multifamily building counts as started when the building does. The series is monthly, in thousands of units
        at a seasonally adjusted annual rate, so 1,350 means that a month's starts, at that pace for a whole year, would
        add 1.35 million homes. FRED republishes it; without a FRED key it comes from the Census Bureau's own file, from
        1959.

        Residential investment leads the broader business cycle: Leamer (2007) finds that it weakened before most post-war
        US recessions, which makes housing starts a leading indicator. Starts react quickly to mortgage rates, since
        higher borrowing costs price out marginal buyers and builders respond by starting fewer homes. They compare best
        with their own history, with building permits, house prices and mortgage rates, and with household formation,
        which sets how many homes the population needs over time.

        The monthly estimate rests on a sample, and the Census Bureau's confidence intervals are often wider than the
        change from one month to the next, so a single month's move is frequently not statistically significant; several
        months together say more. Multifamily starts are lumpy, as one large apartment complex moves the total, and
        weather can delay or advance the start of work. Starts count units, not their size or value, and say nothing about
        whether they are finished: completions can lag starts by many months, and in a downturn some projects stall. The
        estimates are revised in the following months and with the seasonal factors.

        Close relatives are the 30-year mortgage rate, the house prices, the rent prices, the fixed investment and the
        recession indicator.

        For more information, see the following sources:

        - U.S. Census Bureau, New Residential Construction, Methodology:
          https://www.census.gov/construction/nrc/methodology.html
        - Leamer, E. E. (2007). "Housing IS the Business Cycle." NBER Working Paper 13428.

        Also known as: new residential construction.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), New Privately-Owned Housing Units Started: Total Units (HOUST):
          https://fred.stlouisfed.org/series/HOUST
        - U.S. Census Bureau, New Residential Construction, housing units started (`starts_cust`):
          https://www.census.gov/construction/nrc/xls/starts_cust.xlsx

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
            pd.DataFrame: A single-column ("United States") DataFrame of new housing
            starts, in thousands of units, seasonally adjusted annual rate.

        Notes:
        - The data comes from the Census Bureau directly without a FRED API key, and from FRED when a FRED API key is
          set on the Economics class; both give the same figures.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_housing_starts()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |            1291 |
        | 2025-09-01 |            1319 |
        | 2025-10-01 |            1273 |
        | 2025-11-01 |            1319 |
        | 2025-12-01 |            1378 |
        """
        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise.
        housing_starts = (
            fred_model.get_housing_starts(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else census_model.get_housing_starts()
        )

        return finalize_dataset(
            dataset=housing_starts,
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
    def get_real_personal_income(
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
        Get the real personal income excluding current transfer receipts of the United States from the Bureau of
        Economic Analysis: the income households earn, adjusted for inflation.

        Real personal income excluding current transfer receipts is the income US households earn from wages, investments
        and proprietors' income, adjusted for inflation. It answers how much income the economy itself generates for
        households, leaving out what the government adds through benefits.

        The Bureau of Economic Analysis publishes it monthly in its personal income release, and FRED republishes it;
        without a FRED key it comes from the BEA's own file, from 1959. Personal income is the wages, proprietors' income,
        rental income, interest and dividends that persons receive, plus transfers; this series subtracts the current
        transfer receipts and deflates the rest with the price index for personal consumption expenditures. It is in
        billions of chained 2017 dollars at a seasonally adjusted annual rate.

        It deliberately leaves out government transfer payments (such as unemployment insurance and Social Security), so
        that it reflects the income generated by ongoing economic activity rather than the fiscal cushioning that
        automatically increases during a downturn. The NBER's Business Cycle Dating Committee counts it among the
        indicators it weighs most when it dates US recessions, alongside nonfarm payroll employment, industrial
        production, real personal consumption expenditures, real manufacturing and trade sales and employment as measured
        by the household survey. It compares with its own history, in growth rates, and with real consumption: when
        consumption grows faster for long, households save less or borrow more.

        Monthly figures move with one-off payments, such as special dividends, bonuses or a change in the timing of farm
        subsidies, so a single month says little. The figures are revised in the following months and in the BEA's annual
        and comprehensive updates, which can change the path of recent years substantially. Chained dollars do not add up
        across components, and the base year changes with comprehensive updates. Leaving out transfers can also mislead
        the other way: in a recession with large support payments, households' total income can rise while this series
        falls.

        Close relatives are the household savings rate, the total consumption, the nonfarm payrolls, the industrial
        production index, the recession indicator and the wage growth.

        For more information, see the following sources:

        - U.S. Bureau of Economic Analysis, NIPA Handbook: Concepts and Methods of the U.S. National Income and Product
          Accounts: https://www.bea.gov/resources/methodologies/nipa-handbook
        - National Bureau of Economic Research, Business Cycle Dating Procedure: Frequently Asked Questions:
          https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions

        Also known as: RPI less transfers, NBER real income indicator.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Real personal income excluding current transfer receipts (W875RX1):
          https://fred.stlouisfed.org/series/W875RX1
        - U.S. Bureau of Economic Analysis, Real personal income excluding current transfer receipts (W875RX):
          https://apps.bea.gov/national/Release/TXT/NipaDataM.txt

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
            pd.DataFrame: A single-column ("United States") DataFrame of real personal
            income excluding current transfer receipts, in billions of chained 2017
            dollars.

        Notes:
        - The data comes from the Bureau of Economic Analysis directly without a FRED API key, and from FRED when a
          FRED API key is set on the Economics class; both give the same figures.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2020-01-01',
            end_date="2025-12-31",
        )

        economics.get_real_personal_income()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |         16911.2 |
        | 2025-09-01 |         16923.1 |
        | 2025-10-01 |         16921.8 |
        | 2025-11-01 |         16960.6 |
        | 2025-12-01 |         16943.8 |
        """
        # FRED republishes these figures, so it is used when a key is set and the
        # publisher otherwise.
        real_personal_income = (
            fred_model.get_real_personal_income(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else bea_model.get_real_personal_income()
        )

        return finalize_dataset(
            dataset=real_personal_income,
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
    def get_recession_indicator(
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
        Get the NBER-based US recession indicator: 1 in the months the National Bureau of Economic Research dates as a
        recession and 0 otherwise.

        The NBER recession indicator is the US business-cycle chronology of the Business Cycle Dating Committee of the
        National Bureau of Economic Research (NBER), as a monthly series: 1 during the months of an NBER-dated recession
        and 0 otherwise. It answers whether the United States was in recession in a given month, the reference against
        which other indicators are judged.

        The NBER defines a recession as a significant decline in economic activity that is spread across the economy and
        that lasts more than a few months, judged on its depth, diffusion and duration. The Committee determines recession
        dates retrospectively from a broad set of indicators: real personal income less transfers, nonfarm payroll
        employment, real personal consumption expenditures, real manufacturing and trade sales, employment as measured by
        the household survey and industrial production, and on a quarterly basis real GDP and real gross domestic income.
        It does not use the rule of thumb of two consecutive quarters of negative GDP growth. The series runs from the
        month after a business cycle peak through the trough month, the way FRED builds its USREC series; FRED republishes
        it, and without a FRED key it is built from the NBER's own dates.

        The series serves as the recession label to backtest whether other indicators lead, lag or coincide with
        recessions, from the yield curve slope to the Sahm rule, and to condition returns or other data on the phase of
        the cycle.

        The dates are announced long after the fact: the Committee waits until there is no doubt, and its announcements
        have come between four and 21 months after the turning point. A backtest that uses the indicator as if it were
        known in real time therefore looks ahead, as the last months of the series stay 0 until a peak is announced. The
        series is monthly and binary, so it does not show how deep a recession is, and a recession as short as the two
        months of 2020 counts the same as a long one. It covers only the United States; other countries have their own
        committees or none.

        Close relatives are the Sahm rule, the yield curve recession probability, the yield curve slope, the nonfarm
        payrolls, the industrial production index and the real personal income.

        For more information, see the following source:

        - National Bureau of Economic Research, Business Cycle Dating Procedure: Frequently Asked Questions:
          https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions

        Also known as: USREC, NBER recession dummy, business cycle indicator.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), NBER based Recession Indicators for the United States (USREC):
          https://fred.stlouisfed.org/series/USREC
        - National Bureau of Economic Research, US Business Cycle Expansions and Contractions (`business_cycle_dates`):
          https://data.nber.org/cycles/business_cycle_dates.json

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
            pd.DataFrame: A single-column ("United States") DataFrame, 1 during
            NBER-dated recession months and 0 otherwise.

        Notes:
        - Without a FRED API key the data is built from the NBER's business cycle dates directly, the way FRED builds
          USREC, which gives the same figures. When a FRED API key is set on the Economics class, it comes from FRED.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2020-01-01', end_date="2025-12-31")

        economics.get_recession_indicator()
        ```

        Which returns:

        | Date       |   United States |
        |:-----------|----------------:|
        | 2025-08-01 |               0 |
        | 2025-09-01 |               0 |
        | 2025-10-01 |               0 |
        | 2025-11-01 |               0 |
        | 2025-12-01 |               0 |
        """
        # FRED republishes these figures, so it is used when a key is set and
        # the NBER otherwise.
        recession_indicator = (
            fred_model.get_recession_indicator(
                self._start_date, self._end_date, self._fred_api_key
            )
            if self._fred_api_key
            else nber_model.get_recession_indicator()
        )

        return finalize_dataset(
            dataset=recession_indicator,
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
    def get_supply_chain_pressure_index(
        self,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the Global Supply Chain Pressure Index (GSCPI) of the Federal Reserve Bank of New York: how strained
        global supply chains are, in standard deviations from their average, monthly from 1998.

        The Global Supply Chain Pressure Index (GSCPI) of the Federal Reserve Bank of New York measures how strained
        global supply chains are, monthly from 1998. It combines 27 series. Shipping costs come from the Baltic Dry
        Index, the Harpex index of container ship charter rates and the US Bureau of Labor Statistics air freight price
        indices; the rest are the delivery times, backlogs and purchased stocks of the manufacturing purchasing managers'
        surveys of the euro area, China, Japan, South Korea, Taiwan, the United Kingdom and the United States.

        The index is the first principal component of the series after removing the part explained by demand, measured in
        standard deviations from its average: zero is the average pressure and 1 is one standard deviation above it. It
        is not a rate, so it is not a decimal fraction. The index peaked in December 2021 at more than four standard
        deviations, when the reopening after COVID-19 met congested ports.

        The global supply chain pressure index is in standard deviations from its average, so zero is average pressure
        and 1 is one standard deviation above it, and it is not a rate. Because demand is removed from it, a rise points
        to strain on the supply side, such as slower deliveries and higher freight costs, rather than to stronger
        demand. Read its level against its own history, since the components are survey and freight series that do not
        all move together.

        For more information, see the following sources:

        - Benigno, G., di Giovanni, J., Groen, J. J. J., & Noble, A. I. (2022). The GSCPI: A New Barometer of Global
          Supply Chain Pressures. Federal Reserve Bank of New York Staff Reports, 1017.
          https://www.newyorkfed.org/research/staff_reports/sr1017

        Also known as: GSCPI, supply chain pressure, supply chain index, shipping and delivery
        pressure.

        Data source:
        - Federal Reserve Bank of New York, Global Supply Chain Pressure Index (GSCPI):
          https://www.newyorkfed.org/research/policy/gscpi

        Args:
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
            pd.DataFrame: The index in standard deviations from its average, indexed by month
            with a "World" column.

        Notes:
        - The New York Fed re-estimates the whole history with every release, so past months can change slightly.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-05-01', end_date='2026-10-31')

        economics.get_supply_chain_pressure_index()
        ```

        Which returns:

        |         |   World |
        |:--------|--------:|
        | 2026-05 |  1.8017 |
        | 2026-06 |  1.2026 |
        | 2026-07 |  0.9511 |
        | 2026-08 |  1.271  |
        | 2026-09 |  1.3612 |
        | 2026-10 |  1.2619 |
        """
        supply_chain_pressure = nyfed_model.get_supply_chain_pressure_index()

        return finalize_dataset(
            dataset=supply_chain_pressure,
            indicator_name="Supply Chain Pressure Index",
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
    def get_national_activity_index(
        self,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the Chicago Fed National Activity Index (CFNAI): whether the US economy grows faster or slower than its
        trend, monthly from 1967, with its three-month moving average and diffusion index.

        The Chicago Fed National Activity Index (CFNAI) shows whether the US economy grows faster or slower than its
        trend, monthly from 1967. It is a weighted average of 85 monthly indicators of US economic activity in four
        groups: production and income; employment, unemployment and hours; personal consumption and housing; and sales,
        orders and inventories. It is the common factor of the indicators, as Stock and Watson built it, with each
        indicator made stationary and standardized, so the index is in standard deviations: zero is growth at the trend
        rate, a positive value growth above trend and a negative value growth below it.

        The formula is as follows, with $$Weight_i$$ the weight and $$Indicator_i$$ the standardized value of each of the
        85 indicators, and CFNAI(t-1) the index of the month before:

        - CFNAI = sum(i=1..85, Weight_i * Indicator_i)
        - Three Month Moving Average = (CFNAI + CFNAI(t-1) + CFNAI(t-2)) / 3

        Since the monthly index is volatile, the Chicago Fed reads its three-month moving average: values below -0.70
        have historically come with economic contractions, and values above +0.70 more than two years into an expansion
        with rising inflation. The diffusion index, also averaged over three months, measures how widely a change in the
        index is spread over its 85 indicators; values below -0.35 have historically come with contractions.

        For more information, see the following source:

        - Federal Reserve Bank of Chicago, About the Chicago Fed National Activity Index (CFNAI):
          https://www.chicagofed.org/research/data/cfnai/about
        - Stock, J. H., & Watson, M. W. (1999). Forecasting Inflation. Journal of Monetary Economics, 44(2), 293-335.

        Also known as: CFNAI, CFNAI-MA3, Chicago Fed National Activity Index, national activity.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed National Activity Index (CFNAI):
          https://fred.stlouisfed.org/series/CFNAI
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed National Activity Index: Three Month Moving Average
          (CFNAIMA3):
          https://fred.stlouisfed.org/series/CFNAIMA3
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed National Activity Index: Diffusion Index (CFNAIDIFF):
          https://fred.stlouisfed.org/series/CFNAIDIFF

        Args:
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 1967, so any window fits. Defaults to None.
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
            pd.DataFrame: The index ("CFNAI"), its three-month moving average ("CFNAI-MA3") and the
            diffusion index ("Diffusion Index"), in standard deviations, indexed by month.

        Notes:
        - The data is the Federal Reserve Bank of Chicago's, retrieved from FRED, which republishes it with
          attribution to the Chicago Fed; it requires a FRED API key. The index is revised every month as the
          underlying indicators are.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2026-05-01', end_date='2026-10-31', fred_api_key="your_fred_api_key"
        )

        economics.get_national_activity_index()
        ```

        Which returns:

        |         |   CFNAI |   CFNAI-MA3 |   Diffusion Index |
        |:--------|--------:|------------:|------------------:|
        | 2026-05 |   -0.08 |       -0.03 |              0.03 |
        | 2026-06 |    0.03 |        0.02 |              0.11 |
        | 2026-07 |    0.13 |        0.02 |              0.13 |
        | 2026-08 |   -0.13 |        0.01 |              0.08 |
        | 2026-09 |    0.05 |        0.01 |              0.04 |
        | 2026-10 |   -0.06 |       -0.05 |             -0.02 |
        """
        helpers.require_fred_api_key(
            self._fred_api_key, "the Chicago Fed National Activity Index"
        )

        # Asked for in full, so the windows of the first rows shown do not depend on the start date.
        national_activity = fred_model.get_national_activity_index(
            "1967-01-01", self._end_date, self._fred_api_key
        )

        return finalize_dataset(
            dataset=national_activity,
            indicator_name="Chicago Fed National Activity Index",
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
    def get_gdp_nowcast(
        self,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the Atlanta Fed's GDPNow nowcast: the US real GDP growth of the running quarter as the data released so far
        point to, before the Bureau of Economic Analysis publishes it.

        GDPNow is the Federal Reserve Bank of Atlanta's nowcast of US real GDP growth in the running quarter: the growth
        the data released so far point to, before the Bureau of Economic Analysis (BEA) publishes it. It forecasts each
        of the 13 subcomponents of GDP the BEA adds up (such as consumer spending on goods and services, business
        investment, residential investment, government spending, net exports and inventories) from the monthly data
        released during the quarter, with a dynamic factor model and bridge equations, and aggregates them as the BEA
        does (a bottom-up nowcast).

        It is updated six or seven times a month after major releases, so the latest quarter changes until the BEA's
        advance estimate; for a quarter the BEA has published, the value is the final nowcast before that estimate. It is
        a model estimate, not an official forecast of the Atlanta Fed.

        The GDP nowcast is the seasonally adjusted annualized growth rate of real GDP for the running quarter, as a
        decimal, so 0.025 is 2.5% a year for that quarter and not the growth over the quarter. The value changes with
        each update until the BEA's advance estimate, and after that the figure is the last nowcast before the estimate,
        so compare it with the advance estimate only once that is published. It is a model estimate built from the data
        released so far, not a forecast of the Atlanta Fed.

        For more information, see the following sources:

        - Higgins, P. C. (2014). GDPNow: A Model for GDP "Nowcasting". Federal Reserve Bank of Atlanta Working Paper
          2014-7.

        Also known as: GDPNow, GDP nowcast, Atlanta Fed GDPNow, real-time GDP estimate.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), GDPNow (Federal Reserve Bank of Atlanta) (GDPNOW):
          https://fred.stlouisfed.org/series/GDPNOW

        Args:
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 2011, so any window fits. Defaults to None.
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
            pd.DataFrame: The nowcast of the seasonally adjusted annualized growth rate of real GDP as a decimal, indexed
            by quarter with a single "United States" column.

        Notes:
        - The data is the Federal Reserve Bank of Atlanta's, retrieved from FRED, which republishes it with
          attribution to the Atlanta Fed; it requires a FRED API key.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2025-07-01', end_date='2026-12-31', fred_api_key="your_fred_api_key"
        )

        economics.get_gdp_nowcast()
        ```

        Which returns:

        |        |   United States |
        |:-------|----------------:|
        | 2025Q3 |          0.0347 |
        | 2025Q4 |          0.0424 |
        | 2026Q1 |          0.0124 |
        | 2026Q2 |          0.0154 |
        | 2026Q3 |          0.0327 |
        | 2026Q4 |          0.031  |
        """
        helpers.require_fred_api_key(self._fred_api_key, "the GDPNow nowcast")

        # Asked for in full, so the windows of the first rows shown do not depend on the start date.
        nowcast = fred_model.get_gdpnow(
            "2011-01-01", self._end_date, self._fred_api_key
        )

        return finalize_dataset(
            dataset=nowcast,
            indicator_name="GDPNow",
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
    def get_chokepoint_transits(
        self,
        chokepoints: str | list[str] | None = None,
        measure: str = "transits",
        period: str = "daily",
        rounding: int | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get IMF PortWatch's daily ship transits through the world's maritime chokepoints from 2019: how much shipping
        passes the Strait of Hormuz, the Suez Canal and 26 other straits and canals.

        Maritime chokepoints are the straits and canals most of the world's shipping has to pass, such as the Strait of
        Hormuz, the Suez Canal, the Bab el-Mandeb Strait, the Panama Canal, the Malacca Strait and the Bosporus. IMF
        PortWatch counts the ships passing 28 of them every day from 2019. For each chokepoint and day it gives the
        number of ships that passed it (transits) or the estimated cargo they carried (trade volume, in metric tons), by
        ship category: Container, Dry Bulk, General Cargo, Ro-Ro and Tanker, with Cargo (all but tankers) and Total.

        The transits show disruptions to trade as they happen, weeks before trade statistics are published. Tankers
        through the Strait of Hormuz fell from 36 on 28 February 2026 to 5 on 1 March, and when ships avoided the Red
        Sea, the monthly transits of the Bab el-Mandeb Strait fell from 2,438 in October 2023 to 1,013 in February 2024
        while those around the Cape of Good Hope rose from 1,561 to 2,487.

        PortWatch reads the transits from the Automatic Identification System (AIS) signals ships broadcast, as collected
        by satellites for the UN Global Platform. A ship is counted when it crosses a chokepoint's boundary, once per
        transit and not again within 48 hours. Its trade volume is its deadweight tonnage (the most it can carry) times
        its load factor, which PortWatch estimates from the ship's draft and dimensions. It is an estimate: on a day with
        few transits it can be zero while ships passed.

        Also known as: shipping traffic, strait of Hormuz tanker traffic, Suez Canal
        transits, Red Sea shipping, maritime trade disruptions, oil flows.

        Data source:
        - IMF PortWatch (UN Global Platform), Daily Chokepoint Transit Calls and Trade Volume Estimates
          (Daily_Chokepoints_Data):
          https://portwatch.imf.org/pages/chokepoints

        Args:
            chokepoints (str | list[str] | None, optional): The chokepoints, e.g. "Strait
                of Hormuz" or ["Suez Canal", "Cape of Good Hope"], in any casing; a part of
                a name that identifies one chokepoint, such as "Hormuz" or "Suez", works
                too. Defaults to None, which returns all of them.
            measure (str, optional): What is counted. Options are: "transits" (the number of ships),
                "trade_volume" (the estimated cargo they carried in metric tons). Defaults to "transits".
            period (str, optional): The frequency of the data, the sum over each period. Options are: "daily"
                (daily data), "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to "daily".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            growth (bool, optional): Whether to calculate the growth. Defaults to False.
            lag (int, optional): The lag in periods for the growth, e.g. 12 with monthly
                data for the change over a year. Defaults to 1.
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
            pd.DataFrame: The transits or trade volumes by day (or period), with a column
            per ship category, and per chokepoint and ship category when there are several
            chokepoints.

        Notes:
        - Sources: UN Global Platform; IMF PortWatch (portwatch.imf.org).
        - Arslanalp, S., Koepke, R. and Verschuur, J. (2021). "Tracking Trade from Space:
        An Application to Pacific Island Countries." IMF Working Paper No. 2021/225.
        - The days are in Coordinated Universal Time (UTC).
        - With a period, the days are summed by week (Monday to Sunday), month, quarter or year. Only complete periods
          are returned, since PortWatch adds the latest days once a week.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="2026-02-24", end_date="2026-03-03")

        economics.get_chokepoint_transits(chokepoints="Strait of Hormuz", show_columns=["Tanker", "Cargo", "Total"])
        ```

        Which returns:

        |            |   Tanker |   Cargo |   Total |
        |:-----------|---------:|--------:|--------:|
        | 2026-02-24 |       49 |      44 |      93 |
        | 2026-02-25 |       59 |      57 |     116 |
        | 2026-02-26 |       45 |      44 |      89 |
        | 2026-02-27 |       37 |      27 |      64 |
        | 2026-02-28 |       36 |      21 |      57 |
        | 2026-03-01 |        5 |      15 |      20 |
        | 2026-03-02 |        1 |       3 |       4 |
        | 2026-03-03 |        1 |       3 |       4 |
        """
        check_option("measure", measure, ("transits", "trade_volume"))

        frequencies = {
            "daily": "D",
            "weekly": "W",
            "monthly": "M",
            "quarterly": "Q",
            "yearly": "Y",
        }

        if period not in frequencies:
            raise InvalidArgumentError(
                f"period='{period}' is not available. Choose from "
                f"{', '.join(frequencies)}."
            )

        available = portwatch_model.get_chokepoint_names()

        if not available:
            return pd.DataFrame()

        selected: list[str] = []

        # A chokepoint is found by its name, else by a part of it that matches one name.
        for requested in (
            available if chokepoints is None else helpers.split_values(chokepoints)
        ):
            exact = [name for name in available if name.lower() == requested.lower()]
            partial = [name for name in available if requested.lower() in name.lower()]
            matches = exact or partial

            if len(matches) == 1:
                if matches[0] not in selected:
                    selected.append(matches[0])
            else:
                logger.warning(
                    "'%s' %s. The chokepoints are: %s.",
                    requested,
                    "matches several chokepoints" if matches else "is not a chokepoint",
                    ", ".join(available),
                )

        if not selected:
            return pd.DataFrame()

        prefix = "Transits " if measure == "transits" else "Trade Volume "
        transits = {}

        for name, data in zip(
            selected,
            helpers.run_in_parallel(
                portwatch_model.get_chokepoint_transits,
                [(name,) for name in selected],
            ),
            strict=True,
        ):
            if not data.empty:
                columns = [
                    column for column in data.columns if column.startswith(prefix)
                ]
                transits[name] = data[columns].rename(
                    columns=lambda column: column.removeprefix(prefix)
                )

        if not transits:
            return pd.DataFrame()

        dataset = pd.concat(transits, axis=1).sort_index()

        if period != "daily":
            # Only periods whose last day is in the data are complete.
            last_day = dataset.index[-1].to_timestamp()
            dataset = dataset.groupby(dataset.index.asfreq(frequencies[period])).sum(
                min_count=1
            )
            dataset = dataset[
                dataset.index.to_timestamp(how="end").normalize() <= last_day
            ]

        if len(selected) == 1:
            dataset = dataset.droplevel(0, axis=1)

        return finalize_dataset(
            dataset=dataset,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Chokepoint Transits",
            rounding=rounding,
            growth=growth,
            lag=lag,
            standardize=standardize,
            transform=transform,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_economic_calendar(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        countries: str | list[str] | None = None,
        currencies: str | list[str] | None = None,
        impact: str | list[str] | None = None,
        events: str | list[str] | None = None,
        as_series: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the scheduled releases of economic data for every country, such as inflation, employment, GDP and central
        bank decisions, with the consensus estimate and the actual value.

        The economic calendar lists the scheduled releases of economic data, such as inflation, employment, GDP and
        central bank decisions. Each release comes with its previous value, the consensus estimate and, once published,
        the actual value and the change. The estimate versus the actual value is what moves markets: a release far from
        the consensus tends to cause the largest reaction. The impact rates how much a release usually moves the market
        (Low, Medium or High).

        The calendar comes from FinancialModelingPrep and covers well over a hundred countries, from 2013 for most of
        them, so it is best narrowed down by date range, country, currency, impact or event. Filtering on the PMI events
        gives the latest purchasing managers' indices with their consensus, figures that are otherwise only available as
        licensed data.

        Releases quoted in percent, such as an inflation or unemployment rate, are decimals, as is the change, so an
        unemployment rate of 4.1% is 0.041. Releases in other units, such as thousands of jobs or index points, keep
        their values, as do survey levels such as PMIs and confidence indices, which the calendar sometimes labels "%" as
        well. The currency is that of the market a release concerns, not the unit of its value: China's balance of trade
        is in US dollars while its row shows CNY (the yuan figure is the separate "Balance of Trade Yuan").

        Each release is dated by the local date and time of its country, in the time zone of its capital (New York for
        the United States, Luxembourg for the euro area), as it is announced there: Japan's GDP at 8:50 on a Monday in
        Tokyo is on that Monday, although it is still Sunday in UTC. The start and end date select those local dates.

        As time series, the releases give the actual value of every event by the period it covers, with the consensus
        estimate next to it. The series can be analysed further with the Econometrics class, for example how unusual the
        latest value is or how long it has been above or below zero.

        The economic calendar lists each scheduled release with its previous value, its consensus estimate and, once
        published, its actual value, so a surprise is the actual value measured against the consensus rather than
        against the previous value. The impact column is the calendar's own rating of how much a release usually moves
        markets, not a measured reaction. Releases quoted in percent are decimals in the data, so 4.1% is stored as
        0.041, and the change is in the same unit, so compare values only within one unit.

        Also known as: economic calendar, macro calendar, economic releases.

        Data source:
        - FinancialModelingPrep, Economic Data Releases Calendar (economic-calendar):
          https://site.financialmodelingprep.com/developer/docs/stable/economics-calendar

        Args:
            start_date (str, optional): The start date of the releases. Defaults to None, which
                uses this instance's start_date when it was given.
            end_date (str, optional): The end date of the releases. Defaults to None, which uses
                this instance's end_date when it was given, otherwise today.
            countries (str | list[str], optional): The countries to keep, as names (e.g.
                "United States", "Germany", "Euro Area") or codes (e.g. "US", "DE", "EU").
                Defaults to None, which keeps every country.
            currencies (str | list[str], optional): The currencies to keep, e.g. "USD" or
                ["USD", "EUR"]. Defaults to None, which keeps every currency.
            impact (str | list[str], optional): The market impact to keep, one or a list of them. Options
                are: "Low" (low impact), "Medium" (medium impact), "High" (high impact), "All" (every
                release). Defaults to None, which keeps every release.
            events (str | list[str], optional): Parts of event names to keep, matched without
                regard to case, e.g. "PMI" for every purchasing managers' index or ["CPI",
                "Unemployment"]. Defaults to None, which keeps every event.
            as_series (bool, optional): Whether to return the Actual and Estimate of every
                event as time series by the period they cover, with (Country, Event) columns,
                instead of the releases by date. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The economic data releases, indexed by the local date and time of each
            release, or as time series the values of every event by the period they cover.

        Notes:
        - The "Unit" column gives the unit of each release. The "Previous" value is the source's own and can differ
          from the Actual of the release before it, for example after a revision. The first release of a series is the
          first period of its time series.
        - As time series there is a column per country and event, with the consensus as "<event> Estimate". The
          calendar only names the period in the event, such as "Producer Price Index YoY (Oct)", so the period is read
          from it: a month, a quarter "(Q3)", the day a weekly figure ends "(Oct/10)", a year "(2026)" or, for an
          event without one (an interest rate decision), the day of the release. The year is that of the release, or
          the year before when the period starts after the release month (a December figure released in January).
        - Several releases of the same period, such as a flash estimate and the final figure, keep the latest one
          published. A figure published for two consecutive periods on the same day, such as China's January and
          February trade figures, is one release of both and is kept once, under the later period (February), leaving
          January empty; a release without a period, of an event that otherwise has one, is left out.
        - The index is monthly for monthly events, quarterly for quarterly ones and daily, at the last day of each
          period, when events of different frequencies are combined.
        - Without a start date and end date the dates this Economics instance was created with are used, and without
          those the last 90 days. The endpoint returns at most 90 days per request, so a longer range is retrieved in
          90-day windows. This requires a FinancialModelingPrep API key, passed when initializing.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(api_key="FINANCIAL_MODELING_PREP_KEY", end_date="2025-12-31")

        economic_calendar = economics.get_economic_calendar(
            start_date="2026-09-01",
            end_date="2026-09-30",
            countries=["United States", "Euro Area"],
            impact="High",
        )

        economic_calendar[["Country", "Event", "Previous", "Estimate", "Actual"]].head()
        ```

        Which returns:

        | Date                | Country       | Event                              |   Previous |   Estimate |   Actual |
        |:--------------------|:--------------|:-----------------------------------|-----------:|-----------:|---------:|
        | 2026-09-01 09:45:00 | United States | S&P Global Manufacturing PMI (Aug) |     53.9   |       53.2 |   53.9   |
        | 2026-09-01 10:00:00 | United States | ISM Manufacturing PMI (Aug)        |     55.6   |       55.2 |   54.6   |
        | 2026-09-01 10:00:00 | United States | JOLTs Job Openings (Jul)           |      7.182 |        7.3 |    7.271 |
        | 2026-09-03 09:45:00 | United States | S&P Global Services PMI (Aug)      |     54.6   |       56.8 |   56.5   |
        | 2026-09-03 10:00:00 | United States | ISM Services PMI (Aug)             |     54.1   |       54.3 |   55.4   |
        """
        helpers.require_api_key(self._api_key, "the economic calendar")

        economic_calendar = economics_fmp_model.get_economic_calendar(
            api_key=self._api_key,
            start_date=start_date or self._requested_start_date,
            end_date=end_date or self._requested_end_date,
            countries=countries,
            currencies=currencies,
            impact=impact,
            events=events,
        )

        if as_series:
            return economics_fmp_model.get_economic_calendar_series(economic_calendar)

        return economic_calendar
