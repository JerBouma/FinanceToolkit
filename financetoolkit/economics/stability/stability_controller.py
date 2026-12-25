"""Financial Stability Module"""

__docformat__ = "google"

import functools
from collections.abc import Callable

import pandas as pd

from financetoolkit import fmp_model, helpers
from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import (
    aggregate_weekly_series,
    buffered_start_date,
    resample_to_period,
    stop_at_unreachable_sources,
    validate_period,
)
from financetoolkit.economics.sources import (
    bis_model,
    cboe_model,
    esrb_model,
    fmp_model as economics_fmp_model,
    frb_model,
    fred_model,
    gmdb_model,
    ofr_model,
    stoxx_model,
    uncertainty_model,
)
from financetoolkit.economics.stability import credit_model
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
class StabilityEconomics:
    """
    Financial stability and risk: sovereign debt, currency and banking crises, credit to GDP and its gap, the credit impulse, the debt service ratio, stress test scenarios, implied volatility indices, the market risk premium, financial stress and conditions indices, and economic policy uncertainty and geopolitical risk.
    """

    @handle_errors
    def get_sovereign_debt_crisis(
        self,
        countries: list[str] | str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the sovereign debt crisis dummy of a variety of countries from the Global Macro Database (GMDB): whether a
        country was in a sovereign debt crisis in each year.

        A sovereign debt crisis is a year in which a country defaults on or restructures its government debt. The series
        answers whether, and how often, a government failed to pay its creditors on the original terms, the history that
        shapes the risk premium on its debt and the conditions it can borrow on.

        The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) dates these crises in the style of Reinhart
        and Rogoff, as a yearly binary series rather than a continuous economic one: 1 marks a year in which a country was
        in a sovereign debt crisis and 0 a year in which it was not, and the year is blank where the GMDB has no record.
        Reinhart and Rogoff (2009) define a default as the failure to pay principal or interest on the due date or within
        the grace period, and count a restructuring, the rescheduling of debt on terms less favourable to creditors than
        the original ones, as a default too. A crisis can last several years, from the default until the debt is settled.

        The dummy shows where crises cluster, in time and across countries, and serves as the event to study what comes
        before and after a default. Reinhart and Rogoff (2011) find that banking crises often precede or accompany
        sovereign debt crises, as governments take over the debts of banks and see revenue fall in the recession. A
        country's record compares with its own history and with countries of a similar income level.

        A dummy treats a small missed payment and a deep restructuring with large losses for creditors the same, and says
        nothing about the size of the haircut or of the debt involved. Datings differ across chronologies, in which
        defaults count (external debt only, or domestic debt as well, which Reinhart and Rogoff include) and in when a
        crisis ends, so the same country can show different crisis years in different sources. Inflating debt away or
        forcing domestic banks to hold government bonds reduces the real value of debt without a formal default and is not
        counted. Recent years are filled in with a lag.

        Close relatives are the banking crisis and currency crisis indicators, the government debt to GDP ratio, the
        government debt dynamics, the government interest expenditure to revenue ratio and the long-term interest rate.

        For more information, see the following sources:

        - Reinhart, C. M. and Rogoff, K. S. (2009). This Time Is Different: Eight Centuries of Financial Folly. Princeton
          University Press.
        - Reinhart, C. M. and Rogoff, K. S. (2011). "From Financial Crash to Debt Crisis." American Economic Review,
          101(5), 1676-1706.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: sovereign default, debt crisis dummy.

        Data source:
        - Global Macro Database, Sovereign debt crisis (SovDebtCrisis):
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
            pd.DataFrame: A DataFrame containing the Sovereign Debt Crisis dummy

        Notes:
        - The crisis dating stops short of the present and ends in a different year per country (2017 for Argentina,
          for example), so the years after it are NaN rather than 0.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date="1999-01-01", end_date="2005-12-31")

        economics.get_sovereign_debt_crisis(countries=["Argentina", "Ecuador", "Greece"])
        ```

        Which returns:

        |      |   Argentina |   Ecuador |   Greece |
        |:-----|------------:|----------:|---------:|
        | 1999 |           0 |         1 |        0 |
        | 2000 |           0 |         0 |        0 |
        | 2001 |           1 |         0 |        0 |
        | 2002 |           0 |         0 |        0 |
        | 2003 |           0 |         0 |        0 |
        | 2004 |           0 |         0 |        0 |
        | 2005 |           1 |         0 |        0 |
        """

        sovereign_debt_crisis = gmdb_model.get_sovereign_debt_crisis(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=sovereign_debt_crisis,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Sovereign Debt Crisis",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            rounding=rounding,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_currency_crisis(
        self,
        countries: list[str] | str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the currency crisis dummy of a variety of countries from the Global Macro Database (GMDB): whether a
        country was in a currency crisis in each year.

        A currency crisis is a year in which a country's exchange rate depreciates sharply and disorderly or collapses.
        The series answers whether a country's currency lost a large part of its value in a year, an event that raises the
        burden of foreign-currency debt, feeds into inflation and often comes with a recession.

        The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) dates these crises in the style of Reinhart
        and Rogoff, as a yearly binary series rather than a continuous economic one: 1 marks a year in which a country was
        in a currency crisis and 0 a year in which it was not, and the year is blank where the GMDB has no record.
        Reinhart and Rogoff (2009) date a currency crash as an annual depreciation against the US dollar, or the relevant
        anchor currency, of 15% or more. Other chronologies use larger thresholds combined with an acceleration of the
        depreciation: Frankel and Rose (1996) count a depreciation of at least 25% that is also an increase of at least
        10% in the rate of depreciation, and Laeven and Valencia (2020) one of at least 30% that is also at least 10
        percentage points above the year before.

        The dummy shows where crises cluster, in time and across countries, and serves as the event to study what comes
        before and after a collapse. Kaminsky and Reinhart (1999) find that currency crises often follow the start of
        banking crises, the twin crises, and that both tend to follow a boom in credit. A country's record compares with
        its own history and with countries that share its exchange rate regime and inflation record.

        A threshold on the depreciation alone counts any large fall, including steady depreciations in countries with high
        inflation that are not crises in the usual sense, which is why other chronologies add the acceleration condition.
        It misses attacks that a central bank defends with reserves or sharp rate rises, and the depreciations that
        capital controls or an official rate hide while a parallel market rate collapses. A dummy treats a 16% fall and a
        collapse of the currency alike, and different chronologies give different crisis years for the same country.
        Recent years are filled in with a lag.

        Close relatives are the banking crisis and sovereign debt crisis indicators, the exchange rates, the real
        effective exchange rate, the foreign exchange reserves and the current account balance to GDP ratio.

        For more information, see the following sources:

        - Reinhart, C. M. and Rogoff, K. S. (2009). This Time Is Different: Eight Centuries of Financial Folly. Princeton
          University Press.
        - Frankel, J. A. and Rose, A. K. (1996). "Currency Crashes in Emerging Markets: An Empirical Treatment." Journal
          of International Economics, 41(3-4), 351-366.
        - Laeven, L. and Valencia, F. (2020). "Systemic Banking Crises Database II." IMF Economic Review, 68(2), 307-361.
        - Kaminsky, G. L. and Reinhart, C. M. (1999). "The Twin Crises: The Causes of Banking and Balance-of-Payments
          Problems." American Economic Review, 89(3), 473-500.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: currency collapse, exchange rate crisis dummy.

        Data source:
        - Global Macro Database, Currency crisis (CurrencyCrisis):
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
            pd.DataFrame: A DataFrame containing the Currency Crisis dummy

        Notes:
        - The crisis dating stops short of the present and ends in a different year per country, so the years after
          it are NaN rather than 0.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='1990-01-01', end_date="2025-12-31")

        economics.get_currency_crisis(countries='Turkey')
        ```

        Which returns:

        |      |   Turkey |
        |:-----|---------:|
        | 2015 |        0 |
        | 2016 |        0 |
        | 2017 |        0 |
        | 2018 |          |
        | 2019 |          |
        """

        currency_crisis = gmdb_model.get_currency_crisis(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=currency_crisis,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Currency Crisis",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            rounding=rounding,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_banking_crisis(
        self,
        countries: list[str] | str | None = None,
        rolling: int | None = None,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        rounding: int | None = None,
        gmdb_forecasts: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the banking crisis dummy of a variety of countries from the Global Macro Database (GMDB): whether a
        country was in a systemic banking crisis in each year.

        A systemic banking crisis is a year of bank runs, large-scale bank failures or government intervention to prevent
        them. The series answers whether a country's banking system was in distress in a year, an event that typically
        comes with a deep recession, a sharp rise in public debt and a long recovery.

        The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) dates these crises in the style of Reinhart
        and Rogoff, as a yearly binary series rather than a continuous economic one: 1 marks a year in which a country was
        in a systemic banking crisis and 0 a year in which it was not, and the year is blank where the GMDB has no record.
        Reinhart and Rogoff (2009) date a banking crisis by events: bank runs that lead to the closure, merger or public
        takeover of financial institutions, or, without runs, the closure, merger, takeover or large-scale government
        assistance of an important financial institution that marks the start of a string of similar outcomes. Laeven and
        Valencia (2020) require both significant signs of distress in the banking system and significant policy
        intervention, such as extensive liquidity support, large guarantees or nationalisations, which gives a stricter,
        policy-based dating.

        The dummy shows where crises cluster, in time and across countries, and serves as the event to study what comes
        before and after a banking crisis. Kaminsky and Reinhart (1999) find that banking crises often precede currency
        crises and that both tend to follow a boom in credit, and Reinhart and Rogoff (2011) that banking crises often
        precede or accompany sovereign debt crises, as governments take over the debts of banks. The record compares with
        the country's own history and with that of countries with similar financial systems, and alongside the credit to
        GDP gap, the leading signal of credit booms.

        Dating by events depends on when interventions become visible, so the start of a crisis can be dated late, after
        problems built up for years, and its end is uncertain. A dummy treats a crisis in a few banks the same as the
        collapse of the whole system and says nothing about its fiscal cost or the loss of output. Chronologies differ on
        which episodes count as systemic and on their years, so the same country can show different crisis years in
        different sources, and recent years are filled in with a lag.

        Close relatives are the sovereign debt crisis and currency crisis indicators, the credit to GDP gap, the credit to
        GDP ratio, the debt service ratio and the financial stress indices.

        For more information, see the following sources:

        - Reinhart, C. M. and Rogoff, K. S. (2009). This Time Is Different: Eight Centuries of Financial Folly. Princeton
          University Press.
        - Reinhart, C. M. and Rogoff, K. S. (2011). "From Financial Crash to Debt Crisis." American Economic Review,
          101(5), 1676-1706.
        - Laeven, L. and Valencia, F. (2020). "Systemic Banking Crises Database II." IMF Economic Review, 68(2), 307-361.
        - Kaminsky, G. L. and Reinhart, C. M. (1999). "The Twin Crises: The Causes of Banking and Balance-of-Payments
          Problems." American Economic Review, 89(3), 473-500.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: banking panic, financial crisis dummy, systemic banking crisis.

        Data source:
        - Global Macro Database, Banking crisis (BankingCrisis):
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
            pd.DataFrame: A DataFrame containing the Banking Crisis dummy

        Notes:
        - The crisis dating stops short of the present and ends in a different year per country, so the years after
          it are NaN rather than 0.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2005-01-01', end_date="2025-12-31")

        economics.get_banking_crisis(countries=['United States', 'United Kingdom'])
        ```

        Which returns:

        |      |   United States |   United Kingdom |
        |:-----|----------------:|-----------------:|
        | 2005 |               0 |                0 |
        | 2006 |               0 |                0 |
        | 2007 |               1 |                0 |
        | 2008 |               0 |                1 |
        | 2009 |               0 |                0 |
        | 2010 |               0 |                0 |
        | 2011 |               0 |                0 |
        | 2012 |               0 |                0 |
        | 2013 |               0 |                0 |
        | 2014 |               0 |                0 |
        | 2015 |               0 |                0 |
        | 2016 |               0 |                0 |
        | 2017 |               0 |                0 |
        | 2018 |               0 |                0 |
        | 2019 |               0 |                0 |
        | 2020 |               0 |                0 |
        | 2021 |               0 |                0 |
        | 2022 |               0 |                0 |
        | 2023 |               0 |                0 |
        | 2024 |               0 |                0 |
        | 2025 |               0 |                0 |
        """

        banking_crisis = gmdb_model.get_banking_crisis(
            gmd_dataset=self._get_gmdb_dataset(gmdb_forecasts=gmdb_forecasts)
        )

        return finalize_dataset(
            dataset=banking_crisis,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Banking Crisis",
            countries=countries,
            rolling=rolling,
            transform=transform,
            trailing=trailing,
            rounding=rounding,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    def get_credit_to_gdp_gap(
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
        Get the credit-to-GDP gap: how far the ratio of credit to the private non-financial sector to GDP lies above
        or below its long-term trend, in percentage points of GDP.

        The credit-to-GDP gap is how far the ratio of credit to the private non-financial sector to GDP lies above or
        below its long-term trend, in percentage points of GDP. The trend is a one-sided Hodrick-Prescott filter with a
        smoothing parameter of 400,000, which only uses the quarters up to each point, so the gap is what was known at
        the time.

        The credit is all credit to households and non-financial corporations from all lenders, banks and non-banks, at
        market value. The Bank for International Settlements compiles the gap for around 45 economies, quarterly and back
        to the 1950s for some.

        A gap that stays above two percentage points of GDP has preceded most banking crises of the past decades, often
        by several years, which is why Basel III uses it as the guide for the countercyclical capital buffer: banks hold
        extra capital when the gap is wide (Drehmann and Tsatsaronis, 2014). A negative gap means credit grew slower than
        its trend, as it did in most advanced economies after the 2008 crisis.

        For more information, see the following source:

        - Drehmann, M. and Tsatsaronis, K. (2014). "The credit-to-GDP gap and countercyclical capital buffers: questions
          and answers." BIS Quarterly Review, March 2014: https://www.bis.org/publ/qtrpdf/r_qt1403g.htm

        Also known as: credit gap, Basel gap, credit-to-GDP deviation from trend.

        Data source:
        - Bank for International Settlements, Credit-to-GDP gaps (WS_CREDIT_GAP):
          https://data.bis.org/topics/CREDIT_GAPS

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
            pd.DataFrame: The quarterly credit-to-GDP gap as a decimal fraction of GDP
            (-0.05 for five percentage points below the trend), with a column per country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date="2025-12-31")

        economics.get_credit_to_gdp_gap(countries=['United States', 'Euro Area', 'China', 'Japan'])
        ```

        Which returns:

        |        |   United States |   Euro Area |   China |   Japan |
        |:-------|----------------:|------------:|--------:|--------:|
        | 2025Q1 |         -0.126  |     -0.1909 | -0.0443 |  0.0461 |
        | 2025Q2 |         -0.1236 |     -0.1894 | -0.053  |  0.0335 |
        | 2025Q3 |         -0.12   |     -0.1873 | -0.0639 |  0.0418 |
        | 2025Q4 |         -0.1159 |     -0.1815 | -0.0769 |  0.0587 |
        """
        gap = bis_model.get_credit_statistics(
            "WS_CREDIT_GAP",
            # Credit to the private non-financial sector from all lenders, the gap (C)
            # rather than the ratio (A) or its trend (B).
            "Q..P.A.C",
            buffered_start_date(self._start_date, "monthly"),
            self._end_date,
        )

        return finalize_dataset(
            dataset=gap,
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

    # The borrowing sectors of the BIS debt service ratios.
    DEBT_SERVICE_BORROWERS = {"private": "P", "households": "H", "corporations": "N"}

    @handle_errors
    def get_debt_service_ratio(
        self,
        countries: list[str] | str | None = None,
        borrowers: str = "private",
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
        Get the debt service ratio: the share of income that goes to interest payments and repayments of debt.

        The debt service ratio is the share of income that goes to interest payments and repayments of debt. It captures
        both how much is borrowed and at what rate, so it rises when rates go up even if the debt itself does not. It is
        a leading indicator of financial stress: a high debt service ratio held back spending and preceded the downturns
        after several credit booms (Drehmann and Juselius, 2012).

        The Bank for International Settlements computes it for the private non-financial sector of around 30 economies,
        and for households and non-financial corporations separately for about half of them, quarterly from 1999. The
        debt service is interest plus amortisation, assuming the average remaining maturity of the debt, and the income
        is disposable income plus interest paid for households, and gross operating surplus plus interest paid for
        corporations.

        The debt service ratio is the share of income that goes to interest and repayments of debt, so a higher ratio
        leaves less of the income for spending or investment. It rises when interest rates rise even if the debt itself
        is unchanged, so read a rise together with the rate it reflects. The series is computed separately for
        households and corporations, whose incomes are defined differently, so compare each with its own history rather
        than comparing the two levels.

        For more information, see the following sources:

        - Drehmann, M. and Juselius, M. (2012). "Do debt service costs affect macroeconomic and financial stability?"
          BIS Quarterly Review, September 2012: https://www.bis.org/publ/qtrpdf/r_qt1209e.htm
        - Drehmann, M., Illes, A., Juselius, M., & Santos, M. (2015). "How Much Income Is Used for Debt Payments? A
          New Database for Debt Service Ratios." BIS Quarterly Review, September 2015:
          https://www.bis.org/publ/qtrpdf/r_qt1509h.htm

        Also known as: DSR, debt service burden, debt service-to-income ratio.

        Data source:
        - Bank for International Settlements, Debt service ratios (WS_DSR):
          https://data.bis.org/topics/DSR

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            borrowers (str, optional): The borrowing sector. Options are: "private" (households and
                non-financial corporations together), "households" (households), "corporations" (non-financial
                corporations). Defaults to "private", the sector with the
                widest coverage.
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
            pd.DataFrame: The quarterly debt service ratio as a decimal fraction of income,
            with a column per country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date="2025-12-31")

        economics.get_debt_service_ratio(countries=['United States', 'Germany', 'China', 'Japan'])
        ```

        Which returns:

        |        |   United States |   Germany |   China |   Japan |
        |:-------|----------------:|----------:|--------:|--------:|
        | 2025Q1 |           0.14  |     0.123 |   0.189 |   0.15  |
        | 2025Q2 |           0.14  |     0.123 |   0.189 |   0.15  |
        | 2025Q3 |           0.139 |     0.123 |   0.188 |   0.152 |
        | 2025Q4 |           0.139 |     0.122 |   0.188 |   0.154 |
        """
        check_option("borrowers", borrowers, tuple(self.DEBT_SERVICE_BORROWERS))

        debt_service_ratio = bis_model.get_credit_statistics(
            "WS_DSR",
            f"Q..{self.DEBT_SERVICE_BORROWERS[borrowers]}",
            buffered_start_date(self._start_date, "monthly"),
            self._end_date,
        )

        return finalize_dataset(
            dataset=debt_service_ratio,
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

    # The series keys of the BIS total credit statistics per borrowing sector, all from all
    # lenders and as a percentage of GDP. Government debt is taken at nominal value, the
    # valuation the BIS publishes for the most countries; the other sectors at market value.
    CREDIT_BORROWERS = {
        "non_financial": "Q..C.A.M.770.A",
        "private": "Q..P.A.M.770.A",
        "households": "Q..H.A.M.770.A",
        "corporations": "Q..N.A.M.770.A",
        "government": "Q..G.A.N.770.A",
    }

    @handle_errors
    def get_credit_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        borrowers: str = "private",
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
        Get the total credit to a non-financial sector as a share of GDP: all loans and debt securities owed by
        households, non-financial corporations or the government.

        Total credit to a non-financial sector is all the loans and debt securities that households, non-financial
        corporations or the government owe, as a share of GDP. The lender can be anyone: banks, other financial
        institutions, foreign lenders or bond holders. It measures how leveraged an economy is and where the debt sits,
        such as the high corporate debt in China or the high household debt in Australia and Canada.

        Unlike bank lending alone, it also counts market and cross-border funding, so it is comparable across countries
        where companies borrow from banks (the euro area, Japan) and where they issue bonds (the United States). The Bank
        for International Settlements compiles it from national financial accounts for around 45 economies, quarterly and
        back to the 1940s for some.

        For more information, see the following source:

        - Bank for International Settlements, How much does the private sector really borrow - a new database for total
          credit to the private non-financial sector. BIS Quarterly Review, March 2013:
          https://www.bis.org/publ/qtrpdf/r_qt1303h.htm

        Also known as: total credit to GDP, debt to GDP by sector, private debt to GDP,
        leverage ratio of the economy.

        Data source:
        - Bank for International Settlements, Total credit to the non-financial sector (WS_TC):
          https://data.bis.org/topics/TOTAL_CREDIT

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            borrowers (str, optional): The borrowing sector. Options are: "private" (households and
                non-financial corporations), "households" (households), "corporations" (non-financial
                corporations), "government" (the government, at nominal value), "non_financial" (all three
                together). Defaults to "private", the measure behind the
                credit-to-GDP gap.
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
            pd.DataFrame: The quarterly credit as a decimal fraction of GDP (1.5 for 150% of
            GDP), with a column per country.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2025-01-01', end_date="2025-12-31")

        economics.get_credit_to_gdp_ratio(countries=['United States', 'Euro Area', 'China', 'Japan'])
        ```

        Which returns:

        |        |   United States |   Euro Area |   China |   Japan |
        |:-------|----------------:|------------:|--------:|--------:|
        | 2025Q1 |           1.416 |       1.553 |   2.019 |   1.71  |
        | 2025Q2 |           1.41  |       1.545 |   2.018 |   1.701 |
        | 2025Q3 |           1.406 |       1.537 |   2.015 |   1.713 |
        | 2025Q4 |           1.402 |       1.533 |   2.008 |   1.734 |
        """
        check_option("borrowers", borrowers, tuple(self.CREDIT_BORROWERS))

        credit = bis_model.get_credit_statistics(
            "WS_TC",
            self.CREDIT_BORROWERS[borrowers],
            buffered_start_date(self._start_date, "monthly"),
            self._end_date,
        )

        return finalize_dataset(
            dataset=credit,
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
    def get_credit_impulse(
        self,
        countries: list[str] | str | None = None,
        borrowers: str = "private",
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the credit impulse of a variety of countries: the change in the flow of new credit as a share of GDP, a
        leading indicator of private demand.

        The credit impulse is the change in the flow of new credit as a share of GDP, a leading indicator of private
        demand. Spending follows new borrowing, not the stock of debt, so GDP growth moves with the change in the flow of
        credit. Biggs, Mayer and Pick (2009) show that this explains recoveries without credit growth: demand recovers
        once borrowing stops falling, while the stock of credit still shrinks.

        The new credit is that of the last year, against the GDP of that year, and the impulse compares it with the year
        before, the year-over-year impulse of Biggs. The formula is as follows, with $$X(t-4)$$ the value four quarters
        earlier:

        - New Credit = Credit - Credit(t-4)
        - Credit Impulse = New Credit / GDP - New Credit(t-4) / GDP(t-4)

        Credit is the Bank for International Settlements' total credit to the non-financial sector (see
        the credit to GDP ratio) in national currency, adjusted for breaks, from all lenders, quarterly for around 45
        economies.

        The credit impulse is the change in new credit as a share of GDP, so a positive value means new borrowing rose
        relative to the economy compared with a year earlier, and a negative value means it fell. It is read as the
        direction of private demand rather than as a level, so a falling impulse can weigh on growth even while the
        stock of credit still rises. Because it compares one year's flow with the year before, read the trend across
        several quarters rather than a single quarter's move.

        The new credit line is the year's rise in the credit stock, a flow in national currency. When it falls from the
        year before, the impulse is negative even if the stock of credit still grows, which is the case the impulse is
        built to show.

        For more information, see the following source:

        - Biggs, M., Mayer, T., & Pick, A. (2009). "Credit and Economic Recovery." De Nederlandsche Bank Working Paper
          No. 218.

        Also known as: credit impulse, change in new credit, credit flow, second derivative of credit, Chinese credit
        impulse.

        Data source:
        - Bank for International Settlements, Total credit to the non-financial sector (WS_TC):
          https://data.bis.org/topics/TOTAL_CREDIT

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            borrowers (str, optional): The borrowing sector. Options are: "private" (households and
                non-financial corporations), "households" (households), "corporations" (non-financial
                corporations), "government" (the government, at nominal value), "non_financial" (all three
                together). Defaults to "private".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: at least a year of quarterly impulses before the start date, so a longer
                window needs an earlier start_date. Defaults to None.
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
            pd.DataFrame: The quarterly credit impulse as a decimal fraction of GDP (0.02 for 2% of GDP), with a
            column per country.

        Notes:
        - GDP is the sum of the last four quarters that the BIS divides the credit by, taken from its credit-to-GDP
          ratio, which it rounds to a tenth of a percentage point, so GDP is exact to about a twentieth of a percent.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date="2025-12-31")

        economics.get_credit_impulse(countries=['United States', 'Euro Area', 'China', 'Japan'])
        ```

        Which returns:

        |        |   United States |   Euro Area |   China |   Japan |
        |:-------|----------------:|------------:|--------:|--------:|
        | 2024Q1 |         -0.0339 |     -0.0333 | -0.0221 |  0.0169 |
        | 2024Q2 |         -0.0123 |     -0.0149 | -0.0248 |  0.015  |
        | 2024Q3 |          0.002  |      0.0043 | -0.0211 | -0.0175 |
        | 2024Q4 |         -0.0043 |      0.0035 | -0.0195 | -0.0074 |
        | 2025Q1 |         -0.0059 |      0.0162 | -0.0172 | -0.0299 |
        | 2025Q2 |         -0.0108 |      0.009  | -0.0102 | -0.0203 |
        | 2025Q3 |         -0.0125 |      0.0094 | -0.0184 |  0.0369 |
        | 2025Q4 |          0.0156 |      0.0068 | -0.0204 |  0.037  |
        """
        check_option("borrowers", borrowers, tuple(self.CREDIT_BORROWERS))

        # Two years of new credit before the start date, as the impulse compares the new credit
        # of a year with that of the year before.
        start_date = buffered_start_date(self._start_date, "quarterly")
        ratio_key = self.CREDIT_BORROWERS[borrowers]
        credit_to_gdp = bis_model.get_credit_statistics(
            "WS_TC", ratio_key, start_date, self._end_date
        )
        # The same series in national currency, which the BIS model divides by 100 like a percentage.
        credit = (
            bis_model.get_credit_statistics(
                "WS_TC", ratio_key.replace(".770.", ".XDC."), start_date, self._end_date
            )
            * 100
        )
        shared_countries = credit.columns.intersection(credit_to_gdp.columns)
        credit = credit[shared_countries]
        gross_domestic_product = credit / credit_to_gdp[shared_countries].reindex(
            credit.index
        )

        credit_impulse = credit_model.get_credit_impulse(credit, gross_domestic_product)

        return finalize_dataset(
            dataset=credit_impulse,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Credit Impulse",
            rolling=rolling,
            transform=transform,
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
    @stop_at_unreachable_sources()
    def get_implied_volatility(
        self,
        markets: list[str] | str | None = None,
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
        Get the implied volatility the option markets price, by market and time to expiry: the volatility indices of
        Cboe, STOXX and ICE.

        Implied volatility is the volatility the option markets price: the market's expectation of how much prices will
        move until the options expire. Its term structure, how it rises or falls with the time to expiry, is the
        market-consistent target for calibrating the volatility of equity, rate and commodity models. The volatility
        indices of Cboe, STOXX and ICE publish it per market and maturity.

        The markets and their maturities:
        - "US Equity": S&P 500 options, the Cboe VIX family: 9 days (VIX9D, from 2011), 1
          month (VIX, from 1990), 3 months (VIX3M), 6 months (VIX6M) and 1 year (VIX1Y, from
          2007).
        - "Euro Area Equity": EURO STOXX 50 options, the VSTOXX sub-indices from 1 to 24
          months, from 1999.
        - "Emerging Markets Equity": options on the MSCI Emerging Markets ETF (Cboe VXEEM),
          1 month, from 2011.
        - "US Equity Volatility": the volatility of the VIX itself (Cboe VVIX), 1 month, from
          2006.
        - "US Treasury Bonds": options on the 20+ year Treasury bond ETF (Cboe VXTLT), the
          price volatility of long Treasuries, 1 month, from 2004.
        - "Crude Oil" and "Gold": options on the oil and gold ETFs (Cboe OVX and GVZ), 1
          month, from 2009.
        - "US Treasury Rates": the ICE BofA MOVE index, the normal (basis point) volatility of
          Treasury yields implied by 1-month options on 2, 5, 10 and 30-year Treasuries, from
          2002.
        - "Japan Government Bonds": the S&P/JPX JGB VIX, from options on JGB futures, 1
          month, from 2015.

        The volatility is a decimal fraction per annum (0.155 for a VIX of 15.5), and the MOVE a decimal yield change per
        annum (0.0105 for a MOVE of 105 basis points). The Cboe SKEW index is not included since it is not a volatility.

        The implied volatility is a decimal per annum, so 0.155 is a VIX of 15.5, and it is read across the maturities
        as the term structure: a rising curve means the market prices more volatility further out than now. The indices
        differ in the market and the instrument, such as the bond volatility or the oil index, so a level is comparable
        only with the same index's history. Use the term structure as a target for calibrating models, because it is the
        volatility the option prices imply rather than a realized volatility.

        For more information, see the following paper:

        - Whaley, R. E. (1993). "Derivatives on Market Volatility: Hedging Tools Long Overdue." The Journal of
          Derivatives, 1(1), 71-84.

        Also known as: VIX, VSTOXX, MOVE index, volatility term structure, implied
        volatility index, fear index.

        Data source:
        - Cboe, volatility indices (VIX9D, VIX, VIX3M, VIX6M, VIX1Y, VXEEM, VVIX, VXTLT, OVX, GVZ):
          https://www.cboe.com/us/indices/
        - STOXX, VSTOXX sub-indices (V6I1 to V6I8):
          https://www.stoxx.com/document/Indices/Current/HistoricalData/h_v6i1.txt
        - FinancialModelingPrep, Index Historical Price, ICE BofA MOVE and S&P/JPX JGB VIX (^MOVE, ^SPJGBV)
          (historical-price-eod/light):
          https://site.financialmodelingprep.com/developer/docs/stable/index-historical-price-eod-light

        Args:
            markets (list[str] | str | None, optional): The markets to retrieve. Options are:
                "US Equity", "Euro Area Equity", "Emerging Markets Equity", "US Equity
                Volatility", "US Treasury Bonds", "Crude Oil", "Gold", "US Treasury Rates" and
                "Japan Government Bonds". Defaults to None, which retrieves every market, with
                "US Treasury Rates" (the MOVE) and "Japan Government Bonds" (the JGB VIX) only
                when an API key is set.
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
            pd.DataFrame: The implied volatility as decimals, indexed by date with a column per
            market and maturity.

        Notes:
        - The MOVE and the JGB VIX require a FinancialModelingPrep API key on the Economics class.
        - There is one column per market and maturity. Weekly and monthly periods take the value on the last trading
          day of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-04-01', end_date='2026-09-30')

        implied_volatility = economics.get_implied_volatility(
            markets=['US Equity', 'Euro Area Equity'], period='monthly'
        )

        implied_volatility['US Equity']
        ```

        Which returns:

        |         |     9D |     1M |     3M |     6M |     1Y |
        |:--------|-------:|-------:|-------:|-------:|-------:|
        | 2026-04 | 0.1437 | 0.1689 | 0.2008 | 0.2261 | 0.2365 |
        | 2026-05 | 0.1259 | 0.1532 | 0.1866 | 0.216  | 0.2306 |
        | 2026-06 | 0.1373 | 0.1645 | 0.19   | 0.215  | 0.2303 |
        | 2026-07 | 0.1305 | 0.1599 | 0.1902 | 0.2134 | 0.2294 |
        | 2026-08 | 0.1234 | 0.1492 | 0.1753 | 0.2017 | 0.2187 |
        | 2026-09 | 0.142  | 0.1634 | 0.1837 | 0.2035 | 0.218  |
        """
        period = validate_period(
            period, ["daily", "weekly", "monthly"], "implied volatility"
        )

        # Financial Modeling Prep failing for the MOVE (unreachable, rate limited, which it
        # logs) would fail alike for the JGB VIX, after its own retries, so it is not asked.
        fmp_failed: list[str] = []

        fmp = functools.partial(
            economics_fmp_model.get_volatility_index,
            end_date=self._end_date,
            failed=fmp_failed,
        )

        sources: dict[str, Callable[[str], pd.DataFrame]] = {
            "US Equity": lambda start: cboe_model.get_term_structure(
                {
                    "9D": "VIX9D",
                    "1M": "VIX",
                    "3M": "VIX3M",
                    "6M": "VIX6M",
                    "1Y": "VIX1Y",
                }
            ),
            "Euro Area Equity": lambda start: stoxx_model.get_vstoxx_term_structure(),
            "Emerging Markets Equity": lambda start: cboe_model.get_term_structure(
                {"1M": "VXEEM"}
            ),
            "US Equity Volatility": lambda start: cboe_model.get_term_structure(
                {"1M": "VVIX"}
            ),
            "US Treasury Bonds": lambda start: cboe_model.get_term_structure(
                {"1M": "VXTLT"}
            ),
            "Crude Oil": lambda start: cboe_model.get_term_structure({"1M": "OVX"}),
            "Gold": lambda start: cboe_model.get_term_structure({"1M": "GVZ"}),
        }
        keyed: dict[str, Callable[[str], pd.DataFrame]] = {
            # The MOVE is in basis points and the JGB VIX in percent; both are divided by
            # 100 below with the other indices, so the MOVE is first divided by another 100.
            "US Treasury Rates": functools.partial(fmp, "^MOVE", 0.01, self._api_key),
            "Japan Government Bonds": functools.partial(
                fmp, "^SPJGBV", 1, self._api_key
            ),
        }

        if markets is None and self._api_key:
            sources.update(keyed)
        elif markets is not None:
            requested = [markets] if isinstance(markets, str) else list(markets)
            if missing_key := [
                market for market in requested if market in keyed and not self._api_key
            ]:
                logger.warning(
                    "%s requires a FinancialModelingPrep API key, passed with the api_key "
                    "parameter of the Economics class.",
                    ", ".join(missing_key),
                )
            sources.update(
                {
                    market: source
                    for market, source in keyed.items()
                    if self._api_key and market in requested
                }
            )
            sources.update(
                {
                    market: lambda start: pd.DataFrame()
                    for market in keyed
                    if market in requested and market not in sources
                }
            )

        implied_volatility = self._collect_country_curves(
            sources, markets, period, "implied volatility"
        )

        if not implied_volatility.empty:
            # The indices are quoted in percent.
            implied_volatility = implied_volatility / 100
            implied_volatility.columns.names = ["Market", "Maturity"]

        return finalize_dataset(
            dataset=implied_volatility,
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
    def get_stress_test_scenario(
        self,
        scenario: str = "adverse",
        authority: str = "federal_reserve",
        countries: list[str] | str | None = None,
        year: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the scenarios regulators publish for their stress tests: documented paths of the economy and financial
        markets under a baseline and an adverse scenario.

        A stress test scenario is a documented path of the economy and financial markets under a baseline and an adverse
        scenario, as regulators publish them for their stress tests. They are the stresses banks and insurers are tested
        against, and serve as calibration and validation targets for scenario generators.

        Two authorities publish them:
        - The Federal Reserve: its supervisory stress test, quarterly over 13 quarters. For
          the United States: real and nominal GDP and disposable income growth,
          unemployment, CPI inflation, the 3-month, 5-year and 10-year Treasury rates, the
          BBB corporate yield, the mortgage and prime rate, the Dow Jones Total Stock Market
          Index, house and commercial real estate price indices and the VIX; for the euro
          area, developing Asia, Japan and the United Kingdom: GDP growth, inflation and the
          dollar exchange rate. The historic scenario holds the history of the same
          variables from 1976. Each year's test is published in February, from 2025.
        - The European Systemic Risk Board (ESRB): the macro-financial scenario it designs
          for the EU-wide bank stress test of the EBA, yearly over three years: GDP growth,
          inflation, unemployment, residential and commercial real estate prices and
          long-term rates for every EU member and the main other economies, stock prices by
          region, commodity prices, iTraxx credit spreads and euro exchange rates. The
          historic scenario holds the starting point. Only the latest exercise is available.

        The Federal Reserve's growth and inflation variables (GDP, disposable income and CPI, and the international GDP
        growth and inflation) are annualized quarter-on-quarter rates, as the Federal Reserve publishes them, so a "Real
        GDP growth" of -0.054 is a quarterly contraction of about 1.4%.

        Growth rates, inflation, interest rates, spreads and the VIX are decimal fractions (0.054 for 5.4%); price index
        levels, the stock market index and exchange rates are as published.

        The stress test scenarios are the paths regulators set for the economy and markets under a baseline and an
        adverse case, so they are assumed values for testing banks and insurers, not forecasts. Read the adverse path
        against the baseline, and against the historic scenario, to see how severe the stress is, since the two
        authorities define their variables differently. The scenarios are targets for checking a scenario generator or a
        model, so a result that fails to reproduce them says something about the model.

        Also known as: supervisory scenarios, CCAR, DFAST, EBA stress test, adverse
        scenario, severely adverse scenario.

        Data source:
        - Federal Reserve Board, Supervisory stress test scenarios (Supervisory_Baseline,
          Supervisory_Severely_Adverse, Historic): https://www.federalreserve.gov/supervisionreg/dfast-archive.htm
        - European Systemic Risk Board, EU-wide stress test macro-financial scenario (macrofinancialscenario):
          https://www.esrb.europa.eu/mppa/stress/html/index.en.html

        Args:
            scenario (str, optional): The stress test scenario. Options are: "baseline" (the baseline
                scenario), "adverse" (the adverse scenario, for the Federal Reserve its severely adverse
                scenario), "historic" (the history or starting point of the variables). Defaults to
                "adverse".
            authority (str, optional): The authority that sets the scenarios. Options are:
                "federal_reserve" (the Federal Reserve), "esrb" (the European Systemic Risk Board). Defaults
                to "federal_reserve".
            countries (list[str] | str | None, optional): The countries (or regions) to
                include. Defaults to None, which includes all of them.
            year (int | None, optional): The year of the Federal Reserve's stress test, from
                2025. Defaults to None, which takes the latest.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Economics class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The scenario, indexed by quarter or year with a column per country
            and variable.

        Notes:
        - The year of the Federal Reserve's test defaults to the latest.
        - The columns are per country (or region, index, commodity or currency pair) and variable.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(end_date="2025-12-31")

        stress_test = economics.get_stress_test_scenario(countries='United States')

        stress_test['United States'][
            ['Real GDP growth', 'Unemployment rate', '10-year Treasury yield', 'BBB corporate yield']
        ].head()
        ```

        Which returns:

        |        |   Real GDP growth |   Unemployment rate |   10-year Treasury yield |   BBB corporate yield |
        |:-------|------------------:|--------------------:|-------------------------:|----------------------:|
        | 2026Q1 |            -0.054 |               0.059 |                    0.031 |                 0.075 |
        | 2026Q2 |            -0.049 |               0.072 |                    0.027 |                 0.082 |
        | 2026Q3 |            -0.038 |               0.082 |                    0.024 |                 0.081 |
        | 2026Q4 |            -0.027 |               0.09  |                    0.023 |                 0.079 |
        | 2027Q1 |            -0.014 |               0.095 |                    0.023 |                 0.075 |
        """
        check_option("scenario", scenario, ("baseline", "adverse", "historic"))
        check_option("authority", authority, ("federal_reserve", "esrb"))

        if authority == "federal_reserve":
            stress_test = frb_model.get_supervisory_scenario(scenario, year)
        elif authority == "esrb":
            if year is not None:
                logger.info(
                    "The ESRB scenario is always the latest exercise, so year is not used."
                )
            stress_test = esrb_model.get_macro_financial_scenario(scenario)
        else:
            raise InvalidArgumentError(
                f"The authority must be 'federal_reserve' or 'esrb', not {authority!r}."
            )

        if countries is not None and not stress_test.empty:
            requested = [countries] if isinstance(countries, str) else list(countries)
            available = stress_test.columns.get_level_values(0)

            if unavailable := [
                country for country in requested if country not in available
            ]:
                logger.warning(
                    "The %s scenario has no %s. It covers %s.",
                    authority,
                    ", ".join(unavailable),
                    ", ".join(dict.fromkeys(available)),
                )

            stress_test = stress_test.loc[:, available.isin(requested)]

        # A scenario runs into the future, so only the history is cut to the dates.
        historic = scenario == "historic"

        return finalize_dataset(
            dataset=stress_test,
            start_date=self._start_date if historic else None,
            end_date=self._end_date if historic else None,
            default_rounding=self._rounding,
            rounding=rounding,
            axis="rows",
            row_slice=historic,
            apply_slice=historic,
            dropna=True,
        )

    @handle_errors
    def get_market_risk_premium(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the market risk premium per country: the extra return investors demand for holding equities over a
        risk-free investment.

        The market risk premium is the extra return investors demand for holding equities over a risk-free investment. It
        answers what return an equity investor in a given country should require on top of the risk-free rate, the input
        that turns a beta into a cost of equity.

        The table gives two premiums per country: the country risk premium, which compensates for the additional risk of
        the country itself, and the total equity risk premium, which is the premium of a mature market plus that country
        risk premium. Both follow the approach of Damodaran (2012): the mature market premium is the equity risk premium
        of a market with no default risk, and the country risk premium is the country's default spread, from its
        sovereign rating or credit default swaps, scaled by how much more volatile its equities are than its government
        bonds. The result is a table with one row per country, the latest estimates rather than a history, with both
        premiums as decimal fractions (0.0446 for 4.46%).

        The formula for the total equity risk premium is as follows:

        - Total Equity Risk Premium = Mature Market Equity Risk Premium + Country Risk Premium

        Where the country risk premium is zero for a market without default risk, so its total premium equals the mature
        market premium.

        The market risk premium is a key input of the Capital Asset Pricing Model (CAPM) and with that of the cost of
        equity and the WACC. In the CAPM the cost of equity is the risk-free rate plus beta times the total equity risk
        premium. The premium that applies to a company is that of the country where it earns its revenue rather than where
        it is listed (weighted by revenue for a company active in several countries), with a risk-free rate consistent
        with the one the premium was estimated against.

        The premiums are estimates, not observed prices: the mature market premium depends on the method behind it, and
        historical and implied premiums differ, while a premium based on ratings moves in steps when a rating changes and
        lags the market. The premiums are in US dollar terms, so a cost of equity in another currency needs the inflation
        difference between the two added. Adding a country premium on top of a beta estimated against a local index can
        count country risk twice, and a snapshot taken at one date is stale after a market shock.

        Close relatives are the implied equity risk premium, the excess CAPE yield, the equity-bond yield gap and the cost
        of equity and weighted average cost of capital of the Toolkit.

        For more information, see the following sources:

        - Damodaran, A. (2012). Investment Valuation: Tools and Techniques for Determining the Value of Any Asset. Wiley,
          3rd edition.
        - Damodaran, A. (2024). "Equity Risk Premiums (ERP): Determinants, Estimation, and Implications - The 2024
          Edition." SSRN Working Paper.
        - Damodaran, A., Country Default Spreads and Risk Premiums:
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html

        Also known as: equity risk premium, MRP.

        Data source:
        - FinancialModelingPrep, Market Risk Premium (market-risk-premium):
          https://site.financialmodelingprep.com/developer/docs/stable/market-risk-premium

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The country and total equity risk premium per country, as decimals
            (0.0446 for 4.46%).

        Notes:
        - The same data is available from the Toolkit's market risk premium; both share one cached copy. This requires a
          FinancialModelingPrep API key, passed when initializing.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(api_key="FINANCIAL_MODELING_PREP_KEY", end_date="2025-12-31")

        market_risk_premium = economics.get_market_risk_premium()

        market_risk_premium.loc[["United States", "Germany", "Japan", "Brazil", "India"]]
        ```

        Which returns:

        | Country       | Continent     |   Country Risk Premium |   Total Equity Risk Premium |
        |:--------------|:--------------|-----------------------:|----------------------------:|
        | United States | North America |                 0.0023 |                      0.0446 |
        | Germany       | Europe        |                 0      |                      0.0423 |
        | Japan         | Asia          |                 0.0091 |                      0.0514 |
        | Brazil        | South America |                 0.0324 |                      0.0747 |
        | India         | Asia          |                 0.0285 |                      0.0708 |
        """
        helpers.require_api_key(self._api_key, "the market risk premium")

        # Published per country rather than per ticker, so it is one cache entry, the
        # same one Toolkit.get_market_risk_premium uses.
        if self._cache is not None:
            cached_premium = self._cache.get(
                source=policy_model.FINANCIAL_MODELING_PREP,
                dataset="market_risk_premium",
                entity=policy_model.MARKET_RISK_PREMIUM_ENTITY,
            )
            if cached_premium is not None:
                return cached_premium

        market_risk_premium = fmp_model.get_market_risk_premium(api_key=self._api_key)

        if self._cache is not None and not market_risk_premium.empty:
            self._cache.set(
                source=policy_model.FINANCIAL_MODELING_PREP,
                dataset="market_risk_premium",
                entity=policy_model.MARKET_RISK_PREMIUM_ENTITY,
                data=market_risk_premium,
            )

        return market_risk_premium

    @handle_errors
    def get_ofr_financial_stress_index(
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
        Get the OFR Financial Stress Index: how stressed global financial markets are, daily from 2000, with the
        contribution of credit, equity valuation, safe assets, funding and volatility, and of the United States,
        other advanced economies and emerging markets.

        The OFR Financial Stress Index measures how stressed global financial markets are, daily from 2000. The Office of
        Financial Research builds it from 33 financial market variables (yield spreads, valuation measures, interest
        rates, implied and realized volatilities) with a dynamic factor model, which weights each variable by how it
        moves with the others, measured against its own history. Zero is average stress, a positive value stress above
        average and a negative value stress below it. The index peaked at 29 in October 2008 and at 10 in March 2020.

        The index is the sum of the contributions of its five categories, and also of its three regions. The formula is
        as follows:

        - Financial Stress Index = Credit + Equity Valuation + Safe Assets + Funding + Volatility
        - Financial Stress Index = United States + Other Advanced Economies + Emerging Markets

        The categories are credit spreads (Credit), stock valuations (Equity Valuation), how easily financial
        institutions can fund their activities (Funding), the valuations of assets considered stores of value (Safe
        Assets), and implied and realized volatility in equity, credit, currency and commodity markets (Volatility).

        The OFR financial stress index is read against zero, where a positive value is stress above the average and a
        negative value stress below it, and the change over time shows whether stress is building. The contributions
        show what drives a move: a rise led by volatility is a different risk from one led by credit or funding, so read
        the category and the region columns before the total. Because the index is built from market variables, it
        tracks how markets price risk and not the state of the real economy.

        For more information, see the following sources:

        - Monin, P. J. (2017). The OFR Financial Stress Index. Office of Financial Research Working Paper 17-04.
        - Office of Financial Research (2023). The Transition to Alternative Reference Rates in the OFR Financial
          Stress Index. Office of Financial Research Working Paper.

        Also known as: OFR FSI, OFR stress index.

        Data source:
        - Office of Financial Research, OFR Financial Stress Index (fsi):
          https://www.financialresearch.gov/financial-stress-index/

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
                history fetched with it: the full history from 2000, so any window fits. Defaults to None.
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
            pd.DataFrame: The index and the contributions to it (index points, zero is average
            stress), indexed by date with a column each.

        Notes:
        - Weekly, monthly, quarterly and yearly periods take the index on the last day of each period.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-05-01', end_date='2026-10-31')

        economics.get_ofr_financial_stress_index(
            period='monthly',
            show_columns=['Financial Stress Index', 'Credit', 'Equity Valuation', 'Safe Assets', 'Funding', 'Volatility'],
        )
        ```

        Which returns:

        |         |   Financial Stress Index |   Credit |   Equity Valuation |   Safe Assets |   Funding |   Volatility |
        |:--------|-------------------------:|---------:|-------------------:|--------------:|----------:|-------------:|
        | 2026-05 |                   -2.976 |   -1.203 |             -0.617 |        -0.346 |    -0.07  |       -0.741 |
        | 2026-06 |                   -2.39  |   -1.166 |             -0.609 |        -0.327 |    -0.036 |       -0.252 |
        | 2026-07 |                   -2.568 |   -1.129 |             -0.57  |        -0.292 |    -0.034 |       -0.542 |
        | 2026-08 |                   -2.767 |   -1.158 |             -0.584 |        -0.318 |    -0.119 |       -0.587 |
        | 2026-09 |                   -2.349 |   -1.032 |             -0.552 |        -0.28  |    -0.153 |       -0.332 |
        | 2026-10 |                   -1.392 |   -0.836 |             -0.47  |        -0.284 |     0.045 |        0.151 |
        """
        period = validate_period(
            self._default_period(period, "daily"),
            ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "OFR Financial Stress Index",
        )

        stress_index = resample_to_period(
            ofr_model.get_financial_stress_index(), period
        )

        return finalize_dataset(
            dataset=stress_index,
            indicator_name="OFR Financial Stress Index",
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
    def get_financial_conditions_index(
        self,
        period: str | None = None,
        aggregation: str = "mean",
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the Chicago Fed National Financial Conditions Index (NFCI): how tight or loose US financial conditions
        are, weekly from 1971, with the adjusted index (ANFCI) and the risk, credit, leverage and nonfinancial
        leverage subindexes.

        The Chicago Fed National Financial Conditions Index (NFCI) measures how tight or loose US financial conditions
        are, weekly from 1971. It is a weighted average of 105 measures of financial activity in money, debt and equity
        markets and the traditional and shadow banking systems, estimated with a dynamic factor model. It is scaled to an
        average of zero and a standard deviation of one since 1971: positive values are financial conditions tighter than
        average, negative values looser than average.

        The adjusted index (ANFCI) removes from each measure the part explained by economic activity and inflation, so a
        positive value is conditions tighter than the state of the economy implies. The subindexes cover volatility and
        funding risk in the financial sector (Risk), credit conditions (Credit), and debt and equity measures of leverage
        (Leverage); the nonfinancial leverage subindex holds the leverage measures of households and nonfinancial
        businesses, an early sign of financial imbalances.

        For more information, see the following sources:

        - Brave, S., & Butters, R. A. (2011). Monitoring Financial Stability: A Financial Conditions Index Approach.
          Economic Perspectives, 35(1), 22-43. Federal Reserve Bank of Chicago.
        - Brave, S., & Butters, R. A. (2012). Diagnosing the Financial System: Financial Conditions and Financial Stress.
          International Journal of Central Banking, 8(2), 191-239.

        Also known as: NFCI, ANFCI, Chicago Fed financial conditions index.

        Data source:
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed National Financial Conditions Index (NFCI):
          https://fred.stlouisfed.org/series/NFCI
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed Adjusted National Financial Conditions Index (ANFCI):
          https://fred.stlouisfed.org/series/ANFCI
        - FRED (Federal Reserve Bank of St. Louis), Chicago Fed NFCI risk, credit, leverage and nonfinancial leverage
          subindices (NFCIRISK, NFCICREDIT, NFCILEVERAGE, NFCINONFINLEVERAGE):
          https://fred.stlouisfed.org/series/NFCIRISK

        Args:
            period (str | None, optional): The frequency of the data. Options are: "weekly" (weekly data),
                "monthly" (monthly data), "quarterly" (quarterly data), "yearly" (yearly data). Defaults to None,
                which is weekly, or quarterly when the Economics class was initialized with quarterly=True.
            aggregation (str, optional): How the weeks are combined into a longer period. Options are: "mean"
                (the average of its weeks), "max" (the highest week), "min" (the lowest week), "last" (the last
                week). Defaults to "mean".
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history from 1971, so any window fits. Defaults to None.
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
            pd.DataFrame: The indices in standard deviations from their average, indexed by the
            Friday each week ends (or by period), with the columns "NFCI", "ANFCI", "Risk",
            "Credit", "Leverage" and "Nonfinancial Leverage".

        Notes:
        - The data is the Federal Reserve Bank of Chicago's, retrieved from FRED, which republishes it with
          attribution to the Chicago Fed; it requires a FRED API key.
        - Monthly, quarterly and yearly periods combine the weeks ending in each period (by default their average, as
          FRED does), once all of its weeks are published.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(
            start_date='2026-05-01', end_date='2026-10-31', fred_api_key="your_fred_api_key"
        )

        economics.get_financial_conditions_index(period='monthly')
        ```

        Which returns:

        |         |    NFCI |   ANFCI |    Risk |   Credit |   Leverage |   Nonfinancial Leverage |
        |:--------|--------:|--------:|--------:|---------:|-----------:|------------------------:|
        | 2026-05 | -0.5036 | -0.4782 | -0.589  |  -0.0278 |     0.2278 |                 -0.5846 |
        | 2026-06 | -0.503  | -0.52   | -0.5908 |  -0.0298 |     0.243  |                 -0.567  |
        | 2026-07 | -0.5226 | -0.5432 | -0.603  |  -0.04   |     0.1474 |                 -0.5398 |
        | 2026-08 | -0.5405 | -0.5455 | -0.622  |  -0.0498 |     0.1155 |                 -0.5115 |
        | 2026-09 | -0.5202 | -0.5025 | -0.6075 |  -0.0348 |     0.15   |                 -0.4895 |
        | 2026-10 | -0.475  | -0.4638 | -0.5506 |  -0.0114 |     0.1238 |                 -0.469  |
        """
        period = validate_period(
            self._default_period(period, "weekly"),
            ["weekly", "monthly", "quarterly", "yearly"],
            "National Financial Conditions Index",
        )
        check_option("aggregation", aggregation, ("mean", "max", "min", "last"))
        helpers.require_fred_api_key(
            self._fred_api_key, "the National Financial Conditions Index"
        )

        # Asked for in full, so the first period and the windows of the first rows shown do
        # not depend on the start date.
        weekly = fred_model.get_financial_conditions_index(
            "1971-01-01", self._end_date, self._fred_api_key
        )

        return finalize_dataset(
            dataset=aggregate_weekly_series(weekly, period, aggregation),
            indicator_name="National Financial Conditions Index",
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
    def get_economic_policy_uncertainty(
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
        Get the Economic Policy Uncertainty index of Baker, Bloom and Davis: how much newspapers write about
        uncertainty over economic policy, monthly for 20 countries and the world.

        The Economic Policy Uncertainty index of Baker, Bloom and Davis measures how much newspapers write about
        uncertainty over economic policy, monthly for 20 countries and the world. It counts the newspaper articles that
        contain terms about the economy, about policy (such as legislation, deficit, regulation or central bank) and
        about uncertainty.

        Each newspaper's monthly count is divided by its number of articles, scaled to a standard deviation of one,
        averaged over the newspapers and normalized to an average of 100 over a base period (1985 to 2009 for the United
        States). The Share is that of each newspaper and month, with Articles the articles about the economy, policy and
        uncertainty; the Scaled Share divides it by the newspaper's standard deviation of the share over the base period
        (Share Deviation); Average Scaled Share is the average over the newspapers and Base Average its average over the
        base period. The formula is as follows:

        - Share = Articles / All Articles
        - Scaled Share = Share / Share Deviation
        - Economic Policy Uncertainty = 100 * Average Scaled Share / Base Average

        An index of 200 is twice the attention to policy uncertainty of an average month. In the United States it reached
        its highest in April 2025, with the tariff increases, above its peak at the start of the COVID-19 pandemic. The
        world index is the GDP-weighted average of the national indices (Davis, 2016), with GDP at market exchange rates.

        Several national indices are built by other authors with the same method, as cited in the data file.

        For more information, see the following sources:

        - Baker, S. R., Bloom, N., & Davis, S. J. (2016). Measuring Economic Policy Uncertainty. The Quarterly Journal of
          Economics, 131(4), 1593-1636.
        - Davis, S. J. (2016). An Index of Global Economic Policy Uncertainty. Macroeconomic Review, October.

        Also known as: EPU, policy uncertainty, economic uncertainty, global economic policy uncertainty, GEPU.

        Data source:
        - Economic Policy Uncertainty (Baker, Bloom and Davis), Global and national Economic Policy Uncertainty indices
          (All_Country_Data, US_Policy_Uncertainty_Data):
          https://www.policyuncertainty.com/

        Args:
            countries (list[str] | str | None, optional): The countries to include, e.g. 'United States' or
                ['Germany', 'World']. Defaults to None, which returns all of them.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history, so any window fits. Defaults to None.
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
            pd.DataFrame: The index levels (an average of 100 over the base period), indexed by
            month with a column per country and a "World" column.

        Notes:
        - The United States is the news-based index of the US data file, which is published a few months before the
          other countries are and holds the latest revision of its recent months; some recent months of other
          countries are imputed by the authors until their newspapers are complete.
        - The data is licensed under CC BY 4.0.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-02-01', end_date='2026-07-31')

        economics.get_economic_policy_uncertainty(
            countries=['United States', 'United Kingdom', 'Germany', 'China', 'World']
        )
        ```

        Which returns:

        |         |   United States |   United Kingdom |   Germany |   China |   World |
        |:--------|----------------:|-----------------:|----------:|--------:|--------:|
        | 2026-02 |         374.192 |          195.583 |   859.851 | 337.588 | 350.906 |
        | 2026-03 |         374.656 |          346.48  |  1213.87  | 570.774 | 445.854 |
        | 2026-04 |         298.612 |          252.961 |  1067.49  | 330.64  | 342.433 |
        | 2026-05 |         328.46  |          372.71  |   901.629 | 267.232 | 321.59  |
        | 2026-06 |         269.787 |          296.896 |   940.253 | 231.453 | 282.716 |
        | 2026-07 |         222.611 |          288.646 |   720.552 | 217.053 | 241.69  |
        """
        return finalize_dataset(
            dataset=uncertainty_model.get_economic_policy_uncertainty(),
            indicator_name="Economic Policy Uncertainty",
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
            countries=countries,
            dropna=True,
        )

    @handle_errors
    def get_geopolitical_risk_index(
        self,
        countries: list[str] | str | None = None,
        measure: str = "index",
        historical: bool = False,
        rolling: int | None = None,
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int = 1,
        standardize: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the Geopolitical Risk (GPR) index of Caldara and Iacoviello: how much leading newspapers write about wars,
        terrorism and tensions between states, monthly from 1985 (or 1900), with its threats and acts and the share
        of articles about each of 44 countries.

        The Geopolitical Risk (GPR) index of Caldara and Iacoviello measures how much leading newspapers write about
        wars, terrorism and tensions between states, monthly from 1985, or from 1900 for the historical index. It counts
        the articles of ten US, British and Canadian newspapers (three for the historical index) that mention adverse
        geopolitical events or risks in eight categories, as a share of all articles.

        The threats index covers war threats, peace threats, military buildups, nuclear threats and terror threats; the
        acts index the beginning and escalation of wars and terror acts. The share per country counts the articles that
        also mention each of 44 countries or their largest cities.

        The Share is that of each month, with Articles the articles about geopolitical risk, Base Average the average
        share over 1985 to 2019 and Country Articles the articles about geopolitical risk that mention the country. The
        formula is as follows:

        - Share = Articles / All Articles
        - Geopolitical Risk Index = 100 * Share / Base Average
        - Country Share = Country Articles / All Articles

        The index is normalized to an average of 100 over 1985 to 2019 (1900 to 2019 for the historical index). It peaked
        after the attacks of 11 September 2001, in the Gulf War of 1991, at the start of the Iraq war in 2003 and at the
        Russian invasion of Ukraine in 2022.

        For more information, see the following sources:

        - Caldara, D., & Iacoviello, M. (2022). Measuring Geopolitical Risk. American Economic Review, 112(4), 1194-1225.

        Also known as: GPR, geopolitical risk, war risk, geopolitical threats, geopolitical acts.

        Data source:
        - Geopolitical Risk Index (Caldara and Iacoviello), Geopolitical Risk Index and its country shares (GPR, GPRH):
          https://www.matteoiacoviello.com/gpr.htm

        Args:
            countries (list[str] | str | None, optional): The countries to include in the share of articles, e.g.
                'Russia' or ['Israel', 'World']. Defaults to None, which returns all of them. The index has the
                World only.
            measure (str, optional): What to return. Options are: "index" (the world index with its threats and
                acts), "share" (the share of articles about geopolitical risk, for the world and per country, as a
                decimal). Defaults to "index".
            historical (bool, optional): Whether to return the historical index from 1900, based on three
                newspapers, rather than the recent index from 1985, based on ten. Defaults to False.
            rolling (int, optional): The rolling window size to use for smoothing the data (simple
                moving average). Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott). They run before growth and the date range, on the
                history fetched with it: the full history, so any window fits. Defaults to None.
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
            pd.DataFrame: The index levels (an average of 100 over the base period) with a
            "World", "World Threats" and "World Acts" column, or the shares of articles as
            decimals with a column per country and a "World" column, indexed by month.

        Notes:
        - The data is open access under the Creative Commons BY license, crediting the authors and
          https://www.matteoiacoviello.com/gpr.htm.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2026-06-01', end_date='2026-11-30')

        economics.get_geopolitical_risk_index()
        ```

        Which returns:

        |         |   World |   World Threats |   World Acts |
        |:--------|--------:|----------------:|-------------:|
        | 2026-06 | 178     |         212.192 |      184.131 |
        | 2026-07 | 168.686 |         192.279 |      181.617 |
        | 2026-08 | 125.746 |         139.015 |      127.285 |
        | 2026-09 | 156.369 |         181.973 |      154.822 |
        | 2026-10 | 159.205 |         165.463 |      173.762 |
        | 2026-11 | 119.036 |         133.369 |      113.275 |
        """
        check_option("measure", measure, ("index", "share"))

        geopolitical_risk = uncertainty_model.get_geopolitical_risk(historical)

        if not geopolitical_risk.empty:
            geopolitical_risk = geopolitical_risk[
                "Index" if measure == "index" else "Share"
            ]

        return finalize_dataset(
            dataset=geopolitical_risk,
            indicator_name="Geopolitical Risk Index",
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
            countries=countries if measure == "share" else None,
            dropna=True,
        )
