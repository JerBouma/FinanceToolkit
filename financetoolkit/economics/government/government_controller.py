"""Government Finances Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit import helpers
from financetoolkit.economics.government import debt_dynamics_model
from financetoolkit.economics.helpers import validate_period
from financetoolkit.economics.sources import gmdb_model, imf_model, oecd_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import finalize_dataset

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class GovernmentEconomics:
    """
    Government finances: debt, revenue, tax revenue, expenditure (also by function), the deficit, interest expenditure, debt dynamics (r - g and the debt-stabilizing primary balance) and trust in government.
    """

    @staticmethod
    def _government_variable(variable: str, level: str) -> str:
        """
        Returns the Global Macro Database variable of a government series at a level of
        government: "govdebt" is the consolidated debt, `"gen_govdebt"` the general government
        debt and "cgovdebt" the central government debt.

        Args:
            variable (str): The consolidated variable, e.g. "govdebt_GDP".
            level (str): "consolidated", "general" or "central".

        Returns:
            str: The variable at that level.

        Raises:
            InvalidArgumentError: When the level is not one of the three.
        """
        prefixes = {"consolidated": "", "general": "gen_", "central": "c"}

        check_option("level", level, tuple(prefixes))

        return f"{prefixes[level]}{variable}"

    @handle_errors
    def get_government_debt(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government debt of a variety of countries from the Global Macro Database (GMDB): the total amount a
        government owes to its creditors.

        Government debt is the total amount a government owes to its creditors, the stock of its past borrowing. It
        answers how much the government has borrowed over time, which it has to service with interest and roll over as it
        matures.

        The IMF's Government Finance Statistics Manual 2014 defines gross debt as all liabilities that require payments of
        interest or principal in the future: debt securities such as government bonds and bills, loans, currency and
        deposits, special drawing rights, insurance, pension and standardised guarantee schemes and other accounts
        payable.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the debt yearly and nominal, in millions of
        national currency, so levels are not comparable across countries with different currencies, but growth rates are.

        The debt grows with every deficit and shrinks with surpluses, and also moves with the revaluation of debt in
        foreign currency and with operations such as bank rescues that add debt without passing through the deficit.
        Whether a level of debt is a concern depends on the size of the economy that services it (the government debt to
        GDP ratio), on the interest rate it pays, on its maturity and currency, and on who holds it: debt held by domestic
        savers in the country's own currency is a different risk than short-term debt in a foreign currency.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: national debt, sovereign debt.

        Data source:
        - Global Macro Database, Government debt, consolidated, general and central government (govdebt, `gen_govdebt`,
          cgovdebt):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Debt

        Notes:
        - Gross debt leaves out the financial assets the government holds, such as deposits, loans to others and shares
          in companies, so net debt can be far lower for countries with sovereign wealth funds or large reserves. The
          level of government matters, as does whether debt held by the central bank or by public pension funds is
          counted. Different instrument coverage and valuation, face value or market value, give different totals for
          the same country, and liabilities such as future pension promises and guarantees are not in the debt at all.
        - Close relatives are the government debt to GDP ratio, the government deficit, the government interest
          expenditure, the government debt dynamics and the sovereign debt crisis indicator.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - The European Union's Maastricht definition, which its fiscal rules use, counts fewer instruments than the IMF's
          gross debt, values them at face value and consolidates the debt held between government units.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_debt(countries=['United States', 'Canada', 'Mexico'])
        ```

        Which returns:

        |      |   United States |        Canada |        Mexico |
        |:-----|----------------:|--------------:|--------------:|
        | 2015 |     1.92907e+07 |   1.83683e+06 |   9.80508e+06 |
        | 2016 |     2.01975e+07 |   1.87318e+06 |   1.14065e+07 |
        | 2017 |     2.08678e+07 |   1.94774e+06 |   1.184e+07   |
        | 2018 |     2.22374e+07 |   2.02901e+06 |   1.26199e+07 |
        | 2019 |     2.34322e+07 |   2.08475e+06 |   1.30327e+07 |
        | 2020 |     2.83333e+07 |   2.62165e+06 |   1.40652e+07 |
        | 2021 |     2.96684e+07 |   2.85548e+06 |   1.51339e+07 |
        | 2022 |     3.10429e+07 |   2.96557e+06 |   1.58852e+07 |
        | 2023 |     3.33635e+07 |   3.11556e+06 |   1.68118e+07 |
        | 2024 |     3.58226e+07 |   3.41999e+06 |   1.97928e+07 |
        | 2025 |     3.811e+07   |               |               |
        """

        government_debt = self._get_gmdb_series(
            self._government_variable("govdebt", level), gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=government_debt,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Debt",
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
    def get_government_debt_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government debt to GDP ratio of a variety of countries from the Global Macro Database (GMDB): what a
        government owes against the size of its economy.

        The government debt to GDP ratio sets what a government owes against the size of its economy, its nominal Gross
        Domestic Product. It answers how heavy the public debt is relative to the income base that services it, and it is
        the anchor of most fiscal rules. The fiscal rules of the European Union set a reference value of 60% of GDP for
        it.

        The formula for the government debt to GDP ratio is as follows:

        - Government Debt to GDP Ratio = Gross Government Debt / Nominal GDP

        Where gross government debt is the stock of debt securities, loans and other debt liabilities of the government,
        as the IMF's Government Finance Statistics Manual 2014 defines it, and nominal GDP the value of the economy's
        output at current prices.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the ratio yearly in percent; it is returned as
        a decimal fraction (1.3173 for 131.73% of GDP).

        How the ratio moves depends on the gap between the interest rate on the debt and the growth rate of nominal GDP,
        and on the primary balance, the budget balance before interest; the government debt dynamics break a change in the
        ratio into these parts. Compare the ratio with the country's own history and with countries whose debt has a
        similar currency, maturity and holder base.

        For more information, see the following sources:

        - European Union, Protocol (No 12) on the excessive deficit procedure:
          https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:12008M/PRO/12
        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Bohn, H. (1998). "The Behavior of U.S. Public Debt and Deficits." The Quarterly Journal of Economics, 113(3),
          949-963.
        - Blanchard, O. (2019). "Public Debt and Low Interest Rates." American Economic Review, 109(4), 1197-1229.
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: debt-to-GDP ratio, fiscal sustainability.

        Data source:
        - Global Macro Database, Government debt to GDP, consolidated, general and central government (govdebt_GDP,
          gen_govdebt_GDP, cgovdebt_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Debt to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The debt
          and the GDP are those of the level of government selected (the consolidated government by default).
        - Compare countries on the same level of government, since central government debt can differ substantially from
          general government debt. Gross debt leaves out government assets, so countries with large financial assets
          carry less net debt than the ratio suggests. The ratio compares a stock with a yearly flow, so a recession
          that lowers GDP raises the ratio without new borrowing, and inflation lowers it by raising nominal GDP. There
          is no level at which debt becomes unsustainable for every country: the same ratio can be safe for a country
          borrowing in its own currency from domestic savers and risky for one that borrows short-term in a foreign
          currency.
        - Close relatives are the government debt, the government debt dynamics, the government deficit to GDP ratio,
          the government interest expenditure to revenue ratio and the sovereign debt crisis indicator.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - When the interest rate stays below the growth rate, the debt to GDP ratio can fall even with small primary
          deficits, the case Blanchard (2019) examines; when it rises above, primary surpluses are needed to hold the
          ratio. Bohn (1998) argues that a debt is sustainable when the primary surplus responds to a higher debt ratio by
          rising, which he finds for the United States.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_debt_to_gdp_ratio(countries=['Netherlands', 'Germany', 'China'])
        ```

        Which returns:

        |      |   Netherlands |   Germany |    China |
        |:-----|--------------:|----------:|---------:|
        | 2015 |        0.6382 |    0.7118 |   0.4078 |
        | 2016 |        0.6087 |    0.683  |   0.5003 |
        | 2017 |        0.5597 |    0.6399 |   0.5389 |
        | 2018 |        0.5155 |    0.6076 |   0.5588 |
        | 2019 |        0.4765 |    0.5868 |   0.5984 |
        | 2020 |        0.5341 |    0.6804 |   0.7013 |
        | 2021 |        0.505  |    0.6794 |   0.7213 |
        | 2022 |        0.4841 |    0.644  |   0.7729 |
        | 2023 |        0.4585 |    0.6235 |   0.8408 |
        | 2024 |        0.4378 |    0.6223 |   0.9042 |
        | 2025 |        0.4439 |    0.635  |          |
        """

        government_debt_to_gdp_ratio = self._get_gmdb_series(
            self._government_variable("govdebt_GDP", level),
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=government_debt_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Debt to GDP Ratio",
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
    def get_government_revenue(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government revenue of a variety of countries from the Global Macro Database (GMDB): what a government
        collects from taxes and other sources.

        Government revenue is what a government collects from taxes and other sources. It answers how much of the
        economy's income passes through the public sector to pay for its spending, and, set against expenditure, whether
        the government needs to borrow.

        The IMF's Government Finance Statistics Manual 2014 defines revenue as the transactions that raise the
        government's net worth: taxes, social contributions (such as social security contributions), grants from other
        governments and international organisations, and other revenue such as interest and dividends received, sales of
        goods and services, fees and fines.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes revenue yearly and nominal, in millions of
        national currency, so levels are not comparable across countries with different currencies, but growth rates are.

        Revenue grows with the economy and with inflation, as incomes, profits and spending rise, and faster than the
        economy when tax rates go up or when progressive income taxes take a larger share of rising incomes. In a
        recession it falls more than output, because profits and capital gains fall sharply, which is one of the automatic
        stabilisers of the budget. Revenue compares best against the size of the economy (the government revenue to GDP
        ratio), against expenditure (the government deficit) and against its own history.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: government income, public revenue.

        Data source:
        - Global Macro Database, Government revenue, consolidated, general and central government (govrev, `gen_govrev`,
          cgovrev):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Revenue

        Notes:
        - The level of government matters: in federal countries much of the revenue is raised by states or provinces, so
          central government revenue understates the public sector, and transfers between levels of government can count
          twice when levels are added without consolidating them. Revenue from natural resources, such as oil royalties,
          swings with commodity prices, and one-off items such as a tax amnesty or a large asset-related payment can
          lift a single year. Countries differ in whether they deliver support through tax reliefs or through spending,
          which lowers revenue in the first case and raises spending in the second for the same policy.
        - Close relatives are the government revenue to GDP ratio, the government tax revenue, the government
          expenditure, the government deficit and the government debt.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - Borrowing and the proceeds from selling assets such as land or state-owned companies are not revenue, as they
          only change the form of the government's wealth.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2019-01-01', end_date="2025-12-31")

        economics.get_government_revenue(countries=['United Kingdom', 'Canada', 'Japan'])
        ```

        Which returns:

        |      |   United Kingdom |           Canada |       Japan |
        |:-----|-----------------:|-----------------:|------------:|
        | 2019 | 856511           | 938667           | 1.97133e+08 |
        | 2020 | 825025           | 919593           | 1.97357e+08 |
        | 2021 | 917948           |      1.07553e+06 | 2.07143e+08 |
        | 2022 |      1.04634e+06 |      1.17518e+06 | 2.16838e+08 |
        | 2023 |      1.10774e+06 |      1.23487e+06 | 2.24713e+08 |
        | 2024 |      1.1523e+06  |      1.31248e+06 | 2.33044e+08 |
        | 2025 |      1.23387e+06 |      1.36827e+06 | 2.44853e+08 |
        """

        government_revenue = self._get_gmdb_series(
            self._government_variable("govrev", level), gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=government_revenue,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Revenue",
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
    def get_government_revenue_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government revenue to GDP ratio of a variety of countries from the Global Macro Database (GMDB): what
        a government collects against the size of its economy.

        The government revenue to GDP ratio sets what a government collects against the size of its economy, its nominal
        Gross Domestic Product. It answers how large a share of the economy's income passes through the public sector, the
        revenue side of the size of government.

        The formula for the government revenue to GDP ratio is as follows:

        - Government Revenue to GDP Ratio = Government Revenue / Nominal GDP

        Where government revenue is what the government collects from taxes, social contributions, grants and other
        revenue such as interest, dividends, fees and sales, as the IMF's Government Finance Statistics Manual 2014
        defines it, and nominal GDP the value of the economy's output at current prices.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the ratio yearly in percent; it is returned as
        a decimal fraction (0.3104 for 31.04% of GDP).

        A higher ratio means a larger public sector financed by the economy's income, which reflects choices about public
        services and social insurance as much as the efficiency of tax collection. Within a country the ratio is fairly
        stable from year to year, so a rise points to tax increases or to revenue that grows faster than the economy, such
        as progressive income taxes in an inflationary period; a fall to tax cuts or to a recession that hits profits and
        capital gains. Set against the government expenditure to GDP ratio it gives the deficit as a share of GDP.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: revenue to GDP ratio.

        Data source:
        - Global Macro Database, Government revenue to GDP, consolidated, general and central government (govrev_GDP,
          gen_govrev_GDP, cgovrev_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Revenue to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The
          revenue is that of the level of government selected (the consolidated government by default).
        - The level of government matters most for comparisons: the central government ratio of a federal country leaves
          out what states and provinces collect, so compare countries on the general government ratio. Countries that
          pay pensions and health care through social security funds count those contributions as revenue, while
          countries that leave them to private insurers do not, so a lower ratio can come with similar costs paid
          privately. Resource revenues make the ratio of commodity exporters swing with prices, and nominal GDP in the
          denominator is revised, which changes the ratio after the fact.
        - Close relatives are the government revenue, the government tax revenue to GDP ratio, the government
          expenditure to GDP ratio, the government deficit to GDP ratio and the government debt to GDP ratio.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_revenue_to_gdp_ratio(countries=['United States', 'Canada', 'Russia'])
        ```

        Which returns:

        |      |   United States |   Canada |   Russia |
        |:-----|----------------:|---------:|---------:|
        | 2015 |          0.3324 |   0.3996 |   0.3189 |
        | 2016 |          0.3275 |   0.403  |   0.3292 |
        | 2017 |          0.3343 |   0.4034 |   0.3336 |
        | 2018 |          0.3169 |   0.4102 |   0.3554 |
        | 2019 |          0.3167 |   0.4057 |   0.3568 |
        | 2020 |          0.3239 |   0.4141 |   0.3516 |
        | 2021 |          0.3351 |   0.4241 |   0.3572 |
        | 2022 |          0.348  |   0.4103 |   0.338  |
        | 2023 |          0.3146 |   0.4165 |   0.339  |
        | 2024 |          0.3174 |   0.4222 |   0.3506 |
        | 2025 |          0.3253 |   0.4219 |   0.3523 |
        """

        government_revenue_to_gdp_ratio = self._get_gmdb_series(
            self._government_variable("govrev_GDP", level),
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=government_revenue_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Revenue to GDP Ratio",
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
    def get_government_tax_revenue(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government tax revenue of a variety of countries from the Global Macro Database (GMDB): what a
        government collects from taxes.

        Government tax revenue is what a government collects from taxes. It answers how much the government raises through
        compulsory levies, the core of its revenue, and how the burden of financing the state develops over time.

        The IMF's Government Finance Statistics Manual 2014 defines taxes as compulsory, unrequited amounts payable to the
        government: taxes on income, profits and capital gains, on payrolls, on property, on goods and services such as
        value added tax and excise duties, on international trade, and other taxes.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes tax revenue yearly and nominal, in millions of
        national currency, so levels are not comparable across countries with different currencies, but growth rates are.

        Tax revenue rises with the economy and with inflation, as the bases it is levied on (incomes, profits, spending,
        property values) grow. It grows faster than the economy when rates go up, when bases are broadened, or when
        progressive income taxes take a larger share of rising nominal incomes, and it falls faster than the economy in a
        recession, as corporate profits and capital gains drop. Tax revenue compares best against the size of the economy
        (the government tax revenue to GDP ratio), against total revenue, which adds non-tax sources, and against its own
        history.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - OECD, Tax revenue: https://www.oecd.org/en/data/indicators/tax-revenue.html
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: tax revenue, fiscal revenue.

        Data source:
        - Global Macro Database, Government tax revenue, consolidated, general and central government (govtax,
          `gen_govtax`, cgovtax): https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Tax Revenue

        Notes:
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - The Government Finance Statistics Manual 2014 records social security contributions separately, as social
          contributions, while the OECD's Revenue Statistics count them as taxes, so the tax total of a country depends on
          which of the two conventions a source follows.
        - The timing of tax collection can differ from the period the tax is due for, so a change in payment rules or a
          large one-off payment can shift revenue between years. Tax reliefs, credits and deductions lower the revenue for
          the same statutory rates, while countries that give support through spending instead show higher revenue for the
          same policy. In federal countries much of the tax is collected by states or provinces, so the central government
          series understates the burden. Taxes paid by the government to itself, such as taxes on public sector wages,
          raise both revenue and expenditure.
        - Close relatives are the government tax revenue to GDP ratio, the government revenue, the government expenditure
          and the government deficit.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_tax_revenue(countries=['Kenya', 'Nigeria', 'South Africa'] )
        ```

        Which returns:

        |      |         Kenya |   South Africa |
        |:-----|--------------:|---------------:|
        | 2015 |   1.0216e+06  |    1.16848e+06 |
        | 2016 |   1.14692e+06 |    1.24935e+06 |
        | 2017 |   1.28657e+06 |    1.33015e+06 |
        | 2018 |   1.35099e+06 |    1.41653e+06 |
        | 2019 |   1.55782e+06 |    1.48503e+06 |
        | 2020 |   1.54288e+06 |    1.38495e+06 |
        | 2021 |   1.64048e+06 |    1.70199e+06 |
        | 2022 |   1.99797e+06 |    1.83491e+06 |
        | 2023 |   2.11082e+06 |    1.89676e+06 |
        | 2024 |               |    2.02766e+06 |
        | 2025 |               |    2.03308e+06 |
        """

        government_tax_revenue = self._get_gmdb_series(
            self._government_variable("govtax", level), gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=government_tax_revenue,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Tax Revenue",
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
    def get_government_tax_revenue_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government tax revenue to GDP ratio of a variety of countries from the Global Macro Database (GMDB):
        the tax burden against the size of the economy.

        The government tax revenue to GDP ratio is the tax burden of a country: the taxes a government collects against
        the size of its economy, its nominal Gross Domestic Product. It answers how much of the economy's income the state
        takes in compulsory levies, and it is the usual starting point for comparing tax burdens across countries and over
        time.

        The formula for the government tax revenue to GDP ratio is as follows:

        - Government Tax Revenue to GDP Ratio = Government Tax Revenue / Nominal GDP

        Where government tax revenue is the compulsory, unrequited payments to the government on incomes, profits,
        payrolls, property, goods and services and trade, as the IMF's Government Finance Statistics Manual 2014 defines
        them, and nominal GDP the value of the economy's output at current prices.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the ratio yearly in percent; it is returned as
        a decimal fraction (0.1022 for 10.22% of GDP).

        A higher ratio means a heavier tax burden on the economy as a whole, which pays for a larger public sector or for
        social insurance run by the state. A rising ratio points to higher rates, a broader base or progressive taxes
        taking more of rising incomes; a falling one to tax cuts or a recession that lowers profits and capital gains more
        than output. The ratio compares best with the country's own history and with countries at a similar income level
        and with a similar role for the state in pensions and health care.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - OECD, Tax revenue: https://www.oecd.org/en/data/indicators/tax-revenue.html
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: tax burden, tax to GDP ratio.

        Data source:
        - Global Macro Database, Government tax revenue to GDP, consolidated, general and central government (govtax_GDP,
          gen_govtax_GDP, cgovtax_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Tax Revenue to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The tax
          revenue is that of the level of government selected (the consolidated government by default).
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - Whether social security contributions are taxes differs by convention: the OECD's Revenue Statistics count them,
          which gives the tax-to-GDP ratios the OECD publishes, while the Government Finance Statistics Manual 2014
          records them separately, which gives a lower ratio for countries that finance social insurance through
          contributions. Comparing tax revenue to GDP ratios from the two conventions mixes them up. The central
          government ratio of a federal country leaves out state and local taxes. A low ratio does not mean a light burden
          on households when pensions and health insurance are paid to private funds instead, and the ratio says nothing
          about who bears the taxes or how they distort decisions.
        - Close relatives are the government tax revenue, the government revenue to GDP ratio, the government expenditure
          to GDP ratio and the government deficit to GDP ratio.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_tax_revenue_to_gdp_ratio(
            countries=['United States', 'Canada', 'Mexico'])
        ```

        Which returns:

        |      |   United States |   Canada |   Mexico |
        |:-----|----------------:|---------:|---------:|
        | 2015 |          0.1994 |   0.2815 |   0.1323 |
        | 2016 |          0.1958 |   0.2855 |   0.1401 |
        | 2017 |          0.2031 |   0.2863 |   0.1358 |
        | 2018 |          0.1874 |   0.2903 |   0.136  |
        | 2019 |          0.1887 |   0.2857 |   0.1369 |
        | 2020 |          0.1928 |   0.2976 |   0.1484 |
        | 2021 |          0.2073 |   0.3021 |   0.1443 |
        | 2022 |          0.2203 |   0.2938 |   0.1449 |
        | 2023 |          0.1932 |   0.2958 |   0.1538 |
        | 2024 |          0.1942 |   0.2959 |          |
        | 2025 |          0.202  |   0.2925 |          |
        """

        government_tax_revenue_to_gdp_ratio = self._get_gmdb_series(
            self._government_variable("govtax_GDP", level),
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=government_tax_revenue_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Tax Revenue to GDP Ratio",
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
    def get_government_expenditure(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government expenditure of a variety of countries from the Global Macro Database (GMDB): what a
        government spends on goods, services, wages, transfers and interest.

        Government expenditure is what a government spends on goods, services, wages, transfers and interest. It answers
        how much the public sector spends, on what kind of activities, and, set against revenue, whether it needs to
        borrow.

        The IMF's Government Finance Statistics Manual 2014 defines expenditure as expense plus the net investment in
        nonfinancial assets.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes expenditure yearly and nominal, in millions of
        national currency, so levels are not comparable across countries with different currencies, but growth rates are.

        Expenditure grows with prices, wages and population, and in a recession it rises as unemployment benefits and
        other social payments go up while output falls, one of the automatic stabilisers of the budget. A rise beyond that
        points to discretionary policy: new programmes, stimulus or higher interest costs on a larger debt. Expenditure
        compares best against the size of the economy (the government expenditure to GDP ratio), against revenue (the
        government deficit) and against its own history, in inflation-adjusted terms when comparing long periods.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: government spending, public expenditure.

        Data source:
        - Global Macro Database, Government expenditure, consolidated, general and central government (govexp,
          `gen_govexp`, cgovexp): https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Expenditure

        Notes:
        - The level of government matters: in federal countries much of the spending on education, health and police is
          done by states and local governments, so the central government series understates the public sector, and
          transfers between levels of government count twice when levels are added without consolidating them. Countries
          that support households through tax reliefs rather than spending show lower expenditure for the same policy.
          Interest payments rise with rates and debt without any change in services, and one-off items such as bank
          rescues or the assumption of a company's debts can lift a single year.
        - Close relatives are the government expenditure to GDP ratio, the government expenditure by function, the
          government interest expenditure, the government revenue and the government deficit.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - In the IMF's definition of government expenditure, expense covers the compensation of public employees, the use
          of goods and services, the depreciation of public capital, interest, subsidies, grants, social benefits such as
          pensions and unemployment benefits, and other expense; the net investment adds the spending on roads, buildings
          and other fixed assets less their sales. Lending to others and buying shares are financial transactions and do
          not count as expenditure.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_expenditure(countries=['Japan', 'China', 'India'])
        ```

        Which returns:

        |      |       Japan |       China |       India |
        |:-----|------------:|------------:|------------:|
        | 2015 | 2.06691e+08 | 2.1786e+07  | 3.65765e+07 |
        | 2016 | 2.08867e+08 | 2.41238e+07 | 4.12501e+07 |
        | 2017 | 2.09092e+08 | 2.71281e+07 | 4.4235e+07  |
        | 2018 | 2.10865e+08 | 3.05534e+07 | 4.91601e+07 |
        | 2019 | 2.14548e+08 | 3.38067e+07 | 5.35377e+07 |
        | 2020 | 2.47428e+08 | 3.6053e+07  | 6.12564e+07 |
        | 2021 | 2.43415e+08 | 3.74577e+07 | 7.03345e+07 |
        | 2022 | 2.41313e+08 | 4.02806e+07 | 7.82555e+07 |
        | 2023 | 2.39074e+08 | 4.23663e+07 | 8.60877e+07 |
        | 2024 | 2.43693e+08 | 4.44027e+07 | 9.31256e+07 |
        | 2025 | 2.51507e+08 | 4.44552e+07 | 9.84739e+07 |
        """

        government_expenditure = self._get_gmdb_series(
            self._government_variable("govexp", level), gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=government_expenditure,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Expenditure",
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
    def get_government_expenditure_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government expenditure to GDP ratio of a variety of countries from the Global Macro Database (GMDB):
        how large the government's spending is against the economy.

        The government expenditure to GDP ratio shows how large a government's spending is against the size of its
        economy, its nominal Gross Domestic Product. It answers how big the public sector is, the spending side of the
        size of government, and how strongly fiscal policy leans against or with the cycle.

        The formula for the government expenditure to GDP ratio is as follows:

        - Government Expenditure to GDP Ratio = Government Expenditure / Nominal GDP

        Where government expenditure is the compensation of employees, purchases of goods and services, interest,
        subsidies, grants, social benefits and net investment in fixed assets, as the IMF's Government Finance
        Statistics Manual 2014 defines it, and nominal GDP the value of the economy's output at current prices.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the ratio yearly in percent; it is returned as
        a decimal fraction (0.3708 for 37.08% of GDP).

        A higher ratio means a larger role for the state in the economy, from public services to social transfers. The
        ratio jumps in recessions, as social payments rise while GDP falls, and drifts down in expansions, so a change
        over a single year mixes policy with the cycle; comparing the ratio across cycles, or with the government revenue
        to GDP ratio, gives a better picture of the fiscal stance. It compares best with the country's own history and
        with countries that share a similar model of pensions and health care.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: government spending to GDP.

        Data source:
        - Global Macro Database, Government expenditure to GDP, consolidated, general and central government (govexp_GDP,
          gen_govexp_GDP, cgovexp_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Expenditure to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The
          expenditure is that of the level of government selected (the consolidated government by default).
        - The government expenditure to GDP ratio is not the share of output the government uses up: transfers such as
          pensions and benefits pass money on to households who spend it themselves, so a country with large transfers
          has a high ratio and a smaller government consumption share. The central government ratio of a federal country
          leaves out what states and local governments spend, and countries that support households through tax reliefs
          show a lower ratio for the same policy. Interest payments raise the ratio when rates rise, without any change
          in public services, and GDP revisions change the ratio after the fact.
        - Close relatives are the government expenditure, the government expenditure by function to GDP ratio, the
          government revenue to GDP ratio, the government deficit to GDP ratio and the total consumption to GDP ratio.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_expenditure_to_gdp_ratio(
            countries=['United States', 'Japan', 'Netherlands'])
        ```

        Which returns:

        |      |   United States |   Japan |   Netherlands |
        |:-----|----------------:|--------:|--------------:|
        | 2015 |          0.3791 |  0.3766 |        0.4525 |
        | 2016 |          0.3818 |  0.3757 |        0.4391 |
        | 2017 |          0.3788 |  0.37   |        0.4275 |
        | 2018 |          0.3785 |  0.3705 |        0.4244 |
        | 2019 |          0.3836 |  0.3752 |        0.421  |
        | 2020 |          0.4736 |  0.4466 |        0.4781 |
        | 2021 |          0.4542 |  0.4244 |        0.4591 |
        | 2022 |          0.3849 |  0.4126 |        0.4328 |
        | 2023 |          0.3931 |  0.3881 |        0.4401 |
        | 2024 |          0.3966 |  0.3839 |        0.4429 |
        | 2025 |          0.3981 |  0.3791 |        0.4486 |
        """

        government_expenditure_to_gdp_ratio = self._get_gmdb_series(
            self._government_variable("govexp_GDP", level),
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=government_expenditure_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Expenditure to GDP Ratio",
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
    def get_government_deficit(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government deficit of a variety of countries from the Global Macro Database (GMDB): how much more a
        government spends than it collects from taxes and other sources.

        The government deficit is how much more a government spends than it collects from taxes and other sources, a
        shortfall it usually finances by borrowing. It answers how much new debt the government takes on in a year, or, as
        a surplus, how much it can repay.

        The series is signed as a fiscal balance rather than as a deficit: a negative value is a deficit (spending
        exceeding revenue) and a positive value is a surplus. The IMF's Government Finance Statistics Manual 2014 calls
        this balance net lending (when positive) or net borrowing (when negative): revenue minus expense minus the net
        investment in nonfinancial assets.

        The series comes for three levels of government: the central government; the general government, which adds state
        and local governments and social security funds; and the consolidated series, the combined series of the Global
        Macro Database (GMDB) with the widest coverage. The GMDB publishes the balance yearly and nominal, in millions of
        national currency.

        The formula for the fiscal balance is as follows:

        - Fiscal Balance = Government Revenue - Government Expenditure

        Where government revenue and expenditure are those of the same level of government, as the Government Finance
        Statistics Manual 2014 defines them.

        The deficit widens in recessions, as revenue falls and social payments rise, and narrows in expansions, so part of
        it is cyclical and part reflects policy. The deficit compares best against the size of the economy (the government
        deficit to GDP ratio), against the debt it adds to, and against its own history.

        For more information, see the following sources:

        - International Monetary Fund (2014). Government Finance Statistics Manual 2014:
          https://www.imf.org/external/Pubs/FT/GFS/Manual/2014/gfsfinal.pdf
        - Müller, K., Xu, C., Lehbib, M. and Chen, Z. (2025). "The Global Macro Database: A New International
          Macroeconomic Dataset." NBER Working Paper 33714.
        - Global Macro Database, Documentation: https://www.globalmacrodata.com/documentation.html

        Also known as: budget deficit, fiscal deficit.

        Data source:
        - Global Macro Database, Government deficit, consolidated, general and central government (govdef, `gen_govdef`,
          cgovdef):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Deficit

        Notes:
        - Close relatives are the government deficit to GDP ratio, the government revenue, the government expenditure,
          the government interest expenditure, the government debt and the government debt dynamics.
        - The Global Macro Database (GMDB) of Müller, Xu, Lehbib and Chen (2025) joins national statistics, reconstructed
          historical series and international compilations into one yearly panel per country, preferring modern official
          sources, and splices the sources by matching their growth rates rather than pasting their levels.
        - The primary balance, the balance before interest payments, shows what the government does with its own policies,
          and whether it stabilises the debt depends on that primary balance and on the gap between the interest rate on
          the debt and the growth of the economy.
        - As a level in national currency the government deficit does not compare across countries or over long periods of
          inflation. Accounting choices move it: one-off revenues such as privatisations count as financing rather than
          revenue under the Government Finance Statistics Manual 2014, but some national budgets report them as income;
          guarantees and public companies outside the government sector can hide future costs; and bank rescues can
          enlarge one year's deficit sharply. The balance of the central government differs from the general government
          balance when states, local governments or social security funds run their own deficits or surpluses. First
          estimates are revised as final accounts arrive.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_deficit(countries=['United States', 'Canada', 'Mexico'])
        ```

        Which returns:

        |      |     United States |   Canada |            Mexico |
        |:-----|------------------:|---------:|------------------:|
        | 2015 | -853792           |    -1231 | -742271           |
        | 2016 |      -1.02094e+06 |    -9182 | -556067           |
        | 2017 | -872728           |    -2401 | -233109           |
        | 2018 |      -1.27096e+06 |     8046 | -517006           |
        | 2019 |      -1.44074e+06 |     -400 | -569358           |
        | 2020 |      -3.20097e+06 |  -243127 |      -1.03224e+06 |
        | 2021 |      -2.82551e+06 |   -77523 |      -1.00013e+06 |
        | 2022 | -961028           |    17672 |      -1.27619e+06 |
        | 2023 |      -2.18266e+06 |    -4808 |      -1.36965e+06 |
        | 2024 |      -2.31875e+06 |   -65919 |      -1.93368e+06 |
        | 2025 |      -2.23721e+06 |   -57263 |                   |
        """

        government_deficit = self._get_gmdb_series(
            self._government_variable("govdef", level), gmdb_forecasts=gmdb_forecasts
        )

        return finalize_dataset(
            dataset=government_deficit,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Deficit",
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
    def get_government_deficit_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        level: str = "consolidated",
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
        Get the government deficit to GDP ratio of a variety of countries from the Global Macro Database (GMDB): the
        shortfall of revenue against spending as a share of the economy.

        The government deficit to GDP ratio is the budget balance as a share of the economy: how much more a government
        spends than it collects, a shortfall it usually finances by borrowing, against its nominal Gross Domestic
        Product.

        The Global Macro Database (GMDB) publishes the ratio yearly for the consolidated, the general and the central
        government.

        The formula is as follows:

        - Government Deficit to GDP Ratio = (Government Revenue - Government Expenditure) / Nominal GDP

        The series is signed as a fiscal balance rather than as a deficit, a decimal fraction of GDP: -0.07068 means a
        deficit of 7.068% of GDP, and a positive value is a surplus.

        The fiscal rules of the European Union set a reference value of 3% of GDP for the deficit. The balance includes
        interest payments and moves with the business cycle; the primary balance leaves out the interest and the
        cyclically adjusted balance the effect of the business cycle. A deficit that stays above the nominal growth rate
        times the debt ratio keeps pushing debt to GDP up.

        For more information, see the following source:

        - European Union, Protocol (No 12) on the excessive deficit procedure:
          https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:12008M/PRO/12

        Also known as: deficit-to-GDP, fiscal balance.

        Data source:
        - Global Macro Database, Government deficit to GDP, consolidated, general and central government (govdef_GDP,
          gen_govdef_GDP, cgovdef_GDP):
          https://www.globalmacrodata.com/documentation.html

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            level (str, optional): The government the figures cover. Options are: "consolidated" (the Global
                Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social
                security), "central" (central government only). Defaults to "consolidated".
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
            pd.DataFrame: A DataFrame containing the Government Deficit to GDP Ratio

        Notes:
        - The ratio is the Global Macro Database's own figure, published in percent and divided by 100 here. The
          revenue and expenditure are those of the level of government selected (the consolidated government by
          default).

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        government_deficit_to_gdp_ratio = economics.get_government_deficit_to_gdp_ratio()

        government_deficit_to_gdp_ratio.loc[:, ['New Zealand', 'Australia', 'United Kingdom']]
        ```

        Which returns:

        |      |   New Zealand |   Australia |   United Kingdom |
        |:-----|--------------:|------------:|-----------------:|
        | 2015 |        0.0012 |     -0.0104 |          -0.045  |
        | 2016 |        0.0115 |     -0.0155 |          -0.0327 |
        | 2017 |        0.0162 |     -0.0063 |          -0.0246 |
        | 2018 |        0.0083 |     -0.0056 |          -0.0219 |
        | 2019 |       -0.0028 |     -0.0121 |          -0.0246 |
        | 2020 |       -0.0758 |     -0.1142 |          -0.1291 |
        | 2021 |       -0.0388 |     -0.0417 |          -0.0774 |
        | 2022 |       -0.0292 |     -0.0193 |          -0.0473 |
        | 2023 |       -0.0348 |     -0.0135 |          -0.0604 |
        | 2024 |       -0.0299 |     -0.0277 |          -0.0613 |
        | 2025 |       -0.0333 |     -0.0393 |          -0.0546 |
        """

        government_deficit_to_gdp_ratio = self._get_gmdb_series(
            self._government_variable("govdef_GDP", level),
            in_percent=True,
            gmdb_forecasts=gmdb_forecasts,
        )

        return finalize_dataset(
            dataset=government_deficit_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Deficit to GDP Ratio",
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
    def get_government_interest_expenditure(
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
        Get the government interest expenditure of a variety of countries from the IMF's Government Finance
        Statistics: the interest a government pays on its debt.

        Government interest expenditure is the interest a government owes on its debt. The IMF's Government Finance
        Statistics record it for the general government (the central, state and local governments and the social security
        funds together) as GFS item 24, interest payable, which is D.41 in the national accounts.

        The interest is recorded when it accrues rather than when it is paid, and before the interest the government
        receives is netted against it. It is therefore higher than the net interest of a national budget: for the United
        States, the general government interest also covers the states and local governments, and the federal net
        interest the Congressional Budget Office reports subtracts the interest the federal government receives.

        A rising interest bill can come from more debt or from debt being refinanced at higher rates, and the level alone
        does not separate the two, so read it beside the debt to GDP ratio. The amounts are in millions of national
        currency, so compare countries through their growth rates rather than through their levels.

        Also known as: interest payments, debt service cost, interest outlays, cost of
        government debt.

        Data source:
        - International Monetary Fund, Quarterly Government Finance Statistics, general government interest (QGFS,
          G24_T_XDC):
          https://data.imf.org/en/datasets/IMF.STA:QGFS

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (quarterly
                data), "yearly" (yearly data). Defaults to None, which is quarterly, the highest frequency
                published.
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
            pd.DataFrame: A DataFrame containing the Government Interest Expenditure

        Notes:
        - The figures are quarterly (the default) or yearly. Quarterly figures are not seasonally adjusted; a trailing
          window of four gives the interest over the last four quarters.
        - Countries outside the IMF's quarterly statistics are left out with a warning.
        - For countries outside these statistics, the government expenditure by function with the Public Debt
          Transactions function has the yearly public debt transactions (COFOG 01.7, mostly interest) of around 180
          countries.
        - The IMF's Quarterly Government Finance Statistics on interest expenditure cover around 40 economies, among which
          the United States, the euro area and its members, the United Kingdom, Canada, Australia, Brazil, Turkey and
          Indonesia, in millions of national currency. Levels are therefore not comparable across countries with different
          currencies, but growth rates are.
        - Data comes from the IMF's Quarterly Government Finance Statistics, further information can be found within
          https://data.imf.org/en/datasets/IMF.STA:QGFS

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_interest_expenditure(
            countries=['United States', 'Germany', 'Italy'], period='yearly')
        ```

        Which returns:

        |      |    United States |   Germany |   Italy |
        |:-----|-----------------:|----------:|--------:|
        | 2015 | 428286           |     42913 |   68116 |
        | 2016 | 468186           |     37888 |   66258 |
        | 2017 | 494638           |     34489 |   65333 |
        | 2018 | 571996           |     31787 |   64366 |
        | 2019 | 606869           |     28052 |   60214 |
        | 2020 | 541832           |     22390 |   57125 |
        | 2021 | 631404           |     21756 |   63003 |
        | 2022 | 815793           |     28018 |   81614 |
        | 2023 | 997791           |     36848 |   77780 |
        | 2024 |      1.17905e+06 |     45828 |   85484 |
        | 2025 |      1.24322e+06 |     49544 |   87145 |
        """
        period = validate_period(
            self._default_period(period, "quarterly"),
            list(imf_model.PERIOD_CODES),
            "government interest expenditure",
        )

        government_interest_expenditure = imf_model.get_government_interest(
            period, self._start_date, self._end_date
        )

        return finalize_dataset(
            dataset=government_interest_expenditure,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Interest Expenditure",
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
    def get_government_interest_expenditure_to_gdp_ratio(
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
        Get the government interest expenditure to GDP ratio of a variety of countries from the IMF: the interest a
        government pays on its debt against the size of its economy.

        The government interest expenditure to GDP ratio is the interest burden of a government: the interest the general
        government owes on its debt (GFS item 24, interest payable, D.41 in the national accounts) as a share of the
        Gross Domestic Product (GDP). It shows how much of the economy's output goes to servicing government debt. It
        rises with the debt ratio and with the interest rate the debt is refinanced at, and is the item that turns a
        primary balance into the overall balance.

        The formula is as follows:

        - Government Interest Expenditure to GDP Ratio = Interest Payable / Nominal GDP

        The ratio is a decimal fraction (0.0402 for 4.02% of GDP). On quarterly data the interest and the GDP are both
        summed over the last four quarters, an annual ratio without seasonal swings, and on yearly data over the year.

        The ratio is roughly the average interest rate on the government's debt times its debt to GDP ratio, so a rise
        comes from a higher rate, more debt or both, and the debt dynamics of the government module separate the two.
        Compare countries and years on the same IMF definitions of interest and GDP.

        Also known as: interest to GDP, debt service to GDP.

        Data source:
        - International Monetary Fund, Quarterly Government Finance Statistics, general government interest (QGFS,
          G24_T_XDC):
          https://data.imf.org/en/datasets/IMF.STA:QGFS
        - International Monetary Fund, Quarterly National Economic Accounts, nominal GDP (QNEA, B1GQ):
          https://data.imf.org/en/datasets/IMF.STA:QNEA
        - International Monetary Fund, Annual National Economic Accounts, nominal GDP (ANEA, B1GQ):
          https://data.imf.org/en/datasets/IMF.STA:ANEA

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (the ratio over
                the four quarters up to each quarter), "yearly" (the ratio over the calendar year). Defaults to
                None, which is quarterly, the highest frequency published.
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
            pd.DataFrame: A DataFrame containing the Government Interest Expenditure to GDP Ratio

        Notes:
        - The quarterly GDP is not seasonally adjusted, like the interest.
        - Countries outside the IMF's quarterly statistics are left out with a warning.
        - Both the interest and the GDP come from the IMF: its Quarterly Government Finance Statistics and its National
          Economic Accounts, for around 40 economies. The interest is on an accrual basis and before interest received is
          netted, so it is higher than the net interest of a national budget (see the government interest expenditure).
          Comparing it with the spending on a function, such as defence with the government expenditure by function to GDP
          ratio, uses the same general government and the same GDP.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        economics.get_government_interest_expenditure_to_gdp_ratio(
            countries=['United States', 'Germany', 'Italy', 'United Kingdom'], period='yearly')
        ```

        Which returns:

        |      |   United States |   Germany |   Italy |   United Kingdom |
        |:-----|----------------:|----------:|--------:|-----------------:|
        | 2015 |          0.0234 |    0.0139 |  0.041  |           0.0244 |
        | 2016 |          0.0249 |    0.0118 |  0.0389 |           0.0256 |
        | 2017 |          0.0252 |    0.0103 |  0.0375 |           0.028  |
        | 2018 |          0.0277 |    0.0092 |  0.0363 |           0.0258 |
        | 2019 |          0.0282 |    0.0079 |  0.0334 |           0.0229 |
        | 2020 |          0.0253 |    0.0064 |  0.0343 |           0.0208 |
        | 2021 |          0.0266 |    0.0059 |  0.0343 |           0.0277 |
        | 2022 |          0.0313 |    0.007  |  0.0408 |           0.0426 |
        | 2023 |          0.0359 |    0.0087 |  0.0363 |           0.0322 |
        | 2024 |          0.0402 |    0.0104 |  0.0387 |           0.0292 |
        | 2025 |          0.0404 |    0.0109 |  0.0385 |           0.0332 |
        """
        period = validate_period(
            self._default_period(period, "quarterly"),
            list(imf_model.PERIOD_CODES),
            "government interest expenditure to GDP ratio",
        )

        government_interest_expenditure_to_gdp_ratio = (
            imf_model.get_government_interest(
                period, self._start_date, self._end_date, denominator="gdp"
            )
        )

        return finalize_dataset(
            dataset=government_interest_expenditure_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Interest Expenditure to GDP Ratio",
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
    def get_government_interest_expenditure_to_revenue_ratio(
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
        Get the government interest expenditure to revenue ratio of a variety of countries from the IMF: the share of
        its revenue a government spends on interest.

        The government interest expenditure to revenue ratio is the share of its revenue a government spends on interest:
        the interest the general government owes on its debt (GFS item 24, interest payable) over its revenue (GFS item
        1: taxes, social contributions, grants and other revenue). Rating agencies use it to measure debt affordability,
        as it says how much of what the government collects is committed to its creditors before anything else is paid
        for.

        Both come from the IMF's Quarterly Government Finance Statistics for the same general government, for around 40
        economies, on an accrual basis, with the interest before interest received is netted.

        The formula is as follows:

        - Government Interest Expenditure to Revenue Ratio = Interest Payable / Government Revenue

        The ratio is a decimal fraction (0.1351 for 13.51% of revenue). On quarterly data the interest and the revenue
        are both summed over the last four quarters, an annual ratio without the seasonal swings of tax receipts, and on
        yearly data over the year.

        A rising share means less of what the government collects is left for other spending, and it can rise with a
        fall in revenue in a downturn even when the interest bill is unchanged. The four-quarter sum has no seasonal
        swings, so consecutive quarters can be compared directly.

        Also known as: interest to revenue, interest burden on revenue, debt affordability.

        Data source:
        - International Monetary Fund, Quarterly Government Finance Statistics, general government interest and revenue
          (QGFS, G24_T_XDC, G1_T_XDC):
          https://data.imf.org/en/datasets/IMF.STA:QGFS

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            period (str | None, optional): The frequency of the data. Options are: "quarterly" (the ratio over
                the four quarters up to each quarter), "yearly" (the ratio over the calendar year). Defaults to
                None, which is quarterly, the highest frequency published.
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
            pd.DataFrame: A DataFrame containing the Government Interest Expenditure to Revenue Ratio

        Notes:
        - Countries outside the IMF's quarterly statistics are left out with a warning.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2024-01-01', end_date="2025-12-31")

        economics.get_government_interest_expenditure_to_revenue_ratio(
            countries=['United States', 'France', 'Canada'])
        ```

        Which returns:

        |        |   United States |   France |   Canada |
        |:-------|----------------:|---------:|---------:|
        | 2024Q1 |          0.1258 |   0.038  |   0.0788 |
        | 2024Q2 |          0.1301 |   0.0386 |   0.0805 |
        | 2024Q3 |          0.1335 |   0.0402 |   0.0822 |
        | 2024Q4 |          0.1351 |   0.04   |   0.082  |
        | 2025Q1 |          0.1354 |   0.0416 |   0.0812 |
        | 2025Q2 |          0.1347 |   0.0418 |   0.0808 |
        | 2025Q3 |          0.1334 |   0.0423 |   0.0792 |
        | 2025Q4 |          0.1325 |   0.0427 |   0.08   |
        """
        period = validate_period(
            self._default_period(period, "quarterly"),
            list(imf_model.PERIOD_CODES),
            "government interest expenditure to revenue ratio",
        )

        government_interest_expenditure_to_revenue_ratio = (
            imf_model.get_government_interest(
                period, self._start_date, self._end_date, denominator="revenue"
            )
        )

        return finalize_dataset(
            dataset=government_interest_expenditure_to_revenue_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Interest Expenditure to Revenue Ratio",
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

    @staticmethod
    def _expenditure_functions(functions: list[str] | str | None) -> list[str]:
        """
        Returns the government functions asked for, by their names in
        `imf_model.EXPENDITURE_FUNCTIONS`, in any casing.

        Args:
            functions (list[str] | str | None): The functions, a comma-separated string, or
                None for the ten COFOG divisions.

        Returns:
            list[str]: The functions.

        Raises:
            InvalidArgumentError: When a function is not known.
        """
        names = {name.lower(): name for name in imf_model.EXPENDITURE_FUNCTIONS}
        requested = helpers.split_values(functions) or imf_model.DIVISIONS

        if unknown := [name for name in requested if str(name).lower() not in names]:
            raise InvalidArgumentError(
                f"Unknown government function(s) {', '.join(map(repr, unknown))}. Choose from "
                f"{', '.join(map(repr, imf_model.EXPENDITURE_FUNCTIONS))}."
            )

        return list(dict.fromkeys(names[str(name).lower()] for name in requested))

    @handle_errors
    def get_government_expenditure_by_function(
        self,
        countries: list[str] | str | None = None,
        functions: list[str] | str | None = None,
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
        Get the government expenditure by function of a variety of countries from the IMF: what a government spends on
        health, education, defence, social protection and its other functions.

        Government expenditure by function splits the spending of the general government (the central, state and local
        governments and the social security funds together) by purpose: health, education, defence, social protection
        and its other functions. The split follows the United Nations' Classification of the Functions of Government
        (COFOG), which Eurostat, the OECD and the IMF all publish.

        The IMF's Government Finance Statistics hold the expenditure by function yearly for around 180 countries, in
        millions of national currency; the most recent year is usually one or two years back.

        The ten COFOG divisions are General Public Services, Defence, Public Order and Safety, Economic Affairs,
        Environmental Protection, Housing and Community Amenities, Health, Recreation, Culture and Religion, Education
        and Social Protection, which add up to the Total. General Public Services include the Public Debt Transactions
        (group 01.7), which are mostly the interest on government debt, also available as a function of its own where a
        country reports it. Defence is military and civil defence, foreign military aid and defence research; military
        pensions are Social Protection.

        Levels are not comparable across countries with different currencies, but growth rates are, and
        the government expenditure by function to GDP ratio gives the shares of GDP.

        Data comes from the IMF's Government Finance Statistics, further information can be
        found within https://data.imf.org/en/datasets/IMF.STA:GFS_COFOG

        Also known as: COFOG, government spending by function, defence spending, military
        spending, health spending, education spending, social spending.

        Data source:
        - International Monetary Fund, Government Finance Statistics, expenditure by function of government (COFOG)
          (GFS_COFOG, G2MF):
          https://data.imf.org/en/datasets/IMF.STA:GFS_COFOG

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            functions (list[str] | str | None, optional): The functions to return, a list or a
                comma-separated string of the ten divisions above, "Public Debt Transactions"
                or "Total". Defaults to None, which returns the ten divisions.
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
            pd.DataFrame: A DataFrame containing the Government Expenditure by Function, with a
            (Country, Function) column

        Notes:
        - The columns are a country and a function each; a country without data for a function has no column for it,
          and countries without data are left out with a warning.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2018-01-01', end_date="2025-12-31")

        expenditure = economics.get_government_expenditure_by_function(
            countries=['United States', 'Germany'], functions='Defence,Health,Education')

        expenditure['United States']
        ```

        Which returns:

        |      |   Defence |      Health |   Education |
        |:-----|----------:|------------:|------------:|
        | 2018 |    660147 | 1.91712e+06 | 1.22016e+06 |
        | 2019 |    712831 | 2.0491e+06  | 1.26193e+06 |
        | 2020 |    744556 | 2.26781e+06 | 1.28909e+06 |
        | 2021 |    762090 | 2.45445e+06 | 1.37456e+06 |
        | 2022 |    775165 | 2.64297e+06 | 1.47586e+06 |
        | 2023 |    843209 | 2.79374e+06 | 1.54819e+06 |
        | 2024 |    911017 | 3.01146e+06 | 1.63922e+06 |
        """
        government_expenditure_by_function = imf_model.get_expenditure_by_function(
            self._expenditure_functions(functions), self._start_date, self._end_date
        )

        return finalize_dataset(
            dataset=government_expenditure_by_function,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Expenditure by Function",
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
    def get_government_expenditure_by_function_to_gdp_ratio(
        self,
        countries: list[str] | str | None = None,
        functions: list[str] | str | None = None,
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
        Get the government expenditure by function to GDP ratio of a variety of countries from the IMF: the size of
        each function of government against the economy.

        Government expenditure by function to GDP is the spending of the general government on each function of the
        United Nations' Classification of the Functions of Government (COFOG) as a share of the Gross Domestic Product
        (GDP). Shares of GDP make the functions comparable across countries and over time, such as against NATO's
        defence spending targets, which are set as a share of GDP.

        The IMF publishes the shares yearly for around 180 countries; the most recent year is usually one or two years
        back.

        For the interest on the debt, the government interest expenditure to GDP ratio uses the same general government
        and the same GDP, so the two together answer whether a government pays more in interest than it spends on defence.

        The formula is as follows, with Function Expenditure the expenditure on the function:

        - Government Expenditure by Function to GDP Ratio = Function Expenditure / Nominal GDP

        The ratio is a decimal fraction (0.0311 for 3.11% of GDP).

        Each function follows the COFOG classification rather than a national budget line, so a function's total can
        differ from the budget of the ministry that carries its name, and countries compare only on that shared
        definition. A change in the ratio can come from the spending or from GDP, so read the spending in its own amount
        before attributing a move to the government.

        Also known as: defence spending to GDP, military spending to GDP, health spending to
        GDP, education spending to GDP, social spending to GDP, COFOG to GDP.

        Data source:
        - International Monetary Fund, Government Finance Statistics, expenditure by function of government in percent of
          GDP (GFS_COFOG, G2MF, POGDP_PT):
          https://data.imf.org/en/datasets/IMF.STA:GFS_COFOG

        Args:
            countries (list[str] | str | None, optional): A list of countries or a single country to include in the results. Defaults to None.
            functions (list[str] | str | None, optional): The functions to return, a list or a
                comma-separated string of the ten COFOG divisions, "Public Debt Transactions"
                or "Total". Defaults to None, which returns the ten divisions.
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
            pd.DataFrame: A DataFrame containing the Government Expenditure by Function to GDP
            Ratio, with a (Country, Function) column

        Notes:
        - The ratio is the IMF's own figure, published in percent and divided by 100 here.
        - The ten divisions, the Public Debt Transactions (group 01.7, mostly interest) and the Total are described with
          the government expenditure by function. Defence covers military and civil defence, foreign military aid and
          defence research, not military pensions, so it differs from NATO's definition and from a national defence
          budget.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2015-01-01', end_date="2025-12-31")

        defence = economics.get_government_expenditure_by_function_to_gdp_ratio(
            countries=['United States', 'Japan', 'Germany', 'United Kingdom'], functions='Defence')

        defence.xs('Defence', axis=1, level='Function')
        ```

        Which returns:

        |      |   United States |   Japan |   Germany |   United Kingdom |
        |:-----|----------------:|--------:|----------:|-----------------:|
        | 2015 |          0.0327 |  0.0086 |    0.0094 |           0.0198 |
        | 2016 |          0.0318 |  0.0079 |    0.0096 |           0.0189 |
        | 2017 |          0.0314 |  0.0085 |    0.0099 |           0.0185 |
        | 2018 |          0.032  |  0.009  |    0.0105 |           0.0183 |
        | 2019 |          0.0331 |  0.0089 |    0.0106 |           0.0196 |
        | 2020 |          0.0348 |  0.0092 |    0.0112 |           0.0214 |
        | 2021 |          0.0321 |  0.0099 |    0.0114 |           0.0212 |
        | 2022 |          0.0298 |  0.0092 |    0.0115 |           0.0214 |
        | 2023 |          0.0303 |  0.0105 |    0.0125 |           0.022  |
        | 2024 |          0.0311 |  0.013  |    0.0135 |           0.0225 |
        """
        government_expenditure_by_function_to_gdp_ratio = (
            imf_model.get_expenditure_by_function(
                self._expenditure_functions(functions),
                self._start_date,
                self._end_date,
                to_gdp=True,
            )
        )

        return finalize_dataset(
            dataset=government_expenditure_by_function_to_gdp_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Expenditure by Function to GDP Ratio",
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
    def get_government_debt_dynamics(
        self,
        countries: list[str] | str | None = None,
        level: str = "general",
        transform: str | list[str] | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the government debt dynamics of a variety of countries: the interest-growth differential ($$r - g$$) and the
        primary balance that keeps the debt-to-GDP ratio stable, next to the primary balance the government ran.

        Government debt dynamics describe how the debt-to-GDP ratio moves from year to year. Each year the ratio of the
        year before grows with the interest on the debt, shrinks with the growth of nominal GDP and falls by the primary
        balance (the budget balance before interest):

        - Debt to GDP(t) = Debt to GDP(t-1) * (1 + Effective Interest Rate) / (1 + Nominal GDP Growth) - Primary Balance(t)

        The interest-growth differential ($$r - g$$), the effective interest rate minus the growth of nominal GDP,
        therefore decides how much primary balance keeps the ratio stable. When r is below g, as Blanchard (2019)
        documents for most of US history, debt shrinks relative to GDP without a primary surplus and a primary deficit
        can still keep the ratio stable; when r exceeds g, a primary surplus is needed.

        The Effective Interest Rate is the interest of the year over the debt at the end of the year before, with Debt to
        GDP(t-1) the ratio of the year before. The formula is as follows:

        - Effective Interest Rate = Interest to GDP * (1 + Nominal GDP Growth) / Debt to GDP(t-1)
        - Interest Growth Differential = Effective Interest Rate - Nominal GDP Growth
        - Primary Balance = Budget Balance to GDP + Interest to GDP
        - Debt Stabilizing Primary Balance = Interest Growth Differential / (1 + Nominal GDP Growth) * Debt to GDP(t-1)
        - Primary Balance Gap = Primary Balance - Debt Stabilizing Primary Balance

        The Primary Balance Gap compares the primary balance the government ran with the one that stabilizes the debt: it
        is negative when the debt-to-GDP ratio rises. Every value is a decimal (0.03 for 3%, or 3% of GDP), yearly, with
        a positive primary balance a surplus.

        For more information, see the following sources:

        - Blanchard, O. (2019). "Public Debt and Low Interest Rates." American Economic Review, 109(4), 1197-1229.
        - International Monetary Fund (2013). "Staff Guidance Note for Public Debt Sustainability Analysis in
          Market-Access Countries." IMF Policy Paper, 9 May 2013.

        Also known as: $$r - g$$, r minus g, interest-growth differential, snowball effect, debt-stabilising primary
        balance, fiscal sustainability gap.

        Data source:
        - Global Macro Database, Government debt and deficit to GDP, nominal GDP (govdebt_GDP, govdef_GDP, nGDP):
          https://www.globalmacrodata.com/documentation.html
        - International Monetary Fund, Government Finance Statistics, general government interest (QGFS, G24_T_XDC):
          https://data.imf.org/en/datasets/IMF.STA:QGFS
        - International Monetary Fund, Annual National Economic Accounts, nominal GDP (ANEA, B1GQ):
          https://data.imf.org/en/datasets/IMF.STA:ANEA

        Args:
            countries (list[str] | str | None, optional): The countries to include in the data. Defaults to None,
                which includes every country with interest expenditure and debt.
            level (str, optional): The government the debt and budget balance cover. Options are: "consolidated" (the
                Global Macro Database's combination of general and central government figures, with the longest
                history), "general" (general government: central, state and local government and social security,
                as the interest expenditure covers), "central" (central government only). Defaults to "general".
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
            pd.DataFrame: The Effective Interest Rate, Nominal GDP Growth, Interest-Growth Differential, Debt to GDP
            Ratio, Primary Balance, Debt-Stabilizing Primary Balance and Primary Balance Gap per country and year.

        Notes:
        - The Interest Growth Differential and Debt Stabilizing Primary Balance are the columns Interest-Growth
          Differential and Debt-Stabilizing Primary Balance.
        - The interest is the general government's interest expenditure of the IMF's government finance statistics, as a
          share of GDP (around 40 economies, see the government interest expenditure to GDP ratio); the debt and budget
          balance to GDP and the nominal GDP come from the Global Macro Database. The interest is gross (before interest
          received), so the effective interest rate is that of the gross debt.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(start_date='2019-01-01', end_date='2024-12-31')

        economics.get_government_debt_dynamics(countries=['United States', 'Italy'])['Italy'].T
        ```

        Which returns:

        |                                  |   2019 |    2020 |    2021 |    2022 |    2023 |   2024 |
        |:---------------------------------|-------:|--------:|--------:|--------:|--------:|-------:|
        | Effective Interest Rate          | 0.0252 |  0.0236 |  0.0244 |  0.0304 |  0.0283 | 0.0299 |
        | Nominal GDP Growth               | 0.0148 | -0.0743 |  0.1033 |  0.0844 |  0.0724 | 0.0277 |
        | Interest-Growth Differential     | 0.0104 |  0.098  | -0.0789 | -0.0541 | -0.0441 | 0.0023 |
        | Debt to GDP Ratio                | 1.339  |  1.5438 |  1.4582 |  1.3836 |  1.3394 | 1.3474 |
        | Primary Balance                  | 0.0184 | -0.0598 | -0.0548 | -0.0402 | -0.0345 | 0.005  |
        | Debt-Stabilizing Primary Balance | 0.0138 |  0.1417 | -0.1103 | -0.0727 | -0.0569 | 0.0029 |
        | Primary Balance Gap              | 0.0046 | -0.2015 |  0.0555 |  0.0325 |  0.0224 | 0.0021 |
        """
        debt_to_gdp = self._get_gmdb_series(
            self._government_variable("govdebt_GDP", level), in_percent=True
        )
        balance_to_gdp = self._get_gmdb_series(
            self._government_variable("govdef_GDP", level), in_percent=True
        )
        nominal_gdp = gmdb_model.get_nominal_gross_domestic_product(
            gmd_dataset=self._get_gmdb_dataset()
        )
        # The year before the start, for the debt the first year's interest is paid on.
        interest_to_gdp = imf_model.get_government_interest(
            "yearly",
            f"{int(self._start_date[:4]) - 1}-01-01",
            self._end_date,
            denominator="gdp",
        )

        if interest_to_gdp.empty or debt_to_gdp.empty:
            raise ValueError(
                "The government interest expenditure or debt could not be retrieved, so there "
                "are no debt dynamics."
            )

        # Every year in between, so the previous year is the year before.
        years = pd.period_range(
            min(debt_to_gdp.index.min(), interest_to_gdp.index.min()),
            max(debt_to_gdp.index.max(), interest_to_gdp.index.max()),
            freq="Y",
        )
        debt_to_gdp = debt_to_gdp.reindex(years)
        balance_to_gdp = balance_to_gdp.reindex(years)
        interest_to_gdp = interest_to_gdp.reindex(years)
        nominal_gdp_growth = nominal_gdp.reindex(years).pct_change(fill_method=None)

        dynamics = {}
        for country in interest_to_gdp.columns.intersection(debt_to_gdp.columns):
            previous_debt_to_gdp = debt_to_gdp[country].shift(1)
            country_growth = nominal_gdp_growth.get(country)

            if country_growth is None:
                continue

            effective_interest_rate = debt_dynamics_model.get_effective_interest_rate(
                interest_to_gdp[country], previous_debt_to_gdp, country_growth
            )
            primary_balance = balance_to_gdp.get(country) + interest_to_gdp[country]
            stabilizing_primary_balance = (
                debt_dynamics_model.get_debt_stabilizing_primary_balance(
                    effective_interest_rate, country_growth, previous_debt_to_gdp
                )
            )
            dynamics[country] = pd.DataFrame(
                {
                    "Effective Interest Rate": effective_interest_rate,
                    "Nominal GDP Growth": country_growth,
                    "Interest-Growth Differential": effective_interest_rate
                    - country_growth,
                    "Debt to GDP Ratio": debt_to_gdp[country],
                    "Primary Balance": primary_balance,
                    "Debt-Stabilizing Primary Balance": stabilizing_primary_balance,
                    "Primary Balance Gap": primary_balance
                    - stabilizing_primary_balance,
                }
            )

        if not dynamics:
            raise ValueError(
                "No country has both interest expenditure and debt, so there are no debt dynamics."
            )

        debt_dynamics = pd.concat(dynamics, axis=1)
        debt_dynamics.columns.names = ["Country", None]

        return finalize_dataset(
            dataset=debt_dynamics,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Government Debt Dynamics",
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
    def get_trust_in_government(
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
        Get the trust in government of a variety of countries: the share of people who have confidence in their
        national government.

        Trust in government is the share of people who report having confidence in their national government. It answers
        how much legitimacy and support a government has among its citizens, which matters for how well it can carry out
        reforms, collect taxes and steer the public through a crisis.

        It is the share of respondents answering "yes" (the other response categories being "no" and "don't know") to the
        survey question: "In this country, do you have confidence in... national government?" The question is that of the
        Gallup World Poll. The OECD publishes it in its How's Life? well-being database, yearly, as a decimal fraction of
        that population (0.3933 for 39.33%), for both sexes and all education levels together.

        A higher share points to more confidence in the national government. The share moves with the economy, with
        scandals and with elections, and it can rise for a while at the start of a crisis as people rally behind their
        leaders, so year-to-year changes reflect events as much as lasting attitudes. It compares best with the country's
        own history and with countries of a similar political system, and alongside other measures of institutional trust
        such as trust in the courts or the police.

        For more information, see the following sources:

        - OECD, Trust in government: https://www.oecd.org/en/data/indicators/trust-in-government.html
        - OECD (2017). OECD Guidelines on Measuring Trust. OECD Publishing, Paris:
          https://www.oecd.org/en/publications/oecd-guidelines-on-measuring-trust_9789264278219-en.html

        Also known as: political trust, institutional trust.

        Data source:
        - OECD, How's Life? Well-being, trust in the national government (DSD_HSL@DF_HSL_FWB, 14_3):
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
            pd.DataFrame: A DataFrame containing the Trust in Government.

        Notes:
        - The breakdowns by sex and education level that the OECD publishes alongside it are not returned. Due to
          small sample sizes, the OECD pools the country averages of these breakdowns (by age, gender and education)
          over 2010-18 to improve the accuracy of the estimates.
        - The survey answer is a single yes or no, so it shows how many people trust the government but not how
          strongly, and as a survey of a national sample the yearly share carries a sampling error. People may read
          "national government" as the government of the day or as the institutions of the state, and the reading
          differs across languages and political cultures, so differences between countries mix trust with how the
          question is understood. Surveys that ask the same question on a scale, as the OECD's own Trust Survey does,
          give different levels for the same country.
        - Related measures are the economic policy uncertainty and the geopolitical risk index, which follow politics
          through news coverage rather than surveys, and the poverty rate and the income inequality, which the OECD
          reports among the same well-being indicators.
        - The sample of the Gallup World Poll is designed ex ante to be nationally representative of the population aged
          15 and over.
        - The OECD's Guidelines on Measuring Trust (2017) set out how such survey questions are framed and how far their
          answers can be compared.

        As an example:

        ```python
        from financetoolkit import Economics

        economics = Economics(end_date="2025-12-31")

        trust_in_government = economics.get_trust_in_government()

        trust_in_government.loc[:, ['United States', 'Greece', 'Japan']]
        ```

        Which returns:

        |      |   United States |   Greece |   Japan |
        |:-----|----------------:|---------:|--------:|
        | 2006 |          0.4756 |   0.4345 |  0.2952 |
        | 2007 |          0.4756 |   0.4345 |  0.2952 |
        | 2008 |          0.4335 |   0.2764 |  0.2478 |
        | 2009 |          0.4335 |   0.2764 |  0.2478 |
        | 2010 |          0.4335 |   0.2764 |  0.2478 |
        | 2011 |          0.34   |   0.1483 |  0.2528 |
        | 2012 |          0.34   |   0.1483 |  0.2528 |
        | 2013 |          0.34   |   0.1483 |  0.2528 |
        | 2014 |          0.3309 |   0.2527 |  0.3649 |
        | 2015 |          0.3309 |   0.2527 |  0.3649 |
        | 2016 |          0.3309 |   0.2527 |  0.3649 |
        | 2017 |          0.3544 |   0.2311 |  0.4029 |
        | 2018 |          0.3544 |   0.2311 |  0.4029 |
        | 2019 |          0.3544 |   0.2311 |  0.4029 |
        | 2020 |          0.3933 |   0.3518 |  0.3819 |
        | 2021 |          0.3933 |   0.3518 |  0.3819 |
        | 2022 |          0.3933 |   0.3518 |  0.3819 |
        | 2023 |          0.2944 |   0.2732 |  0.3215 |
        | 2024 |          0.2944 |   0.2732 |  0.3215 |
        | 2025 |          0.2944 |   0.2732 |  0.3215 |
        """
        trust_in_government = oecd_model.get_trust_in_government(
            start_date=self._start_date, end_date=self._end_date
        )

        return finalize_dataset(
            dataset=trust_in_government,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            indicator_name="Trust in Government",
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
