"""Toolkit Module"""

__docformat__ = "google"


import contextlib
import os
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from financetoolkit import (
    currencies_model,
    earnings_model,
    finra_model,
    yfinance_model,
)
from financetoolkit.cache import cache_controller, policy_model, ticker_model
from financetoolkit.discovery.discovery_model import (
    search_crypto_news as _search_crypto_news,
    search_forex_news as _search_forex_news,
    search_press_releases as _search_press_releases,
    search_stock_news as _search_stock_news,
)
from financetoolkit.fmp_model import (
    add_price_target_metrics as _add_price_target_metrics,
    check_congress_chamber,
    determine_subscription_plan as _determine_subscription_plan,
    get_analyst_consensus as _get_analyst_consensus,
    get_analyst_estimates as _get_analyst_estimates,
    get_analyst_recommendations as _get_analyst_recommendations,
    get_beneficial_ownership as _get_beneficial_ownership,
    get_commitment_of_traders as _get_commitment_of_traders,
    get_company_notes as _get_company_notes,
    get_congressional_trades as _get_congressional_trades,
    get_dividend_calendar as _get_dividend_calendar,
    get_earnings_calendar as _get_earnings_calendar,
    get_earnings_call_transcripts as _get_earnings_call_transcripts,
    get_employee_count as _get_employee_count,
    get_esg_ratings as _get_esg_ratings,
    get_esg_scores as _get_esg_scores,
    get_etf_asset_exposure as _get_etf_asset_exposure,
    get_etf_country_weightings as _get_etf_country_weightings,
    get_etf_holdings as _get_etf_holdings,
    get_etf_information as _get_etf_information,
    get_etf_sector_weightings as _get_etf_sector_weightings,
    get_executive_compensation as _get_executive_compensation,
    get_executives as _get_executives,
    get_insider_trade_statistics as _get_insider_trade_statistics,
    get_institutional_ownership as _get_institutional_ownership,
    get_mergers_acquisitions as _get_mergers_acquisitions,
    get_mutual_fund_holders as _get_mutual_fund_holders,
    get_price_target_history as _get_price_target_history,
    get_price_targets as _get_price_targets,
    get_profile as _get_profile,
    get_quote as _get_quote,
    get_rating as _get_rating,
    get_ratios_ttm as _get_ratios_ttm,
    get_revenue_segmentation as _get_revenue_segmentation,
    get_shares_float as _get_shares_float,
    get_stock_grades as _get_stock_grades,
    get_stock_splits as _get_stock_splits,
    report_refused_api_key as _report_refused_api_key,
)
from financetoolkit.fundamentals_model import collect_financial_statements
from financetoolkit.helpers import (
    ANNUAL_FILING_DEADLINE_MONTHS,
    QUARTERLY_FILING_DEADLINE_MONTHS,
    QUARTERS_PER_YEAR,
    LazyDict,
    add_basket_total,
    calendar_periods,
    common_size_statement,
    determine_availability_dates,
    determine_period_end_dates,
    determine_period_end_months,
    fill_diluted_shares,
    latest_period_values,
    prepare_supplied_historical_data,
    report_long_trailing,
    run_in_parallel,
    trailing_cash_flow,
    trailing_sum,
)
from financetoolkit.historical_model import (
    calculate_period_average as _calculate_period_average,
    convert_daily_to_other_period as _convert_daily_to_other_period,
    convert_historical_data_currency as _convert_historical_data_currency,
    convert_prices_currency as _convert_prices_currency,
    get_historical_data as _get_historical_data,
    get_historical_statistics as _get_historical_statistics,
)
from financetoolkit.normalization_model import (
    get_normalization_files as _get_normalization_files,
    initialize_statements_and_normalization as _initialize_statements_and_normalization,
)
from financetoolkit.utilities import logger_model, validation_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_period,
    hold_errors,
    report_held_errors,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources, without_sources
from financetoolkit.utilities.statistics_model import (
    WHOLE_RANGE_PERIOD,
    apply_rounding,
    calculate_growth,
    get_period_labels,
)
from financetoolkit.utilities.transform_model import (
    transform_result,
    transform_time_series,
)
from financetoolkit.utilities.validation_model import (
    EURO_RISK_FREE_RATES,
    TREASURY_RISK_FREE_RATES,
)

if TYPE_CHECKING:
    # TYPE_CHECKING only: the module controllers are imported when first used, so that
    # importing the Finance Toolkit does not load every module and its dependencies.
    from financetoolkit.econometrics.econometrics_controller import Econometrics
    from financetoolkit.economics.economics_controller import Economics
    from financetoolkit.etf.etf_controller import ETF
    from financetoolkit.fixedincome.fixedincome_controller import FixedIncome
    from financetoolkit.models.models_controller import Models
    from financetoolkit.options.options_controller import Options
    from financetoolkit.performance.performance_controller import Performance
    from financetoolkit.portfolio.construction.construction_controller import (
        PortfolioConstruction,
    )
    from financetoolkit.ratios.ratios_controller import Ratios
    from financetoolkit.risk.risk_controller import Risk
    from financetoolkit.technicals.technicals_controller import Technicals

# Displays messages, warnings and errors when the Finance Toolkit hits issues.
logger_model.setup_logger()
logger = logger_model.get_logger()

# A free float below this share of the shares outstanding is an error in the source.
MINIMUM_FREE_FLOAT = 0.01

# How far before the date range the risk free rate is looked up, in calendar days, so the
# first days of the range take the last quote before it: longer than a bond market is closed
# (a long weekend around a holiday).
RATE_LOOKBACK_DAYS = 14
# The price columns that hold the rate in the risk free rate data, as in the Treasury data.
RATE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]

# ruff: noqa: E501

# The calendar days of prices before the start date that the technical indicators and daily
# ratios are calculated from: about 250 trading days, ten times the window of a 25-day Wilder
# or exponential average (RSI, ATR and ADX use 14), after which the starting value no longer
# moves the indicator by more than 0.04 points, enough for a 200-day moving average to exist
# on the start date and a full year of dividends for the daily dividend yield.
PRICE_LOOKBACK_DAYS = 366

# The daily prices that give two returns, the fewest a spread, ratio or regression of returns
# (and most technical indicators) has a value for.
MINIMUM_DAILY_OBSERVATIONS = 3
# FinancialModelingPrep keeps only today's analyst estimates, so with point_in_time they count for an end
# date at most this many days ago: a weekend and a few holidays, never an earlier quarter.
ANALYST_ESTIMATES_POINT_IN_TIME_DAYS = 7
# The days of a quarter: with yearly statements, an earnings announcement belongs to the year in
# which the quarter before it ended.
QUARTER_DAYS = 92

TTM_MESSAGE = (
    "ttm can not be combined with growth, transform, trailing or calendar_years: it returns the trailing twelve "
    "months as one column, not a series of periods. Use calendar_years=True, or trailing=4 on quarterly data, for a "
    "series."
)

CALENDAR_YEARS_PLAN_MESSAGE = (
    "calendar_years is not available with Yahoo Finance or the Free plan of FinancialModelingPrep: comparing "
    "companies by calendar year needs several years of quarterly statements and they only hold the latest few "
    "quarters. A paid FinancialModelingPrep plan provides them (https://www.jeroenbouma.com/fmp). Use ttm=True "
    "to compare companies on their latest twelve months. Only build calendar years from other sources when asked "
    "to, and say they are your own estimate rather than Finance Toolkit figures."
)

CALENDAR_YEARS_TRAILING_MESSAGE = "calendar_years can not be combined with trailing: every column already is one calendar year of quarters."

# Rows of the income statement that are an average over a period rather than an amount earned in it.
INCOME_STATEMENT_AVERAGES = [
    "Weighted Average Shares",
    "Weighted Average Shares Diluted",
    "Tax Rate for Calcs",
]

# A common-size statement holds shares of the revenue or the total assets, whose growth is the growth of a ratio
# rather than of an amount; the change in a share is its difference over time (percentage points).
COMMON_SIZE_GROWTH_MESSAGE = (
    "common_size can not be combined with growth: the growth of a share of the revenue or the total assets is the "
    "growth of a ratio. Pass transform='diff' with common_size for the change in the shares (in percentage points), "
    "or leave common_size out for the growth of the amounts."
)
# The income statement lines that are no amounts (share counts, per-share figures and Yahoo Finance's tax
# rate), which a common-size income statement leaves out as a share of the revenue means nothing for them.
INCOME_STATEMENT_NOT_AMOUNTS = [
    "EPS",
    "EPS Diluted",
    "Weighted Average Shares",
    "Weighted Average Shares Diluted",
    "Tax Rate for Calcs",
]

# The Treasury yields: rates in percent, which a currency conversion leaves as they are.
TREASURY_YIELD_TICKERS = ("^IRX", "^FVX", "^TNX", "^TYX")

# Profile country codes (ISO 3166-1 alpha-2) whose name in Damodaran's equity risk premium
# table (get_market_risk_premium) differs from economics.helpers.COUNTRY_CODES or is not
# in it. Many US-listed companies are domiciled in these offshore jurisdictions. Puerto
# Rico has no entry of its own and carries the rating of the United States.
RISK_PREMIUM_COUNTRIES: dict[str, str] = {
    "AD": "Andorra (Principality of)",
    "AW": "Aruba",
    "BM": "Bermuda",
    "BS": "Bahamas",
    "CD": "Congo (Democratic Republic of)",
    "CG": "Congo (Republic of)",
    "CI": "Ivory Coast",
    "CK": "Cook Islands",
    "CW": "Curacao",
    "GG": "Guernsey",
    "IM": "Isle of Man",
    "JE": "Jersey (States of)",
    "KR": "Korea",
    "KY": "Cayman Islands",
    "MK": "Macedonia",
    "MO": "Macau",
    "MS": "Montserrat",
    "PR": "United States",
    "SX": "St. Maarten",
    "SZ": "Swaziland",
    "TC": "Turks and Caicos Islands",
}

# The code of the countries whose name in a Yahoo Finance profile is not that of the premium table.
RISK_PREMIUM_CODES: dict[str, str] = {
    "Andorra": "AD",
    "Democratic Republic of the Congo": "CD",
    "Eswatini": "SZ",
    "Jersey": "JE",
    "North Macedonia": "MK",
    "Puerto Rico": "PR",
    "Republic of the Congo": "CG",
    "Sint Maarten": "SX",
}

# Used as the Toolkit's default API key when set as an environment variable.
API_KEY: str = os.environ.get("FINANCIAL_MODELING_PREP_API_KEY", "")
FRED_API_KEY: str = os.environ.get("FRED_API_KEY", "")


@filter_shown_columns
@track_sources
class Toolkit:
    """
    The Finance Toolkit is an open-source toolkit in which
    all 1400+ financial methods
    are written down in the most simplistic way allowing for complete transparency
    of the calculation method. This allows you to not have to rely on metrics
    from other providers and, given a financial statement, allow for efficient manual
    calculations. This leads to one uniform method of calculation being applied that
    is available and understood by everyone.
    """

    def __init__(
        self,
        tickers: list | str | None = None,
        api_key: str = API_KEY,
        start_date: str | None = None,
        end_date: str | None = None,
        quarterly: bool = False,
        use_cached_data: bool | str | cache_controller.Cache | None = None,
        risk_free_rate: str = "10y",
        benchmark_ticker: str | None = "SPY",
        enforce_source: str | None = None,
        historical: pd.DataFrame = pd.DataFrame(),
        balance: pd.DataFrame = pd.DataFrame(),
        income: pd.DataFrame = pd.DataFrame(),
        cash: pd.DataFrame = pd.DataFrame(),
        format_location: str = "",
        convert_currency: bool | None = None,
        intraday_period: str | None = None,
        rounding: int | None = 4,
        remove_invalid_tickers: bool = False,
        sleep_timer: bool | None = None,
        progress_bar: bool = True,
        fred_api_key: str = FRED_API_KEY,
        allow_stale_oecd_cache: bool = True,
        point_in_time: bool = False,
        basket: bool = False,
        currency: str | None = None,
    ):
        """
        Initializes a Toolkit object with a ticker or a list of tickers. The way the Toolkit is initialized
        will define how the data is collected. For example, if you enable the quarterly flag, you will
        be able to collect quarterly data. Next to that, you can define the start and end date to specify
        a specific range. Data retrieved from an external source (statements, prices, economic indicators and so on)
        is cached by default, so it is only retrieved again once it may have changed; what the Finance Toolkit
        calculates itself is never cached. Set `use_cached_data` to False to switch this off, or to a string, e.g.
        "datasets", to store the cache in a specific location.

        The cache keeps track of what it already holds per ticker and per date range, so changing a parameter
        does not throw the rest away. Widening the period only retrieves the years that were missing, adding a
        ticker only retrieves that ticker, and repeating a request retrieves nothing at all.

        It is good to note that the Finance Toolkit will always attempt to acquire data from Financial Modeling Prep
        if an API key is set. If this isn't the case, the data comes from Yahoo Finance. In case you have an API key
        set and the current plan doesn't allow for the data to be collected, the Toolkit will automatically switch to
        Yahoo Finance. You can disable this behaviour by setting the `enforce_source` variable to "FinancialModelingPrep".

        For more information on the capabilities of the Finance Toolkit see here: https://www.jeroenbouma.com/projects/financetoolkit

        Args:
            tickers (list | str | None): A list of strings containing the company ticker(s), or a string with one or
            more separated by commas. E.g. ['TSLA', 'MSFT'], 'TSLA' or 'TSLA, MSFT'.
            Find tickers on various websites or via the FinanceDatabase: https://github.com/JerBouma/financedatabase. Defaults to None.
            api_key (str): An API key from FinancialModelingPrep. Obtain one at https://www.jeroenbouma.com/fmp or leave it
            empty to use Yahoo Finance where possible. The Free plan covers 87 tickers (such as AAPL, MSFT, GOOGL, AMZN,
            TSLA, NVDA and META), Starter the companies on US exchanges and Premium adds the UK and Canada; any other
            ticker is retrieved from Yahoo Finance where possible. Defaults to the value of the
            FINANCIAL_MODELING_PREP_API_KEY environment variable if set, otherwise an empty string.
            start_date (str | None): A string containing the start date of the data. Needs to be formatted as YYYY-MM-DD.
            Defaults to 5 years/quarters back from the end date depending on the 'quarterly' flag.
            end_date (str | None): A string containing the end date of the data. Needs to be formatted as YYYY-MM-DD.
            Defaults to today.
            quarterly (bool): A boolean indicating whether to collect quarterly data. Defaults to False (yearly).
            Note that historical data can still be collected for any period and interval.
            use_cached_data (bool | str | None): Whether to cache the data retrieved from external sources. None or
            True uses the shared cache database in the user configuration directory, which is also the one the MCP
            server reads and writes, False retrieves everything every time and a string is the path to a dedicated
            cache folder or database file. Defaults to None, which caches unless the FINANCE_TOOLKIT_CACHE_ENABLED environment
            variable is set to 0.
            risk_free_rate (str): The risk free rate of the calculations that use one, such as excess returns, the
            Sharpe ratio, the CAPM and option prices. Options are: "13w", "5y", "10y" and "30y" (the US Treasury
            yields of those maturities) and "eur_3m", "eur_6m", "eur_1y", "eur_2y", "eur_3y", "eur_5y", "eur_7y",
            "eur_10y", "eur_15y", "eur_20y" and "eur_30y" (the spot rate of that maturity on the ECB's euro area
            yield curve of the AAA-rated central governments, available from 6 September 2004). The euro spot
            rates are continuously compounded at the source and converted to semi-annual compounding, the
            convention of the Treasury yields, so every calculation reads them the same way. Defaults to "10y".
            benchmark_ticker (str | None): The benchmark ticker (e.g., 'SPY' for S&P 500). Used for comparative analysis
            (CAPM, Alpha, Beta). Defaults to "SPY". Set to None to disable benchmark comparison.
            enforce_source (str | None): Enforce data source ('FinancialModelingPrep' or 'YahooFinance').
            Defaults to None (uses FMP if api_key provided, otherwise YahooFinance, with fallback).
            historical (pd.DataFrame): Custom historical price data. See
            https://www.jeroenbouma.com/projects/financetoolkit/docs/external-datasets for how to supply your own data.
            Defaults to an empty DataFrame.
            balance (pd.DataFrame): Custom balance sheet data. See the external datasets guide linked above. Defaults to an empty DataFrame.
            income (pd.DataFrame): Custom income statement data. See the external datasets guide linked above. Defaults to an empty DataFrame.
            cash (pd.DataFrame): Custom cash flow statement data. See the external datasets guide linked above. Defaults to an empty DataFrame.
            format_location (str): Path to custom normalization files. Defaults to "".
            convert_currency (bool | None): Convert financial statements currency to match historical data currency.
            Important for cross-ticker comparison and calculations involving both data types.
            Defaults to None, which converts them. False keeps them in the currency they are reported in.
            With a currency the statements are always converted, to that currency.
            intraday_period (str | None): Intraday data interval ('1min', '5min', '15min', '30min', '1hour').
            Enables short-term analysis using Risk, Performance, and Technicals modules. Requires FMP Premium.
            Defaults to None (no intraday data).
            rounding (int | None): Number of decimal places for results. Defaults to 4.
            remove_invalid_tickers (bool): Remove tickers that fail data retrieval. Defaults to False.
            sleep_timer (bool | None): Enable sleep timer on FMP rate limit (requires Premium).
            Defaults to None (determined by FMP plan: True for Premium, False for Free). It only controls
            sleeping: the plan is always determined from the API key.
            progress_bar (bool): Show progress bar for operations involving multiple tickers. Defaults to True.
            fred_api_key (str): A FRED API key used to retrieve ICE BofA bond index data via the fixedincome module
            (option-adjusted spread, effective yield, total return, yield to worst). Obtain a free key at
            https://fred.stlouisfed.org/docs/api/api_key.html. Can also be set via the FRED_API_KEY environment
            variable. Defaults to the value of FRED_API_KEY if set, otherwise an empty string.
            allow_stale_oecd_cache (bool): the OECD API (used by the economics module) enforces a hard rate
            limit (60 downloads/hour). When True, a rate-limited call falls back to the most recently cached
            successful response for that query instead of empty data, which may then be stale.
            Independent of use_cached_data (which governs this Toolkit's own config/ticker cache, a
            different mechanism). Defaults to True.
            point_in_time (bool): Use each period's figures only from the day they were filed, as a backtest
            would have seen them: the statements leave out the periods filed after end_date and daily ratios
            apply a period's figures from its filing day instead of from its period end. This needs the
            filing dates of FinancialModelingPrep: tickers without them (Yahoo Finance data, supplied
            statements and companies that do not file with the SEC) are left out of the statements and
            everything calculated from them, and analyst estimates only count with an end_date in the
            last 7 days. toolkit.economics then gives the US series of FRED as first published, indexed
            by the day each was published, and leaves out the rest. See "Point in time" below. Defaults
            to False.
            basket (bool): Analyse the tickers as one basket as well: a company named "Total" is added
            whose financial statements are the sums of those of the tickers, so every ratio and model is
            also calculated for the group as a whole (on the summed figures, not as an average of the
            ratios) and the market cap of the Total is the sum of theirs. See "Basket" below. Defaults
            to False.
            currency (str | None): The currency every amount of money of the Toolkit is expressed in, e.g.
            "EUR": prices, dividends, market caps and financial statements, and so the ratios, models,
            technical indicators, performance, risk and portfolio measures calculated from them. See
            "Currency" below. Defaults to None, each ticker's prices in the currency it is listed in and its
            financial statements in that currency as well (or as reported, see convert_currency).

        Currency:

            With currency="EUR", everything the Toolkit gives in money is in euros, as an investor in
            euros sees it:

            - Historical data (the historical data, every period): Open, High, Low, Close, Adj Close and
              Dividends at the exchange rate of each day, from the currency each ticker and the Benchmark
              is listed in (prices in pence are divided by 100 first). The Return and Cumulative Return
              are calculated again from the converted prices, so a fund listed in US dollars earns the
              return of the fund and of the dollar against the euro. The Volume stays a number of shares.
              A date a ticker did not trade keeps the rate of its last trading day, so its flat bar stays
              flat and the move of the rate lands in the return of its next trading day; a value at a
              date, such as the start and end of a stress scenario or of an attribution, takes the rate of
              that date.
            - Financial statements: converted from the currency they are reported in, as `convert_currency`
              does to the listing currency, at the closing rate of each fiscal period for the balance
              sheet and the average rate of the fiscal period for the income and cash flow statement.
              A currency always converts the statements, also when `convert_currency` is False.
            - Company profiles, quotes and price targets (prices, market caps, dividends, ranges and
              averages), which are those of today, at the latest exchange rate, and the analyst
              estimates (from the currency the company reports in) at the rate of the end date, that of
              the last price they are compared with (the forward P/E).
            - So the ratios, the models (DCF, WACC, intrinsic values), the technical indicators and the
              Performance, Risk, Portfolio, ETF (apart from the market values of the holdings, as the fund
              publishes them) and Econometrics modules all calculate in euros. Other
              tickers these modules retrieve, such as style indices, sector funds and the prices of
              earlier crises in a stress test, are converted as well. A ratio of a price and a flow,
              such as the P/E, divides a price at the rate of its day by earnings at the average rate
              of the fiscal period, so it moves with the difference between the two rates, as it does
              for a company listed in another currency than it reports in (ASML on NASDAQ).

            Not converted: rates and yields (the risk free rate is a US Treasury yield and the Treasury
            yields stay rates), factor returns such as those of Fama and French, the Economics and Fixed
            Income modules, the Options module (it calculates on the prices as listed, so its strikes, option
            prices and Greeks are those of the contracts in its option chains),
            intraday data (named in a warning), the exchange rates themselves (also a currency pair passed
            as a ticker, such as EURUSD, which keeps its rate in USD) and the other datasets of
            the Toolkit that hold amounts as published (the price target history, the dividend and earnings
            calendars, earnings surprises, insider and institutional figures, executive compensation,
            segment revenues). A ticker whose listing currency is unknown is taken to be listed in the
            currency, and one without an exchange rate has no prices in it; both are named in a warning.
            Prices passed to the Toolkit (historical) come without the currency they are listed in, so
            they cannot be combined with a currency: convert them before passing them instead.

        Basket:

            With basket=True, the financial statements get a "Total" next to the tickers: each line
            item of each period is the sum of that item over the tickers, so the capital expenditure of
            the Total is the combined capital expenditure of the group. The ratios and models read these
            statements, so they return the Total as well, calculated on the summed figures: the capex
            coverage ratio of the Total is the combined operating cash flow over the combined capital
            expenditure, which weighs each company by its size. Each period sums the tickers that have a
            statement for it: a company that has not reported its latest quarter yet is left out of that
            quarter, and a warning names it, so the Total of that period covers fewer companies. Within a
            period, a figure missing for one of the tickers that report it leaves that figure of the Total
            empty, so that every figure of a period covers the same companies. Per-share figures and share counts (EPS, Weighted Average Shares) do not add up across
            companies and stay empty, and so do the ratios built on them (P/E, EPS growth); ratios built
            on the market cap (EV/EBITDA, free cash flow yield) use the summed market cap of the tickers.
            The figures are only summed when they are in one currency (the currency of the historical
            data with `convert_currency`, otherwise the reported currency); for tickers in different
            currencies no Total is added and a warning says so.

        Fiscal periods and calendar periods:

            Financial statements are labelled with the calendar period in which the majority of the
            fiscal period falls, not with the company's own fiscal label and not with the calendar
            period its final day happens to sit in. A fiscal period is a span of time and the date a
            provider reports is only its last day, so labelling by that day alone would place NVIDIA's
            fiscal year February 2023 to January 2024 in calendar 2024 even though eleven of its twelve
            months are 2023.

            Concretely, a fiscal year ending in January through May is labelled with the preceding
            calendar year, and a fiscal quarter is labelled with the calendar quarter containing the
            month before its end. Both are the same majority rule at two frequencies, so a company's
            yearly and quarterly statements stay consistent with each other: NVIDIA's fiscal 2024 is
            labelled 2023 and its four quarters are labelled 2023Q1 through 2023Q4. Companies reporting
            on calendar quarter ends (March, June, September and December) are never relabelled, and
            neither are fiscal years ending in June through December. A period ending in the first five
            days of a month, as the periods of a 52/53-week fiscal year can, counts as ending in the month
            before: Home Depot's quarter ending 3 August 2025 is 2025Q2, from FinancialModelingPrep
            and Yahoo Finance alike. Consecutive quarters always get consecutive calendar quarters, also
            when they differ in length: Kroger's quarters of 16, 12, 12 and 12 weeks end in May, August,
            November and January, and are labelled 2024Q1 through 2024Q4 (its fiscal year ending in
            January 2025 is 2024) rather than putting the November and January quarters both in the
            fourth calendar quarter. Which tickers were relabelled is reported in the log and available
            on the Toolkit as _fiscal_year_adjustments.

            The last day of each fiscal period is kept as well: daily ratios apply a period's figures
            from that day on (not from the end of its calendar label), the price-based ratios of the
            period take the close of that day, and currency translation uses the closing rate on that
            day and the average rate over the fiscal period. The dates come
            from the Period End Date in the statistics statement; when a source does not report it,
            the latest day the period can end on given its label is used, so that figures are never
            applied before the period ended.

            This convention is what makes financial statements line up with price history, since prices
            are always in calendar time. It also means the labels are not the company's own fiscal year
            numbering: what NVIDIA calls fiscal 2024 appears here as 2023.

        Point in time:

            A company files its figures weeks after a period ends, so a backtest that uses them from the
            period end knows them before the market did. With `point_in_time`=True, a period counts from the
            first day its figures were public, which takes the filing dates FinancialModelingPrep reports:

                - The Accepted Date of the SEC filing: that day, or the next day when the filing was
                  accepted at or after the 16:00 New York close.
                - Otherwise the day after the Filing Date.

            Point in time is therefore only available with FinancialModelingPrep data and real filing
            dates. A ticker whose statements have neither date is left out of the statements and of every
            ratio and model calculated from them, and the tickers left out are logged once: Yahoo Finance
            data and supplied statements report no filing dates, and for companies that do not file with
            the SEC FinancialModelingPrep reports about the period end as the filing date, which is not
            used (a filing date within a week of the period end). Of five tickers of which three have
            filing dates, the results hold those three. A ticker with filing dates for some periods only
            keeps those periods; the periods without one are left empty, as are periods filed after
            `end_date`. Prices and other data that do not come from the statements keep every ticker.

            The statements, and every ratio and model calculated from them, then hold only the periods
            that were public on `end_date`, so `end_date` acts as the "as of" date. Daily ratios (`show_daily`)
            apply each period's figures from that first day, so every day only sees what was public on
            it. The figures themselves are the ones the source reports today: a later restatement
            replaces the originally filed figures, as no source in the Toolkit keeps earlier versions.

            Analyst estimates have no history either: FinancialModelingPrep gives today's consensus for
            every fiscal year. With `point_in_time`=True they only count when `end_date` lies within the last
            7 days, and then only for the latest period: the forward ratios keep the fiscal years after
            the last one filed, and the implied cost of capital and the Frankel-Lee value only the last
            statement period, every earlier period being empty. With an earlier `end_date` the analyst
            estimates, and everything calculated from them, are empty. The monthly analyst
            recommendations (the analyst recommendations) do have a history and are point in time.

            Macroeconomic data is revised for months after it is first published. toolkit.economics gets
            `point_in_time` from the Toolkit and then gives the US series that come from FRED as they were
            first published (FRED's real-time archive, ALFRED), indexed by the day each was published;
            every other indicator and country is left out with a warning, as their publishers keep only
            their revised figures. This needs a FRED API key.

            The factor backtests (the factor analysis of the ratios and the models, and
            the factor portfolios) apply each period's figures from its filing day whether or not
            `point_in_time` is set, and a period without one from the latest common deadline for filing
            it: four months after the end of a fiscal year, three months after a quarter.

            ```python
            from financetoolkit import Toolkit

            # The statements as they were public on 15 June 2022
            toolkit = Toolkit(
                ["AAPL", "MSFT"],
                api_key="FINANCIAL_MODELING_PREP_KEY",
                start_date="2018-01-01",
                end_date="2022-06-15",
                quarterly=True,
                point_in_time=True,
            )

            toolkit.get_income_statement()
            ```

        As an example:

        ```python
        from financetoolkit import Toolkit

        # Simple example
        toolkit = Toolkit(
            tickers=["TSLA", "ASML"],
            api_key="FINANCIAL_MODELING_PREP_KEY")

        # Obtaining quarterly data
        toolkit = Toolkit(
            tickers=["AAPL", "GOOGL"],
            quarterly=True,
            api_key="FINANCIAL_MODELING_PREP_KEY")

        # Enforce a specific source
        toolkit = Toolkit(
            tickers=["ASML", "BABA"],
            quarterly=True,
            enforce_source="YahooFinance")

        # Including a start and end date
        toolkit = Toolkit(
            tickers=["MSFT", "MU"],
            start_date="2020-01-01",
            end_date="2023-01-01",
            quarterly=True,
            api_key="FINANCIAL_MODELING_PREP_KEY")

        # Storing the cache in a specific folder, or use_cached_data=False to not cache
        toolkit = Toolkit(
            tickers=["WMT", "AAPL"],
            quarterly=True,
            api_key="FINANCIAL_MODELING_PREP_KEY",
            use_cached_data="datasets")

        # Changing the benchmark and risk free rate
        toolkit = Toolkit(
            tickers="AMZN",
            benchmark_ticker="^DJI",
            risk_free_rate="30y",
            api_key="FINANCIAL_MODELING_PREP_KEY")

        # A European stock against the euro area's 10-year AAA spot rate
        toolkit = Toolkit(
            tickers="ASML.AS",
            benchmark_ticker="^STOXX50E",
            risk_free_rate="eur_10y",
            api_key="FINANCIAL_MODELING_PREP_KEY")
        ```
        """
        # A copied documentation example passes the placeholder key, treated as no key at all.
        api_key = validation_model.resolve_api_key(api_key)

        self._api_key = api_key
        self._fred_api_key = validation_model.resolve_fred_api_key(fred_api_key)
        self._risk_free_rate = risk_free_rate
        self._rounding = rounding
        self._remove_invalid_tickers = remove_invalid_tickers
        self._invalid_tickers: list = []
        self._basket = basket

        self._cache = cache_controller.resolve_cache(use_cached_data)
        self._use_cached_data = self._cache.enabled
        self._cache_location = self._cache.location

        # Published so the OECD/FRED/ECB/Fed free functions pick up this cache too.
        cache_controller.set_active_cache(self._cache)
        self._allow_stale_oecd_cache = allow_stale_oecd_cache
        # Tickers are upper-cased, so the benchmark is too, to be found among them.
        if isinstance(benchmark_ticker, str):
            benchmark_ticker = benchmark_ticker.strip().upper() or None
        self._benchmark_ticker = benchmark_ticker

        # Everything the user can get wrong is checked in one place; this raises on
        # invalid input and hands back the normalized ticker list (upper-cased, ISIN
        # codes converted, duplicates and the benchmark ticker removed).
        validated_tickers = validation_model.validate_toolkit_parameters(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            risk_free_rate=risk_free_rate,
            enforce_source=enforce_source,
            api_key=api_key,
            intraday_period=intraday_period,
            benchmark_ticker=benchmark_ticker,
            currency=currency,
        )

        # The major unit: an investor's currency is pounds, not pence.
        self._currency: str | None = (
            currencies_model.get_major_currency(currency.strip()).upper()
            if currency
            else None
        )
        # Prices passed to the Toolkit come without the currency they are listed in.
        if self._currency and not historical.empty:
            raise InvalidArgumentError(
                "The historical data passed to the Toolkit has no currency to convert from. "
                "Please convert it before passing it and leave out the currency."
            )

        self._end_date = end_date if end_date else datetime.now().strftime("%Y-%m-%d")
        # Data series with a history of their own (the returns of Ken French's data library)
        # cover all of it unless a start date is given.
        self._default_start_date = not start_date
        # The default start lies before the end date, also when only an early end is given.
        self._start_date = (
            start_date
            if start_date
            else (
                datetime.strptime(self._end_date, "%Y-%m-%d")
                - timedelta(days=90 * 5 if quarterly else 365 * 5)
            ).strftime("%Y-%m-%d")
        )
        self._quarterly = quarterly
        self._point_in_time = point_in_time
        # The tickers point_in_time left out for lack of filing dates, logged once each.
        self._point_in_time_excluded: list[str] = []

        # Data before the start date, so the first periods have what they build on: a prior
        # year for annual growth, and for quarterly data the three quarters before the first
        # one of a trailing twelve months (the default of the valuation ratios) plus the four
        # before those for the growth over a year (lag=4) of statement figures. Prices start at
        # the start date, so ratios with a price have no growth in their first period. Only the
        # periods from the start date on are returned.
        if quarterly:
            _lookback_dt = datetime.strptime(self._start_date, "%Y-%m-%d") - timedelta(
                days=92 * 8
            )
        else:
            _lookback_dt = datetime.strptime(self._start_date, "%Y-%m-%d") - timedelta(
                days=366
            )
        self._lookback_start_date = _lookback_dt.strftime("%Y-%m-%d")

        # The cache tracks each ticker and range, so these arguments are always used.

        self._tickers: list[str] = validated_tickers
        self._enforce_source: str | None = enforce_source

        if api_key:
            # Determines the plan, which drives the sleep timer and what is requested per
            # call. sleep_timer only decides on sleeping.
            # The check is no data of an answer, so it names no source.
            with without_sources():
                self._fmp_plan, invalid_api_key = _determine_subscription_plan(
                    api_key=api_key
                )

            if invalid_api_key:
                self._enforce_source = "YahooFinance"
                _report_refused_api_key()
                logger.info("Using Yahoo Finance as data source instead.")
        else:
            # Without a key there is no plan to probe, and nothing paid is requested.
            self._fmp_plan = "Free"

        self._sleep_timer = (
            sleep_timer if sleep_timer is not None else self._fmp_plan != "Free"
        )

        self._progress_bar = progress_bar

        # These also come from Yahoo Finance or a public file, so they exist without a key.
        self._profile: pd.DataFrame = pd.DataFrame()
        self._stock_grades: pd.DataFrame = pd.DataFrame()
        self._price_targets: pd.DataFrame = pd.DataFrame()
        self._price_target_history: pd.DataFrame = pd.DataFrame()
        self._analyst_recommendations: pd.DataFrame = pd.DataFrame()
        self._analyst_consensus: pd.DataFrame = pd.DataFrame()
        self._etf_holdings: pd.DataFrame = pd.DataFrame()
        self._etf_information: pd.DataFrame = pd.DataFrame()
        self._etf_sector_weightings: pd.DataFrame = pd.DataFrame()
        self._etf_largest_holdings: pd.DataFrame = pd.DataFrame()
        self._quote: pd.DataFrame = pd.DataFrame()
        self._dividend_calendar: pd.DataFrame = pd.DataFrame()
        self._stock_splits: pd.DataFrame = pd.DataFrame()
        self._market_risk_premium: pd.DataFrame = pd.DataFrame()
        # The tickers Yahoo Finance gave no answer for, per dataset, which are asked for again.
        self._unanswered_events: dict[str, list[str]] = {}

        if self._api_key or self._use_cached_data:
            # Initialize attributes to empty DataFrames
            self._rating: pd.DataFrame = pd.DataFrame()
            self._analyst_estimates: pd.DataFrame = pd.DataFrame()
            self._analyst_estimates_growth: pd.DataFrame = pd.DataFrame()
            self._earnings_calendar: pd.DataFrame = pd.DataFrame()
            self._earnings_calendar_actual_dates: bool | None = None
            self._esg_scores: pd.DataFrame = pd.DataFrame()
            self._esg_ratings: pd.DataFrame = pd.DataFrame()
            self._revenue_geographic_segmentation: pd.DataFrame = pd.DataFrame()
            self._revenue_product_segmentation: pd.DataFrame = pd.DataFrame()
            self._revenue_geographic_segmentation_growth: pd.DataFrame = pd.DataFrame()
            self._revenue_product_segmentation_growth: pd.DataFrame = pd.DataFrame()
            self._commitment_of_traders: pd.DataFrame = pd.DataFrame()
            self._executives: pd.DataFrame = pd.DataFrame()
            self._executive_compensation: pd.DataFrame = pd.DataFrame()
            self._company_notes: pd.DataFrame = pd.DataFrame()
            self._employee_count: pd.DataFrame = pd.DataFrame()
            self._shares_float: pd.DataFrame = pd.DataFrame()
            self._mergers_acquisitions: pd.DataFrame = pd.DataFrame()
            self._insider_trade_statistics: pd.DataFrame = pd.DataFrame()
            self._institutional_ownership: pd.DataFrame = pd.DataFrame()
            self._congressional_trades: pd.DataFrame = pd.DataFrame()
            self._congressional_trades_chamber: str | None = None
            self._beneficial_ownership: pd.DataFrame = pd.DataFrame()
            self._mutual_fund_holders: pd.DataFrame = pd.DataFrame()
            self._etf_holders: pd.DataFrame = pd.DataFrame()
            self._etf_country_weightings: pd.DataFrame = pd.DataFrame()
            self._earnings_call_transcripts: pd.DataFrame = pd.DataFrame()
            # Which selection the stored transcripts hold, so switching between the latest
            # transcript and the full range does not serve the other one.
            self._earnings_call_transcripts_selection: (
                tuple[bool, str | None] | None
            ) = None

            # Resolved per ticker on request, so a different list reuses what it shares.

        # The interval the Toolkit is set to, and the one of the bars it retrieved last.
        self._default_intraday_period = intraday_period or "1hour"
        self._intraday_period = intraday_period

        # Resolved per ticker and range on request, so an overlap is reused.
        self._intraday_historical_data: pd.DataFrame = pd.DataFrame()
        # The period, return column and fill_nan the intraday data was retrieved with.
        self._intraday_historical_data_params: tuple | None = None

        # Use provided historical data if available, otherwise start empty. Supplied data is
        # checked and sorted once here, as every calculation slices it by date.
        if not historical.empty:
            historical = prepare_supplied_historical_data(
                historical, self._start_date, self._end_date
            )
        self._historical = historical

        self._daily_historical_data: pd.DataFrame = (
            historical if not historical.empty else pd.DataFrame()
        )
        # None means "not fetched by us yet", so pre-supplied `historical` is never auto-invalidated below.
        self._daily_historical_data_params: tuple | None = None
        # Per period, the daily data and the settings its conversion was made with.
        self._period_historical_data_sources: dict[str, tuple] = {}
        # With a currency: the daily data as listed that the daily data was converted from (a
        # value at a date takes the rate of that date, see _get_currency_prices), the currency
        # the prices of each ticker are listed in, the daily exchange rates that convert them
        # and what every calculation on the converted data is told.
        self._listed_daily_historical_data: pd.DataFrame = pd.DataFrame()
        self._price_currencies: dict[str, str] | None = None
        # The currency per symbol found so far, shared with the Toolkits of _other_toolkit, so
        # a stress test's scenarios look each one up once and convert it alike.
        self._known_price_currencies: dict[str, str] = {}
        self._price_exchange_rates: pd.DataFrame = pd.DataFrame()
        self._currency_warnings: list[str] = []
        # The prices from PRICE_LOOKBACK_DAYS before the start date that the technical
        # indicators and daily ratios are calculated from, per period, with the settings they
        # were retrieved with.
        self._lookback_historical_data: dict[str, pd.DataFrame] = {}
        self._lookback_historical_data_params: tuple | None = None

        # Initialize other periods as empty DataFrames. They will be populated on demand.
        self._weekly_historical_data: pd.DataFrame = pd.DataFrame()
        self._monthly_historical_data: pd.DataFrame = pd.DataFrame()
        self._quarterly_historical_data: pd.DataFrame = pd.DataFrame()
        self._yearly_historical_data: pd.DataFrame = pd.DataFrame()
        self._historical_statistics: pd.DataFrame = pd.DataFrame()

        # Initialization of the Financial Statements and Normalization. Supplied statements
        # are used as given and never replaced by downloaded ones, also when the window
        # holds none of their periods.
        self._custom_statements = {
            "balance_sheet_statement": not balance.empty,
            "income_statement": not income.empty,
            "cash_flow_statement": not cash.empty,
        }

        (
            self._balance_sheet_statement,
            self._income_statement,
            self._cash_flow_statement,
            self._statistics_statement,
            self._fmp_balance_sheet_statement_generic,
            self._yf_balance_sheet_statement_generic,
            self._fmp_income_statement_generic,
            self._yf_income_statement_generic,
            self._fmp_cash_flow_statement_generic,
            self._yf_cash_flow_statement_generic,
            self._fmp_statistics_statement_generic,
            self._yf_statistics_statement_generic,
        ) = _initialize_statements_and_normalization(
            balance=balance,
            income=income,
            cash=cash,
            format_location=format_location,
            start_date=self._lookback_start_date,
            end_date=self._end_date,
            quarterly=self._quarterly,
            tickers=self._tickers,
        )

        self._balance_sheet_statement_growth: pd.DataFrame = pd.DataFrame()
        self._income_statement_growth: pd.DataFrame = pd.DataFrame()
        self._cash_flow_statement_growth: pd.DataFrame = pd.DataFrame()
        # Collected only when a ratio needs a balance sheet item the statements lack.
        self._yahoo_balance_sheet_statement: pd.DataFrame | None = None
        self._currencies: list = []
        self._statement_currencies: pd.Series = pd.Series()
        # The tickers without an exchange rate, whose statements stay as reported.
        self._unconverted_tickers: set[str] = set()
        self._fiscal_year_adjustments: dict[str, list[dict]] = {}

        # Supplied statements carry no filing dates, so point_in_time leaves their tickers out.
        self._balance_sheet_statement = self._remove_unfiled_periods(
            self._balance_sheet_statement
        )
        self._income_statement = self._remove_unfiled_periods(self._income_statement)
        self._cash_flow_statement = self._remove_unfiled_periods(
            self._cash_flow_statement
        )

        # A currency is that of everything in money, the statements included.
        self._convert_currency = bool(self._currency) or convert_currency is not False

        # Supplied statements get the Total of a basket as they are, without a currency check.
        self._balance_sheet_statement = self._add_basket_total(
            self._balance_sheet_statement
        )
        self._income_statement = self._add_basket_total(self._income_statement)
        self._cash_flow_statement = self._add_basket_total(self._cash_flow_statement)

        # Initialization of Risk Free Rate
        self._daily_risk_free_rate: pd.DataFrame = pd.DataFrame()
        self._weekly_risk_free_rate: pd.DataFrame = pd.DataFrame()
        self._monthly_risk_free_rate: pd.DataFrame = pd.DataFrame()
        self._quarterly_risk_free_rate: pd.DataFrame = pd.DataFrame()
        self._yearly_risk_free_rate: pd.DataFrame = pd.DataFrame()

        # Initialization of Treasury Variables
        self._daily_treasury_data: pd.DataFrame = pd.DataFrame()
        # The days the risk free rate was quoted on, before it is carried over the other trading days: the average rate of a period counts only these, so it does not change with the calendars of the tickers.  # noqa: E501
        self._rate_quote_days: pd.Index | None = None
        self._weekly_treasury_data: pd.DataFrame = pd.DataFrame()
        self._monthly_treasury_data: pd.DataFrame = pd.DataFrame()
        self._quarterly_treasury_data: pd.DataFrame = pd.DataFrame()
        self._yearly_treasury_data: pd.DataFrame = pd.DataFrame()

        # Initialization of the Exchange Rate Variables
        self._daily_exchange_rate_data: pd.DataFrame = pd.DataFrame()
        # The date the exchange rates were retrieved from, earlier when a statement period starts before it.
        self._exchange_rate_start_date: str = ""
        self._weekly_exchange_rate_data: pd.DataFrame = pd.DataFrame()
        self._monthly_exchange_rate_data: pd.DataFrame = pd.DataFrame()
        self._quarterly_exchange_rate_data: pd.DataFrame = pd.DataFrame()
        self._yearly_exchange_rate_data: pd.DataFrame = pd.DataFrame()

        # Initialization of the Portfolio Variables
        self._portfolio_weights: dict | None = None

        # Shared across every `toolkit.ratios` access so estimates are fetched once.
        self._analyst_estimates_cache: dict = {}
        # With point_in_time, why the analyst estimates are empty is logged once.
        self._analyst_estimates_point_in_time_logged = False

        pd.set_option("display.float_format", str)

    @property
    def ratios(self) -> "Ratios":
        """
        Give access to the Ratios module, the ratios that show the valuation, profitability, solvency, liquidity and
        efficiency of companies.

        Financial ratios relate the figures of a company's financial statements to each other and to its share price,
        so companies of different sizes and over different years can be compared. The Ratios module calculates them
        from the financial statements and prices of the Toolkit, in five categories: efficiency, liquidity,
        profitability, solvency and valuation.

        Well-known examples are the Current Ratio, Debt to Equity Ratio, Return on Assets (ROA), Return on Equity
        (ROE), Return on Invested Capital (ROIC), Return on Capital Employed (ROCE), Price to Earnings Ratio (P/E),
        Price to Book Ratio (P/B), Price to Sales Ratio (P/S), Price to Cash Flow Ratio (P/CF), Price to Free Cash
        Flow Ratio (P/FCF), Dividend Yield and Dividend Payout Ratio. Custom ratios can be defined next to them.

        More information is in the [Ratios
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/ratios).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        profitability_ratios = toolkit.ratios.collect_profitability_ratios()

        profitability_ratios.loc['AAPL']
        ```

        Which returns:

        |                                             |    2021 |    2022 |    2023 |     2024 |     2025 |
        |:--------------------------------------------|--------:|--------:|--------:|---------:|---------:|
        | Gross Margin                                |  0.4178 |  0.4331 |  0.4413 |   0.4621 |   0.4691 |
        | Operating Margin                            |  0.2978 |  0.3029 |  0.2982 |   0.3151 |   0.3197 |
        | Net Profit Margin                           |  0.2588 |  0.2531 |  0.2531 |   0.2397 |   0.2692 |
        | EBITDA Margin                               |  0.3287 |  0.331  |  0.3283 |   0.3444 |   0.3478 |
        | Free Cash Flow Margin                       |  0.2541 |  0.2826 |  0.2598 |   0.2783 |   0.2373 |
        | Interest Coverage Ratio                     | 41.1905 | 40.7496 | 29.062  |          |          |
        | Income Before Tax Profit Margin             |  0.2985 |  0.302  |  0.2967 |   0.3158 |   0.3189 |
        | Effective Tax Rate                          |  0.133  |  0.162  |  0.1472 |   0.2409 |   0.1561 |
        | Return on Assets                            |  0.2806 |  0.2836 |  0.275  |   0.2613 |   0.3093 |
        | Cash Return on Assets                       |  0.3083 |  0.3471 |  0.3134 |   0.3296 |   0.3079 |
        | Return on Equity                            |  1.4744 |  1.7546 |  1.7195 |   1.5741 |   1.7142 |
        | Return on Invested Capital                  |  0.4879 |  0.5229 |  0.528  |   0.5166 |   0.6201 |
        | Return on Capital Employed                  |  0.4831 |  0.6009 |  0.5514 |   0.6534 |   0.6872 |
        | Return on Tangible Assets                   |  0.2806 |  0.2836 |  0.275  |   0.2613 |   0.3093 |
        | Income Quality Ratio                        |  1.0988 |  1.2239 |  1.1397 |   1.2616 |   0.9953 |
        | Free Cash Flow to Operating Cash Flow Ratio |  0.8935 |  0.9123 |  0.9009 |   0.9201 |   0.8859 |
        | Cash Tax Rate                               |  0.2324 |  0.1643 |  0.1642 |   0.2114 |   0.3267 |
        | Tax Rate Divergence                         |  0.0994 |  0.0023 |  0.017  |  -0.0295 |   0.1706 |

        """
        return self._get_ratios()

    def _get_ratios(self, as_filed: bool = False) -> "Ratios":
        """
        Builds the Ratios module on the data of the Toolkit.

        Args:
            as_filed (bool, optional): Whether the daily ratios apply each period's figures from
                the day they were public (the filing day, else the period end plus the filing
                deadline), as the factor backtests need, instead of from the day the Toolkit uses
                elsewhere. Defaults to False.

        Returns:
            Ratios: The Ratios module.
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.ratios.ratios_controller import Ratios  # noqa: PLC0415
        from financetoolkit.ratios.sources import (  # noqa: PLC0415
            economics_model,
            employees_model,
        )

        # Every dataset is retrieved when a ratio first needs it, so a ratio downloads only
        # what it uses (the gross margin only the income statement).
        period = "quarterly" if self._quarterly else "yearly"

        ratios = Ratios(
            tickers=lambda: self._get_statement_tickers("Ratios")
            + (["Portfolio"] if "Portfolio" in self._tickers else []),
            historical=LazyDict(
                lambda key: self._with_basket_prices(
                    self._get_module_historical_data(period)
                    if key == "period"
                    else self._get_lookback_historical_data(key)
                )
            ),
            balance=lambda: self._get_module_statement(
                "balance_sheet_statement", "Ratios"
            ),
            income=lambda: self._get_module_statement("income_statement", "Ratios"),
            cash=lambda: self._get_module_statement("cash_flow_statement", "Ratios"),
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            api_key=self._api_key,
            sleep_timer=self._sleep_timer,
            user_subscription=self._fmp_plan,
            analyst_estimates_cache=self._analyst_estimates_cache,
            analyst_estimates_conversion=lambda estimates: self._point_in_time_analyst_estimates(
                self._convert_analyst_estimates(estimates)
            ),
            period_end_dates=lambda: (
                self._get_availability_dates(
                    self._get_module_statement("balance_sheet_statement", "Ratios"),
                    filing_deadline=True,
                )
                if as_filed
                else self._get_daily_start_dates(
                    self._get_module_statement("balance_sheet_statement", "Ratios")
                )
            ),
            as_filed_function=(
                None if as_filed else lambda: self._get_ratios(as_filed=True)
            ),
            currency_function=self._get_listing_currencies,
            gross_domestic_product_function=lambda: economics_model.get_gross_domestic_product(
                self._allow_stale_oecd_cache, self._cache, self._api_key
            ),
            consumer_price_index_function=lambda country: economics_model.get_consumer_price_index(
                country, self._allow_stale_oecd_cache, self._cache, self._api_key
            ),
            employee_count_function=lambda: employees_model.get_employee_count(
                self._collect_employee_count(),
                lambda: self._get_period_end_dates(
                    self._get_module_statement("income_statement", "Ratios")
                ),
                quarterly=self._quarterly,
            ),
            profile=self._get_statement_profile,
            yahoo_balance_function=self._get_yahoo_balance_sheet_statement,
        )

        if self._portfolio_weights:
            ratios._portfolio_weights = self._portfolio_weights

        return ratios

    @property
    def models(self) -> "Models":
        """
        Give access to the Models module, the valuation and decomposition models of companies, such as DuPont and the
        discounted cash flow.

        The Models module applies well-known financial models to the data of the Toolkit: valuation models such as the
        Discounted Cash Flow (DCF), the Gordon Growth Model and residual income, decompositions such as the DuPont
        analysis, distress and earnings quality scores such as the Altman Z-Score, the Piotroski Score and the Beneish
        M-Score, and measures of value creation such as the Economic Value Added.

        More information is in the [Models
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/models).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            quarterly=True,
            start_date='2022-12-31',
            end_date="2025-12-31",
        )

        dupont_analysis = toolkit.models.get_dupont_analysis(method="extended")

        dupont_analysis.loc['AMZN']
        ```

        Which returns:

        |                         |   2022Q4 |   2023Q1 |   2023Q2 |   2023Q3 |   2023Q4 |   2024Q1 |   2024Q2 |   2024Q3 |   2024Q4 |   2025Q1 |   2025Q2 |   2025Q3 |   2025Q4 |
        |:------------------------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
        | Interest Burden Ratio   |  -0.3467 |   0.863  |   0.9835 |   1.0891 |   1.0361 |   0.8426 |   1.0395 |   1.0358 |   1.0531 |   1.1779 |   1.0872 |   1.6127 |   1.0465 |
        | Tax Burden Ratio        |  -0.2929 |   0.7699 |   0.8936 |   0.8108 |   0.7763 |   0.8087 |   0.8841 |   0.85   |   0.8959 |   0.79   |   0.8715 |   0.7541 |   0.8108 |
        | Operating Profit Margin |   0.0183 |   0.0375 |   0.0572 |   0.0782 |   0.0777 |   0.1068 |   0.0992 |   0.1096 |   0.1129 |   0.1182 |   0.1143 |   0.0967 |   0.1171 |
        | Asset Turnover          |          |   0.2748 |   0.2853 |   0.2967 |   0.335  |   0.2707 |   0.2726 |   0.2789 |   0.3105 |   0.2455 |   0.2531 |   0.2555 |   0.2761 |
        | Equity Multiplier       |          |   3.0843 |   2.9152 |   2.7433 |   2.6367 |   2.5298 |   2.3963 |   2.2991 |   2.2188 |   2.1427 |   2.0721 |   2.0047 |   1.9802 |
        | Return on Equity        |          |   0.0211 |   0.0418 |   0.0562 |   0.0552 |   0.0498 |   0.0595 |   0.0619 |   0.0734 |   0.0579 |   0.0568 |   0.0602 |   0.0543 |
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.models.models_controller import Models  # noqa: PLC0415
        from financetoolkit.models.sources import (  # noqa: PLC0415
            market_model,
            peers_model,
        )

        # Every dataset is retrieved when a model first needs it.

        return Models(
            tickers=lambda: self._get_statement_tickers("Models"),
            historical_data=LazyDict(
                lambda key: self._with_basket_prices(
                    self._get_lookback_historical_data("daily")
                    if key == "lookback"
                    else self._get_module_historical_data(key)
                )
            ),
            risk_free_rate_data=LazyDict(self._get_module_risk_free_rate),
            balance=lambda: self._get_module_statement(
                "balance_sheet_statement", "Models"
            ),
            income=lambda: self._get_module_statement("income_statement", "Models"),
            cash=lambda: self._get_module_statement("cash_flow_statement", "Models"),
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            peer_function=lambda peers: peers_model.compare_with_peers(
                peers,
                tickers=self._get_statement_tickers("Models"),
                api_key=self._api_key,
                user_subscription=self._fmp_plan,
                end_date=self._end_date,
                quarterly=self._quarterly,
                point_in_time=self._point_in_time,
                convert_currency=self._convert_currency,
                cache=self._cache,
                enforce_source=self._enforce_source,
                sleep_timer=self._sleep_timer,
            ),
            country_risk_premiums=self._get_country_risk_premiums,
            statement_currencies=lambda: self._get_statement_currencies(
                self._get_statement_tickers("Models")
            ),
            risk_free_rate_currency=(
                "EUR"
                if self._risk_free_rate in validation_model.EURO_RISK_FREE_RATES
                else "USD"
            ),
            period_end_dates=lambda: self._get_daily_start_dates(
                self._get_module_statement("balance_sheet_statement", "Models")
            ),
            filing_dates=lambda: self._get_availability_dates(
                self._get_module_statement("balance_sheet_statement", "Models"),
                filing_deadline=True,
            ),
            sp500_function=lambda start, end: market_model.get_sp500_data(
                start, end, self._other_toolkit, self._api_key, self._fmp_plan
            ),
            # The same fetch and cache as the forward ratios, so the estimates are retrieved once; the lambda keeps the Ratios module from being built until a model asks for them.
            analyst_estimates=lambda: self.ratios._get_or_fetch_analyst_estimates(),  # noqa: PLW0108, SLF001
            profile=self._get_statement_profile,
            corporate_bond_yield_function=lambda start, end: market_model.get_corporate_bond_yield(
                start, end, self._fred_api_key
            ),
        )

    @property
    def options(self) -> "Options":
        """
        Give access to the Options module, the option prices and Greeks of the tickers.

        The Options module values options on the tickers from real market data. It prices them with the Black-Scholes
        model, the Binomial model, Monte Carlo simulation and models such as Heston-Nandi and CEV, values exotic
        options such as barrier, Asian and lookback options, and calculates the first-order, second-order and
        third-order Greeks such as Delta, Gamma, Theta, Vega, Rho, Charm, Vanna, Vomma, Veta, Speed and Zomma.

        The Greeks show how sensitive an option is to changes in the underlying asset price, the volatility, the years
        to maturity, the dividend yield and the interest rate, and how those sensitivities change in turn. Next to
        that, the module reads the market's option chains for implied volatility, its skew and surface, the put-call
        ratio and the risk-neutral density.

        More information is in the [Options
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/options).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "MU"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        all_greeks = toolkit.options.collect_all_greeks(start_date='2024-01-03')

        all_greeks.loc['TSLA', '2024-01-04']
        ```

        Which returns:

        |   Strike Price |   Delta |   Dual Delta |   Vega |   Theta |    Rho |   Epsilon |   Lambda |   Gamma |   Dual Gamma |   Vanna |    Charm |   Vomma |    Vera |    Veta |     PD |   Speed |   Zomma |   Color |   Ultima |
        |---------------:|--------:|-------------:|-------:|--------:|-------:|----------:|---------:|--------:|-------------:|--------:|---------:|--------:|--------:|--------:|-------:|--------:|--------:|--------:|---------:|
        |            180 |  1      |      -0.9999 | 0      | -0.0191 | 0.4931 |   -0.6533 |   4.0782 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            185 |  1      |      -0.9999 | 0      | -0.0196 | 0.5068 |   -0.6533 |   4.4595 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            190 |  1      |      -0.9999 | 0      | -0.0202 | 0.5205 |   -0.6533 |   4.9195 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            195 |  1      |      -0.9999 | 0      | -0.0207 | 0.5342 |   -0.6533 |   5.4853 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            200 |  1      |      -0.9999 | 0      | -0.0212 | 0.5479 |   -0.6533 |   6.1981 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0.0001 |
        |            205 |  1      |      -0.9999 | 0      | -0.0217 | 0.5616 |   -0.6533 |   7.1239 |  0      |       0      | -0      |   0.0002 |  0.0001 | -0      | -0      | 0      | -0      |  0      | -0.0002 |   0.0071 |
        |            210 |  1      |      -0.9999 | 0      | -0.0223 | 0.5753 |   -0.6533 |   8.3748 |  0      |       0      | -0.0001 |   0.0124 |  0.0071 | -0.0001 | -0      | 0      | -0      |  0.0001 | -0.0079 |   0.2261 |
        |            215 |  0.9999 |      -0.9998 | 0.0001 | -0.0243 | 0.5889 |   -0.6532 |  10.1573 |  0.0001 |       0.0001 | -0.0031 |   0.3048 |  0.1423 | -0.002  | -0.0004 | 0.0001 | -0      |  0.0016 | -0.1539 |   2.7483 |
        |            220 |  0.9979 |      -0.9976 | 0.0008 | -0.0454 | 0.6013 |   -0.6519 |  12.8781 |  0.001  |       0.0011 | -0.0345 |   3.3891 |  1.2332 | -0.0227 | -0.0037 | 0.0011 | -0.0004 |  0.0129 | -1.2633 |  11.7212 |
        |            225 |  0.9808 |      -0.9794 | 0.0058 | -0.1808 | 0.6037 |   -0.6408 |  17.297  |  0.0069 |       0.0078 | -0.1766 |  17.3444 |  4.5655 | -0.117  | -0.0152 | 0.0078 | -0.0022 |  0.0414 | -4.0652 |  10.4124 |
        |            230 |  0.9022 |      -0.8971 | 0.0216 | -0.604  | 0.5653 |   -0.5894 |  24.4765 |  0.0256 |       0.0275 | -0.4047 |  39.6576 |  6.5361 | -0.2703 | -0.0283 | 0.0275 | -0.005  |  0.0303 | -2.9369 | -16.4877 |
        |            235 |  0.7031 |      -0.6932 | 0.0432 | -1.1838 | 0.4463 |   -0.4593 |  35.2268 |  0.0513 |       0.0528 | -0.3236 |  31.4245 |  2.1541 | -0.2232 | -0.0273 | 0.0528 | -0.0043 | -0.0694 |  6.8815 | -10.901  |
        |            240 |  0.4163 |      -0.4053 | 0.0487 | -1.3254 | 0.2665 |   -0.272  |  49.5371 |  0.0579 |       0.0571 |  0.173  | -17.5904 |  0.4562 |  0.0997 | -0.0256 | 0.0571 |  0.0016 | -0.1017 | 10.0098 |  -2.5045 |
        |            245 |  0.1735 |      -0.1663 | 0.032  | -0.8684 | 0.1116 |   -0.1133 |  66.7011 |  0.038  |       0.036  |  0.4598 | -45.6744 |  5.3973 |  0.2916 | -0.0307 | 0.036  |  0.0051 | -0.0062 |  0.5668 | -20.8797 |
        |            250 |  0.049  |      -0.0461 | 0.0127 | -0.343  | 0.0316 |   -0.032  |  85.8277 |  0.015  |       0.0137 |  0.316  | -31.292  |  6.5283 |  0.203  | -0.024  | 0.0137 |  0.0036 |  0.0497 | -4.9373 |  -2.5872 |
        |            255 |  0.0092 |      -0.0086 | 0.0031 | -0.0841 | 0.006  |   -0.006  | 106.169  |  0.0037 |       0.0032 |  0.1099 | -10.8635 |  3.2297 |  0.0709 | -0.0103 | 0.0032 |  0.0013 |  0.0315 | -3.1218 |  15.635  |
        |            260 |  0.0012 |      -0.0011 | 0.0005 | -0.0132 | 0.0008 |   -0.0008 | 127.197  |  0.0006 |       0.0005 |  0.0222 |  -2.1908 |  0.8418 |  0.0143 | -0.0025 | 0.0005 |  0.0003 |  0.0089 | -0.8831 |   9.8831 |
        |            265 |  0.0001 |      -0.0001 | 0      | -0.0014 | 0.0001 |   -0.0001 | 148.561  |  0.0001 |       0      |  0.0028 |  -0.2741 |  0.1287 |  0.0018 | -0.0004 | 0      |  0      |  0.0014 | -0.1402 |   2.6    |
        |            270 |  0      |      -0      | 0      | -0.0001 | 0      |   -0      | 170.037  |  0      |       0      |  0.0002 |  -0.0222 |  0.0123 |  0.0001 | -0      | 0      |  0      |  0.0001 | -0.0137 |   0.3703 |
        |            275 |  0      |      -0      | 0      | -0      | 0      |   -0      | 191.483  |  0      |       0      |  0      |  -0.0012 |  0.0008 |  0      | -0      | 0      |  0      |  0      | -0.0009 |   0.0317 |
        |            280 |  0      |      -0      | 0      | -0      | 0      |   -0      | 212.807  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0.0017 |
        |            285 |  0      |      -0      | 0      | -0      | 0      |   -0      | 233.949  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0.0001 |
        |            290 |  0      |      -0      | 0      | -0      | 0      |   -0      | 254.872  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0      |
        |            295 |  0      |      -0      | 0      | -0      | 0      |   -0      | 275.552  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0      |
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.options.options_controller import Options  # noqa: PLC0415
        from financetoolkit.options.sources.earnings_model import (  # noqa: PLC0415
            get_next_earnings_dates,
        )

        # The prices and the risk free rate are retrieved when a calculation first needs them.

        return Options(
            tickers=self._tickers,
            daily_historical=lambda: self._get_listed_historical_data("daily"),
            annual_historical=lambda: self._get_listed_historical_data("yearly"),
            risk_free_rate=lambda: self._get_module_risk_free_rate("daily"),
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            earnings_function=lambda: get_next_earnings_dates(
                self._tickers, self._api_key, self._fmp_plan
            ),
        )

    @property
    def technicals(self) -> "Technicals":
        """
        Give access to the Technicals module, the technical indicators of the tickers' prices.

        Technical indicators are calculated from prices and volumes to describe trends, momentum, volatility and the
        breadth of the market. The Technicals module groups them into breadth, momentum, overlap, volatility, cycle
        and pattern indicators, with tools for seasonality and labeling next to them. Well-known examples are the
        Average Directional Index (ADX), the Accumulation/Distribution Line (ADL), the Average True Range (ATR), the
        Bollinger Bands (BBANDS), the Commodity Channel Index (CCI), the Chaikin Oscillator (CHO), the Chaikin Money
        Flow (CMF), the Double Exponential Moving Average (DEMA), the Exponential Moving Average (EMA) and the Moving
        Average Convergence Divergence (MACD).

        Each indicator is calculated from the prices of the Toolkit, from a year of prices before the start date
        onwards, so that averages smoothed over a window (RSI, ATR, ADX, MACD and moving averages) have their full
        history on the start date and an indicator's value on a day doesn't depend on the start date. Running totals
        (On-Balance Volume, Accumulation/Distribution Line, Negative and Positive Volume Index and the market breadth
        totals) start at the start date.

        More information is in the [Technicals
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/technicals).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        average_directional_index = toolkit.technicals.get_average_directional_index()
        ```

        Which returns:

        | Date       |    AAPL |    TSLA |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | 22.018  | 24.0777 |     14.0995 |
        | 2025-12-26 | 20.9256 | 24.3229 |     14.8314 |
        | 2025-12-29 | 20.0592 | 23.2159 |     14.7624 |
        | 2025-12-30 | 19.276  | 21.7824 |     14.6983 |
        | 2025-12-31 | 18.7175 | 20.3475 |     13.7116 |

        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.technicals.technicals_controller import (  # noqa: PLC0415
            Technicals,
        )

        # The prices of a period are retrieved when an indicator first asks for that period.
        technicals = Technicals(
            tickers=lambda: self._get_historical_tickers(include_benchmark=True),
            historical_data=LazyDict(self._get_lookback_historical_data),
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            profile=self._get_statement_profile,
        )

        if self._portfolio_weights:
            technicals._portfolio_weights = self._portfolio_weights

        return technicals

    @property
    def performance(self) -> "Performance":
        """
        Give access to the Performance module, the risk-adjusted returns of the tickers against a benchmark.

        Performance measures relate the return of an investment to the risk taken for it, often against a benchmark,
        which raw returns alone don't show. The Performance module calculates them for the tickers of the Toolkit:
        Beta, the Sharpe Ratio, the Sortino Ratio, the Capital Asset Pricing Model (CAPM), Alpha, the Treynor Ratio
        and factor models such as those of Fama and French. It is closely related to the Risk module, which measures
        the risk itself, such as the Value at Risk (VaR) and the Maximum Drawdown.

        More information is in the [Performance
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/performance).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_capital_asset_pricing_model(period='quarterly')
        ```

        Which returns:

        | Date   |    AAPL |    TSLA |
        |:-------|--------:|--------:|
        | 2021Q2 |  0.1154 |  0.1364 |
        | 2021Q3 |  0.0066 |  0.0052 |
        | 2021Q4 |  0.1214 |  0.1869 |
        | 2022Q1 | -0.0575 | -0.1007 |
        | 2022Q2 | -0.2134 | -0.332  |
        | 2022Q3 | -0.0594 | -0.0818 |
        | 2022Q4 |  0.106  |  0.0998 |
        | 2023Q1 |  0.083  |  0.1515 |
        | 2023Q2 |  0.1032 |  0.1762 |
        | 2023Q3 | -0.0414 | -0.1013 |
        | 2023Q4 |  0.1021 |  0.2457 |
        | 2024Q1 |  0.1038 |  0.1407 |
        | 2024Q2 |  0.0524 |  0.0588 |
        | 2024Q3 |  0.0571 |  0.1518 |
        | 2024Q4 |  0.0215 |  0.0531 |
        | 2025Q1 | -0.0386 | -0.1508 |
        | 2025Q2 |  0.1473 |  0.2035 |
        | 2025Q3 |  0.1029 |  0.1764 |
        | 2025Q4 |  0.0236 |  0.0498 |
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.performance.performance_controller import (  # noqa: PLC0415
            Performance,
        )

        # The prices and risk free rate of a period are retrieved when a metric first asks
        # for that period.
        performance = Performance(
            tickers=lambda: self._get_historical_tickers(include_benchmark=False),
            historical_data=LazyDict(self._get_module_historical_data),
            risk_free_rate_data=LazyDict(
                lambda period: self._get_module_risk_free_rate(period)["Adj Close"]
            ),
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            intraday_period=self._intraday_period,
            progress_bar=self._progress_bar,
            returns_function=self._other_returns,
            market_cap_function=lambda: self.ratios.get_market_cap(show_daily=True),
            profile=self._get_statement_profile,
            currency_returns_function=(
                self._get_currency_returns if self._currency else None
            ),
            default_start_date=self._default_start_date,
        )

        if self._portfolio_weights:
            performance._portfolio_weights = self._portfolio_weights

        return performance

    @property
    def risk(self) -> "Risk":
        """
        Give access to the Risk module, the measures of the downside and volatility of the tickers' returns.

        Risk measures describe how much and how badly an investment can lose, which is not easily seen from its
        prices. The Risk module calculates them for the tickers of the Toolkit: the Value at Risk (VaR), the
        Conditional Value at Risk (CVaR), drawdowns, EWMA and GARCH volatility models and similar measures. It also
        holds cross-asset systemic risk and liquidity measures (CoVaR, Marginal Expected Shortfall, SRISK, Tail
        Dependence, Amihud Illiquidity, Roll Spread).

        The Risk module is closely related to the Performance module, which relates returns to risk with measures such
        as the Sharpe Ratio and Sortino Ratio. The time-series diagnostic and econometric tests (unit root tests,
        cointegration, Granger causality, ARCH-LM, Jarque-Bera and similar tests) are in the Econometrics module.

        More information is in the [Risk
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/risk).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_value_at_risk(period='yearly')
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | AAPL      | -0.2108 |
        | TSLA      | -0.5357 |
        | Benchmark | -0.1279 |
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.risk.risk_controller import Risk  # noqa: PLC0415
        from financetoolkit.risk.sources.statements_model import (  # noqa: PLC0415
            get_capital_shortfall_data,
        )

        # The prices and risk free rate of a period are retrieved when a metric first asks
        # for that period.
        risk = Risk(
            tickers=lambda: self._get_historical_tickers(include_benchmark=True),
            historical_data=LazyDict(self._get_module_historical_data),
            risk_free_rate_data=LazyDict(
                lambda period: self._get_module_risk_free_rate(period)["Adj Close"]
            ),
            intraday_period=self._intraday_period,
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
            profile=self._get_statement_profile,
        )

        # The Share Turnover divides the Volume by the share count of the statements, which
        # are retrieved when it is first calculated, as are the days the counts apply from.
        def shares_outstanding() -> tuple[pd.DataFrame, pd.DataFrame]:
            income_statement = self._get_module_statement("income_statement", "Ratios")

            return (
                income_statement.loc[:, "Weighted Average Shares", :],
                self._get_daily_start_dates(income_statement),
            )

        risk._shares_outstanding_function = shares_outstanding

        # SRISK takes the debt from the balance sheet and the market cap from the diluted
        # share count. The arguments are evaluated in order: the statements are retrieved
        # first, which sets the statistics statement and currencies read after them.
        risk._capital_shortfall_function = lambda: get_capital_shortfall_data(
            balance_sheet=self._get_module_statement(
                "balance_sheet_statement", "Ratios"
            ),
            income_statement=self._get_module_statement("income_statement", "Ratios"),
            start_dates=self._get_daily_start_dates,
            statistics_statement=self._statistics_statement,
            listing_currencies=self._get_listing_currencies,
            converted=self._convert_currency and not self._statement_currencies.empty,
        )

        # A market or system ticker of the systemic risk measures is named as it trades: the
        # benchmark is its "Benchmark" column and another ticker is retrieved for the same dates.
        risk._benchmark_name = self._benchmark_ticker
        risk._other_returns_function = self._other_returns

        if self._portfolio_weights:
            risk._portfolio_weights = self._portfolio_weights

        return risk

    @property
    def econometrics(self) -> "Econometrics":
        """
        Give access to the Econometrics module, the regressions and statistical tests of the tickers' returns.

        Econometrics applies statistical methods to economic and financial data to estimate relationships and test
        them. The Econometrics module runs the prices and returns of the Toolkit through least squares and test
        statistics of its own and the estimators of statsmodels and linearmodels: regression
        (OLS/WLS/GLS/Logit/Probit/Quantile), panel data (Fixed/Random Effects, Hausman), causal inference (IV-2SLS,
        Difference-in-Differences, Regression Discontinuity, Propensity Score Matching), specification and hypothesis
        tests (Breusch-Pagan, White, Durbin-Watson, VIF, RESET, Chow, t/F/LR/Wald tests), stationarity (Augmented
        Dickey-Fuller, KPSS, Phillips-Perron, Zivot-Andrews unit root tests), long-run equilibrium relationships
        (Engle-Granger and Johansen cointegration), predictive lead-lag relationships (Granger causality), model and
        residual diagnostics (ARCH-LM, Jarque-Bera, Ljung-Box, Variance Ratio, CUSUM), forecast comparison
        (Diebold-Mariano) and time series forecasting (ARIMA, VAR, VECM).

        It is closely related to the Risk module, which holds the risk measures (VaR, CVaR, GARCH) that these tests
        often inform the choice of.

        The module works without further installs. The methods built on statsmodels or linearmodels need the optional
        extra, `pip install financetoolkit[econometrics]`, and say so in their docstrings.

        More information is in the [Econometrics
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/econometrics).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_unit_root_test(period='yearly')
        ```
        """
        from financetoolkit.econometrics.econometrics_controller import (  # noqa: PLC0415
            Econometrics,
        )

        # The prices of a period are retrieved when a method first asks for that period.
        econometrics = Econometrics(
            tickers=lambda: self._get_historical_tickers(include_benchmark=True),
            historical_data=LazyDict(self._get_module_historical_data),
            intraday_period=self._intraday_period,
            quarterly=self._quarterly,
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
        )

        if self._portfolio_weights:
            econometrics._portfolio_weights = self._portfolio_weights

        return econometrics

    def _other_toolkit(
        self,
        tickers: list[str],
        start: str,
        end: str,
        currency: str | None = None,
        quarterly: bool = False,
    ) -> "Toolkit":
        """
        A Toolkit of other tickers (sector funds, a fund's holdings, earlier crises) that
        shares this one's key, cache and source. It is unrounded, as its results are used in
        calculations that are rounded once at the end. With a currency, its prices are in
        that currency, and with quarterly its financial statements are quarterly.
        """
        toolkit = Toolkit(
            tickers=tickers,
            api_key=self._api_key,
            start_date=start,
            end_date=end,
            use_cached_data=self._cache,
            enforce_source=self._enforce_source,
            benchmark_ticker=None,
            progress_bar=False,
            rounding=None,
            currency=currency,
            quarterly=quarterly,
        )
        toolkit._known_price_currencies = self._known_price_currencies  # noqa: SLF001

        return toolkit

    def _other_returns(self, tickers: list[str], period: str) -> pd.DataFrame:
        """
        The returns of other tickers (style indices, say) over this Toolkit's dates, a column
        per ticker, in the currency of the Toolkit when it has one.
        """
        returns = self._other_toolkit(
            tickers, self._start_date, self._end_date, self._currency
        ).get_historical_data(period=period)["Return"]

        # One ticker comes back as a Series.
        return (
            returns.to_frame(tickers[0]) if isinstance(returns, pd.Series) else returns
        )

    @property
    def etf(self) -> "ETF":
        """
        Give access to the ETF module, the analysis of the funds of the Toolkit.

        Exchange traded funds and other funds hold a basket of assets, so analyzing one means looking through to what
        it holds and how well it does its job. The ETF module covers the Toolkit's funds: their holdings, sector and
        country weightings, profile and premium or discount to NAV, how closely they track the Benchmark, how
        concentrated and how much alike they are, what their holdings are valued at and how liquid they are.

        More information is in the [ETF documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/etf).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["VOO", "QQQ", "AGG"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_profile()
        ```
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.etf.etf_controller import ETF  # noqa: PLC0415
        from financetoolkit.etf.sources import holdings_model  # noqa: PLC0415

        if not self._start_date:
            self._start_date = (datetime.today() - timedelta(days=365 * 10)).strftime(
                "%Y-%m-%d"
            )
        if not self._end_date:
            self._end_date = datetime.today().strftime("%Y-%m-%d")

        def historical() -> pd.DataFrame:
            # Only the analyses of prices need them, not the holdings and weightings.
            self.get_historical_data(period="daily")
            return self._daily_historical_data

        return ETF(
            tickers=self._tickers,
            historical_function=historical,
            fund_data_function=self._collect_fund_data,
            ratios_function=lambda tickers: _get_ratios_ttm(
                tickers, api_key=self._api_key, user_subscription=self._fmp_plan
            )[0],
            start_date=self._start_date,
            end_date=self._end_date,
            rounding=self._rounding,
            currency_function=lambda: self._get_listing_currencies(as_listed=True),
            prices_function=lambda tickers, start, end: holdings_model.get_prices(
                tickers, start, end, self._other_toolkit
            ),
            sector_function=lambda tickers: holdings_model.get_sectors(
                tickers, self._start_date, self._end_date, self._other_toolkit
            ),
            holding_currency_function=lambda tickers: self._other_toolkit(
                tickers, self._start_date, self._end_date
            )._get_listing_currencies(),
            benchmark_ticker=self._benchmark_ticker,
            currency=self._currency,
        )

    @property
    def portfolio(self) -> "PortfolioConstruction":
        """
        Give access to the Portfolio Construction module, the optimal weights and analysis of portfolios of the
        tickers.

        Portfolio construction decides how much of each asset to hold. The Portfolio Construction module builds and
        examines portfolios from the assets of the Toolkit: optimal weights (minimum variance, maximum Sharpe ratio,
        mean-variance, risk parity, Hierarchical Risk Parity, inverse volatility, minimum CVaR, Black-Litterman,
        maximum diversification, minimum tracking error and growth optimal), the efficient frontier, risk
        contributions, historical stress tests, look-through exposure of funds and a Brinson-Fachler attribution
        against the benchmark.

        When the Toolkit comes from a Portfolio (`Portfolio.toolkit`), the methods that take weights use the
        Portfolio's latest weights by default. The value and returns of a portfolio you hold, from its transactions,
        holdings or weights over time, come from the `Portfolio` class instead.

        More information is in the [Portfolio Optimization
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/portfolio-optimization).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_risk_parity_weights()
        ```
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.portfolio.construction.construction_controller import (  # noqa: PLC0415
            PortfolioConstruction,
        )
        from financetoolkit.portfolio.sources import funds_model  # noqa: PLC0415

        # The prices and the risk free rate of a period are retrieved when a calculation
        # first needs them.
        historical_data = LazyDict(self._get_module_historical_data)
        risk_free_rate_data = LazyDict(
            lambda period: self._get_module_risk_free_rate(period)["Adj Close"]
        )

        portfolio = PortfolioConstruction(
            tickers=self._tickers,
            historical_data=historical_data,
            risk_free_rate_data=risk_free_rate_data,
            benchmark_name=self._benchmark_ticker,
            portfolio_weights=self._portfolio_weights,
            price_function=lambda tickers, start, end: funds_model.get_prices(
                tickers, start, end, self._other_toolkit, self._currency
            ),
            profile_function=self._get_profile_with_fund_marks,
            market_cap_function=self._get_market_caps,
            fund_function=lambda kind, tickers: funds_model.get_fund_weights(
                kind,
                tickers,
                api_key=self._api_key,
                own_tickers=self._tickers,
                own_fund_data=self._collect_fund_data,
                start=self._start_date,
                end=self._end_date,
                other_toolkit=self._other_toolkit,
            ),
            # Prices passed to the Toolkit come without the currency they are listed in.
            currency_function=(
                self._get_listing_currencies if self._historical.empty else None
            ),
            rounding=self._rounding,
            start_date=self._start_date,
            end_date=self._end_date,
        )
        if self._currency:
            portfolio._valuation_function = self._get_currency_prices

        return portfolio

    @property
    def fixedincome(self) -> "FixedIncome":
        """
        Give access to the Fixed Income module, the bond prices, yields and rates.

        Fixed income covers bonds, loans and the interest rates they are priced from. The Fixed Income module
        calculates bond measures such as the Effective Yield, the Macaulay Duration, the Modified Duration, the
        Convexity and the Yield to Maturity, builds and fits yield curves, and values derivatives such as swaptions
        with models such as Black and Bachelier. It also collects market data from central banks, governments and
        index providers: central bank rates, government bond yields and yield curves, swap and inflation rates, and
        the ICE BofA indices such as the ICE BofA US High Yield Index, the ICE BofA US Corporate Index and the ICE
        BofA US Treasury Index.

        The module is also available on its own, with `from financetoolkit import FixedIncome`, without the rest of
        the Toolkit.

        More information is in the [Fixed Income
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/fixedincome).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(
            start_date='2024-01-01',
            end_date='2024-01-15',
            fred_api_key='FRED_API_KEY',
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
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.fixedincome.fixedincome_controller import (  # noqa: PLC0415
            FixedIncome,
        )

        return FixedIncome(
            start_date=self._start_date,
            end_date=self._end_date,
            quarterly=self._quarterly,
            rounding=self._rounding,
            fred_api_key=self._fred_api_key,
            api_key=self._api_key,
            cache=self._cache,
        )

    @property
    def economics(self) -> "Economics":
        """
        Give access to the Economics module, the macroeconomic data of countries.

        Macroeconomic data describes the economy of a country as a whole: its output, prices, jobs, trade, government
        finances and financial conditions. The Economics module collects this data from the statistical offices,
        central banks and international organizations that publish it, such as the OECD, the IMF, the World Bank, the
        BIS, Eurostat and FRED. It covers series such as the Consumer Price Index (CPI), the Producer Price Index
        (PPI), the Unemployment Rate, the GDP Growth Rate, the Long and Short Term Interest Rate and the Consumer
        Confidence Index.

        The module is also available on its own, with `from financetoolkit import Economics`, without the rest of the
        Toolkit.

        A Toolkit created with `point_in_time`=True gives an Economics module with `point_in_time`=True: the US series
        from FRED as first published, indexed by the day they were published, and the other methods left out (see the
        Economics class).

        More information is in the [Economics
        documentation](https://www.jeroenbouma.com/projects/financetoolkit/docs/economics).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AMZN", "ASML"], start_date="2021-01-01", end_date="2025-12-31")

        cpi = toolkit.economics.get_consumer_price_index(period='yearly')

        cpi.loc['2015':, ['United States', 'Netherlands', 'Japan']]
        ```

        Which returns:

        |      |   United States |   Netherlands |   Japan |
        |:-----|----------------:|--------------:|--------:|
        | 2021 |         114.325 |       110.389 | 101.567 |
        | 2022 |         123.474 |       121.426 | 104.112 |
        | 2023 |         128.557 |       126.092 | 107.503 |
        | 2024 |         132.349 |       130.311 | 110.457 |
        | 2025 |         135.831 |       134.486 | 113.98  |
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.economics.economics_controller import (  # noqa: PLC0415
            Economics,
        )

        return Economics(
            start_date=self._start_date,
            end_date=self._end_date,
            quarterly=self._quarterly,
            rounding=self._rounding,
            fred_api_key=self._fred_api_key,
            allow_stale_oecd_cache=self._allow_stale_oecd_cache,
            cache=self._cache,
            api_key=self._api_key,
            point_in_time=self._point_in_time,
        )

    def _get_statement_currencies(self, tickers: list[str]) -> pd.Series:
        """
        Returns the currency the financial statements of each ticker are in: the currency of
        the historical data when the statements are converted to it, otherwise (as without an
        exchange rate) the latest currency each ticker reported in.

        Args:
            tickers (list[str]): The tickers.

        Returns:
            pd.Series: The currency per ticker, empty when it is unknown.
        """
        if self._convert_currency and not self._statement_currencies.empty:
            currencies = self._get_listing_currencies().reindex(tickers)
            unconverted = [t for t in tickers if t in self._unconverted_tickers]
            currencies[unconverted] = self._statement_currencies[unconverted].str[:3]
            return currencies
        if not self._statistics_statement.empty:
            reported = self._statistics_statement.xs(
                "Reported Currency", axis=0, level=1
            ).reindex(tickers)
            return reported.T.ffill().iloc[-1]
        return pd.Series(dtype=object)

    def _add_basket_total(self, statement: pd.DataFrame) -> pd.DataFrame:
        """
        Adds the "Total" of the tickers to a financial statement when the Toolkit analyses them
        as a basket, see `helpers.add_basket_total`.

        The figures are summed in the currency they are in: the currency of the historical data
        when the statements are converted to it, otherwise the reported currency. When the tickers
        are in different currencies, no Total is added.

        Args:
            statement (pd.DataFrame): The financial statement of the tickers.

        Returns:
            pd.DataFrame: The financial statement, with the Total when the Toolkit has basket=True.
        """
        if not self._basket or statement.empty:
            return statement

        # The basket is made of the tickers requested, not of the tickers that have statements:
        # a ticker without any is named as left out of the Total rather than quietly missing.
        tickers = [
            ticker for ticker in self._tickers if ticker not in ("Portfolio", "Total")
        ]
        if len(tickers) < 2:  # noqa: PLR2004
            logger.warning(
                "A basket adds up two or more tickers, so no Total is added for %s.",
                ", ".join(tickers),
            )
            return statement

        currencies = self._get_statement_currencies(tickers)

        if len(set(currencies.dropna())) > 1:
            listed = ", ".join(
                f"{ticker} ({currency})" for ticker, currency in currencies.items()
            )
            logger.warning(
                "The figures of a basket are summed in one currency, but the tickers are in "
                "different currencies: %s. No Total is added. convert_currency=True (the "
                "default) converts the statements to the currency of the historical data where "
                "there is an exchange rate, and currency='USD' everything to one currency.",
                listed,
            )
            return statement

        return add_basket_total(
            statement,
            tickers,
            not_summed=[
                "EPS",
                "EPS Diluted",
                "Weighted Average Shares",
                "Weighted Average Shares Diluted",
                "Share Issued",
                "Ordinary Shares Number",
                "Treasury Shares Number",
                "Tax Rate for Calcs",
            ],
        )

    def _with_basket_prices(self, historical_data: pd.DataFrame) -> pd.DataFrame:
        """
        Adds the Total of a basket to the historical data without prices, for the Ratios and
        Models modules, which calculate the Total like a ticker. A basket has no share price,
        so its per-share ratios and the models that value a share are NaN, while the ratios
        built on the market cap use the summed market cap of the tickers.

        Args:
            historical_data (pd.DataFrame): The historical data, with the columns and the
                tickers as its column levels.

        Returns:
            pd.DataFrame: The historical data, with an empty Total for a basket.
        """
        if (
            not self._basket
            or historical_data.empty
            or "Total" in historical_data.columns.get_level_values(1)
        ):
            return historical_data

        return historical_data.reindex(
            columns=pd.MultiIndex.from_product(
                [
                    historical_data.columns.get_level_values(0).unique(),
                    [*historical_data.columns.get_level_values(1).unique(), "Total"],
                ]
            )
        )

    def _get_listing_currencies(self, as_listed: bool = False) -> pd.Series:
        """
        Returns the currency the prices of each ticker are in: the currency it is listed in,
        or the currency of the Toolkit when it has one, as its prices are converted to it.

        Args:
            as_listed (bool, optional): Whether to return the currency each ticker is listed
                in, also with a currency. Defaults to False.

        Returns:
            pd.Series: The currency per ticker, empty when it is unknown.
        """
        # The currency is a detail of the lookup, not data of the answer, so the answer
        # names only the source of its own data.
        with without_sources():
            statistics = self.get_historical_statistics()
        if isinstance(statistics, pd.Series):
            currencies = pd.Series({self._tickers[0]: statistics.get("Currency")})
        elif statistics.empty or "Currency" not in statistics.index:
            currencies = pd.Series(dtype=object)
        else:
            currencies = statistics.loc["Currency"]

        if self._currency and not as_listed:
            return pd.Series(self._currency, index=currencies.index, dtype=object)

        return currencies

    def get_profile(self, show_columns: str | list[str] | None = None):
        """
        Get the profile of every ticker: what the company is, where it is listed and how large it is.

        A company profile sums up what a company is, where it is listed and how large it is, as Financial Modeling
        Prep publishes it. It holds key figures such as the beta, market capitalization, currency, ISIN, industry and
        IPO date, which together give an overall understanding of the company.

        The profile is a snapshot of today, so its beta, market capitalization and industry describe the company now,
        not on the Toolkit's end date. A beta above one means the price has moved more than the market on average, and
        below one less. The price, market capitalization and DCF value are converted at today's exchange rate, so the
        amounts do not follow the exchange rate of an earlier period.

        Also known as: company profile, company overview.

        Data source:
        - FinancialModelingPrep, Company Profile Data (profile):
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol
        - Yahoo Finance, through yfinance, for the tickers the plan does not cover.

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The profile per ticker, with the profile items as the index.

        Notes:
            - A ticker that the plan of the key does not cover, or that has no key at all, is taken from Yahoo
              Finance, which does not publish every row (the ISIN, the CIK, the DCF and the IPO date are left
              out), unless the source is enforced to Financial Modeling Prep.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ASML.AS", "SAP.DE", "MC.PA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_profile().loc[["Industry", "Exchange", "Currency", "ISIN", "Beta"]]
        ```

        Which returns:

        |          | ASML.AS        | SAP.DE                 | MC.PA        |
        |:---------|:---------------|:-----------------------|:-------------|
        | Industry | Semiconductors | Software - Application | Luxury Goods |
        | Exchange | AMS            | XETRA                  | PAR          |
        | Currency | EUR            | EUR                    | EUR          |
        | ISIN     | NL0010273215   | DE0007164600           | FR0000121014 |
        | Beta     | 1.302          | 0.775                  | 0.879        |
        """
        if self._profile.empty:
            with hold_errors() as held_errors:
                if self._api_key and self._enforce_source != "YahooFinance":
                    self._profile, self._invalid_tickers = self._collect_per_ticker(
                        dataset="profile",
                        tickers=self._tickers,
                        ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                        collector=lambda tickers: _get_profile(
                            tickers=tickers,
                            api_key=self._api_key,
                            user_subscription=self._fmp_plan,
                        ),
                        report_missing=False,
                    )
            self._profile, self._invalid_tickers = self._complete_with_yahoo_finance(
                "profile",
                self._profile,
                self._invalid_tickers,
                yfinance_model.PROFILE_FIELDS,
                held_errors,
            )
            self._profile = self._convert_at_latest_rate(
                self._profile,
                ["Price", "Last Dividend", "Change", "DCF", "DCF Difference"],
                major_rows=("Market Capitalization",),
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        return self._profile.drop(index=["isEtf", "isFund"], errors="ignore")

    def _get_profile_with_fund_marks(self) -> pd.DataFrame | None:
        """
        The profile with the two rows `get_profile` leaves out, `isEtf` and `isFund` as the
        provider gives them, which tell a stock from a fund for the look-through bounds
        of the Portfolio module.
        """
        return None if self.get_profile() is None else self._profile

    def get_quote(self, show_columns: str | list[str] | None = None):
        """
        Get the latest quote of every ticker, its price and trading statistics.

        A quote is the latest price of a ticker with its trading statistics, as Financial Modeling Prep publishes it:
        the price and its change, the day's open, low and high, the previous close, the year low and high, the 50 and
        200 day average prices, the volume, the market capitalization, the exchange and the time of the quote.
        Together they show where a ticker trades right now and how that compares with its recent range and averages.

        The quote is as current as the provider's last update and does not follow the Toolkit's dates. A price near the
        Year High or Year Low shows where the stock sits in the past year's range, and a price above its 50 and 200 day
        averages shows it trades above its recent trend, with the reverse below. Amounts are converted at today's
        exchange rate, so the percentage change matches the listing currency while the price in the Toolkit's currency
        also carries today's currency move.

        Also known as: real-time price, current stock price, live quote.

        Data source:
        - FinancialModelingPrep, Stock Quote (quote): https://site.financialmodelingprep.com/developer/docs/stable/quote
        - Yahoo Finance, through yfinance, for the tickers the plan does not cover.

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The quote per ticker, with the quote items as the index.

        Notes:
            - A ticker that the plan of the key does not cover, or that has no key at all, is taken from Yahoo
              Finance, which does not publish the earnings announcement, unless the source is enforced to
              Financial Modeling Prep.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA", "AXP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_quote().loc[["Price", "Year High", "Year Low"]]
        ```

        Which returns:

        |           |      V |     MA |    AXP |
        |:----------|-------:|-------:|-------:|
        | Price     | 407.92 | 623.6  | 313.03 |
        | Year High | 414.6  | 633.29 | 387.49 |
        | Year Low  | 293.89 | 464.52 | 290.97 |
        """
        if self._quote.empty:
            with hold_errors() as held_errors:
                if self._api_key and self._enforce_source != "YahooFinance":
                    self._quote, self._invalid_tickers = self._collect_per_ticker(
                        dataset="quote",
                        tickers=self._tickers,
                        ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                        collector=lambda tickers: _get_quote(
                            tickers=tickers,
                            api_key=self._api_key,
                            user_subscription=self._fmp_plan,
                        ),
                        report_missing=False,
                    )
            self._quote, self._invalid_tickers = self._complete_with_yahoo_finance(
                "quote",
                self._quote,
                self._invalid_tickers,
                yfinance_model.QUOTE_FIELDS,
                held_errors,
            )
            self._quote = self._convert_at_latest_rate(
                self._quote,
                [
                    "Price",
                    "Change",
                    "Day Low",
                    "Day High",
                    "Year High",
                    "Year Low",
                    "Price Average 50 Days",
                    "Price Average 200 Days",
                    "Open",
                    "Previous Close",
                    "EPS",
                ],
                major_rows=("Market Capitalization",),
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        return self._quote

    def get_rating(self, show_columns: str | list[str] | None = None):
        """
        Get the rating of every ticker: a letter rating and an overall score based on six scores from 1 (weak) to 5
        (strong).

        The rating is Financial Modeling Prep's quantitative assessment of a company: a letter rating and an overall
        score (the Rating Score), built from six scores that each run from 1 (weak) to 5 (strong). The six scores are:

        - Discounted Cash Flow (DCF)
        - Return on Equity (ROE)
        - Return on Assets (ROA)
        - Debt to Equity (DE)
        - Price Earnings (PE)
        - Price to Book (PB)

        A row shows where the score stood on that date, so the history shows how it moved and not what the stock will
        do. A higher score on each of the six components means the company looked stronger on that test, and the
        components are read before the overall Rating Score, since a company can be strong on returns and weak on
        valuation. The scores come from FMP's own model, which the Toolkit does not recalculate.

        Also known as: stock rating, fundamental score, quantitative rating.

        Data source:
        - FinancialModelingPrep, Historical Ratings (ratings-historical):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-ratings

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The stock rating information for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        rating = toolkit.get_rating()

        rating[["DCF Score", "ROE Score", "ROA Score", "DE Score", "PE Score", "PB Score"]].tail(1)
        ```

        Which returns:

        | date                |   DCF Score |   ROE Score |   ROA Score |   DE Score |   PE Score |   PB Score |
        |:--------------------|------------:|------------:|------------:|-----------:|-----------:|-----------:|
        | 2025-12-31 00:00:00 |           4 |           5 |           5 |          2 |          1 |          1 |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider "
                "obtaining a key with the following link: "
                "https://www.jeroenbouma.com/fmp"
                "\nThe free plan allows for 250 requests per day, a limit of 5 years and has no "
                "quarterly data. Consider upgrading your plan. You can get 15% off by using the "
                "above affiliate link which also supports the project."
            )
            return None

        if self._rating.empty:
            self._rating, self._invalid_tickers = self._collect_per_ticker(
                dataset="rating",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={"user_subscription": self._fmp_plan},
                collector=lambda tickers: _get_rating(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        # The full history is kept, and the ratings between the start and end date returned.
        rating = self._rating
        if isinstance(rating, pd.DataFrame) and not rating.empty:
            dates = pd.Series(rating.index.get_level_values(-1).astype(str).str[:10])
            keep = dates.ge(self._start_date or "") & dates.le(self._end_date or "9999")
            rating = rating[keep.to_numpy()]

            if len(self._tickers) == 1 and self._tickers[0] in rating.index:
                rating = rating.loc[self._tickers[0]]

        return rating

    def get_analyst_estimates(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        compound: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the analyst estimates of revenues, EBITDA, EBIT, Net Income, SGA Expenses and EPS, with the number of
        analysts behind the consensus.

        Analyst estimates are the forecasts of the analysts who follow a company, combined into a consensus for each
        fiscal period. Financial Modeling Prep publishes the current consensus for revenues, EBITDA, EBIT, net income,
        SGA expenses and EPS, with the number of analysts behind the revenue and the EPS consensus. The periods are
        labelled like the financial statements, with the calendar year (or quarter) holding most of the fiscal period:
        NVIDIA's fiscal year ending in January 2025 is labelled 2024. The source has no date on which each estimate was
        made.

        The analyst counts show how much an estimate rests on: far-out years are often covered by a few analysts for
        EPS while many more still give a revenue estimate, and a consensus of one or two analysts is an opinion rather
        than a consensus. The forward ratios, such as the forward price-to-earnings ratio, take a minimum number of
        analysts to leave such periods out.

        This data requires a Premium FMP subscription.

        Also known as: earnings estimates, revenue estimates, consensus estimates.

        Data source:
        - FinancialModelingPrep, Financial Estimates (analyst-estimates):
          https://site.financialmodelingprep.com/developer/docs/stable/financial-estimates

        Args:
            overwrite (bool, optional): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int | None, optional): Defines the number of decimal places to round the data to. Defaults to None.
            growth (bool, optional): Defines whether to return the growth of the data. Defaults to False.
            lag (int | list[int], optional): Defines the number of periods to lag the growth data by. Defaults to 1.
            compound (bool): Defines whether the growth is the compound annual growth rate over the lag
            (e.g. lag=5, or lag=20 with quarterly data, for the five-year CAGR) instead of the total change.
            Defaults to False.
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
            pandas.DataFrame: The analyst estimates for the specified tickers.

        Notes:
        - FinancialModelingPrep keeps the latest estimate for every fiscal year, so the fiscal
        years already reported show today's estimates and look ahead: they are not the estimates
        known before those years were reported.
        - With `point_in_time`, only the fiscal years after each ticker's last period filed by the
        end date are kept, and only with an end date within the last 7 days; with an earlier end
        date the estimates are empty (see "Point in time" on the Toolkit).
        - The analyst counts are "Number of Analysts Revenue" and "Number of Analysts EPS". The forward ratios are
          functions such as the forward price earnings ratio.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "AMD", "AVGO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-01-01",
            end_date="2028-12-31",
        )

        toolkit.get_analyst_estimates(show_columns=["Estimated EPS Average", "Number of Analysts EPS"])
        ```

        Which returns:

        |      |                        |    2026 |    2027 |    2028 |    2029 |   2030 |
        |:-----|:-----------------------|--------:|--------:|--------:|--------:|-------:|
        | NVDA | Estimated EPS Average  |  9.6308 | 16.5757 | 21.919  | 25.1343 | 27     |
        | NVDA | Number of Analysts EPS | 31      | 34      | 21      | 11      | 16     |
        | AMD  | Estimated EPS Average  |  8.0814 | 17.8075 | 26.117  | 33.9157 | 45.124 |
        | AMD  | Number of Analysts EPS | 30      | 32      | 22      | 10      | 10     |
        | AVGO | Estimated EPS Average  | 11.6809 | 19.2777 | 30.3502 | 40.4831 | 64.01  |
        | AVGO | Number of Analysts EPS | 28      | 29      | 17      |  2      |  1     |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining "
                "a key with the following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Premium subscription. You can get 15% off by "
                "using the above affiliate link which also supports the project."
            )
            return None

        if self._analyst_estimates.empty or overwrite:
            (
                self._analyst_estimates,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="analyst_estimates",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={
                    "quarter": self._quarterly,
                    "start_date": self._start_date,
                },
                collector=lambda tickers: _get_analyst_estimates(
                    tickers=tickers,
                    api_key=self._api_key,
                    quarter=self._quarterly,
                    start_date=self._start_date,
                    rounding=None,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                ),
            )
            self._analyst_estimates = self._point_in_time_analyst_estimates(
                self._convert_analyst_estimates(self._analyst_estimates)
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        # The steps run before the growth, as in every other method.
        analyst_estimates = transform_time_series(self._analyst_estimates, transform)

        if growth:
            self._analyst_estimates_growth = calculate_growth(
                analyst_estimates,
                lag=lag,
                compound=compound,
                rounding=rounding if rounding is not None else self._rounding,
            )

        analyst_estimates = apply_rounding(
            analyst_estimates,
            rounding if rounding is not None else self._rounding,
        )

        if len(self._tickers) == 1 and not self._analyst_estimates.empty:
            result = (
                self._analyst_estimates_growth.loc[self._tickers[0]]
                if growth
                else analyst_estimates.loc[self._tickers[0]]
            )
            return result

        result = self._analyst_estimates_growth if growth else analyst_estimates
        return result

    def get_earnings_calendar(
        self,
        actual_dates: bool = True,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the earnings releases of the tickers, the reported and expected earnings per share and revenue.

        The earnings calendar of Financial Modeling Prep holds every earnings release of the tickers with the reported
        and the estimated earnings per share (EPS) and revenue, either on the actual release dates or on the quarters
        they belong to. Companies release their earnings every quarter, and analysts estimate the EPS and revenue
        beforehand. The releases cover the Toolkit's start and end date; when the end date is today or later (the
        default), the scheduled releases after today are included too, with the estimates and without reported figures
        yet.

        The surprise is the reported EPS against the estimate, usually as a percentage of the estimate. The size of
        the surprise and the share price reaction to it come from the earnings surprise.

        This data requires a Premium FMP subscription.

        Also known as: earnings dates, earnings schedule, reporting date.

        Data source:
        - FinancialModelingPrep, Earnings Report (earnings):
          https://site.financialmodelingprep.com/developer/docs/stable/earnings-company

        Args:
            actual_dates (bool): Defines whether to return the actual dates or the corresponding quarters. Defaults to
                True.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            rounding (int | None): The number of decimals to round the results to. Defaults to None,
            which uses the rounding set on the Toolkit.

        Returns:
            pd.DataFrame: The earnings calendar for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["COST"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_earnings_calendar(show_columns=["EPS", "Estimated EPS"])
        ```

        Which returns:

        | date                |   EPS |   Estimated EPS |
        |:--------------------|------:|----------------:|
        | 2024-03-07 00:00:00 |  3.92 |            3.62 |
        | 2024-05-30 00:00:00 |  3.78 |            3.7  |
        | 2024-09-26 00:00:00 |  5.29 |            5.08 |
        | 2024-12-12 00:00:00 |  4.04 |            3.79 |
        | 2025-03-06 00:00:00 |  4.02 |            4.09 |
        | 2025-05-29 00:00:00 |  4.28 |            4.24 |
        | 2025-09-25 00:00:00 |  5.87 |            5.8  |
        | 2025-12-11 00:00:00 |  4.5  |            4.27 |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Premium subscription. You can get 15% off by using "
                "the above affiliate link which also supports the project."
            )
            return None

        # The dates differ with actual_dates (the reported date or its fiscal quarter), so
        # the calendar is retrieved again when it was retrieved with the other choice.
        if (
            self._earnings_calendar.empty
            or overwrite
            or self._earnings_calendar_actual_dates != actual_dates
        ):
            self._earnings_calendar_actual_dates = actual_dates
            (
                self._earnings_calendar,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="earnings_calendar",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                    "actual_dates": actual_dates,
                    "user_subscription": self._fmp_plan,
                },
                collector=lambda tickers: _get_earnings_calendar(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    actual_dates=actual_dates,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                ),
            )

        earnings_calendar = apply_rounding(
            self._earnings_calendar,
            rounding if rounding is not None else self._rounding,
        )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._earnings_calendar.empty:
            return earnings_calendar.loc[self._tickers[0]]

        return earnings_calendar

    def get_earnings_surprise(
        self,
        window: int = 1,
        sue_window: int = 8,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how far each reported EPS and revenue came in above or below the analyst consensus, and how the
        share price reacted to it, in one table per announcement.

        An earnings surprise is how far a company's reported earnings per share (EPS) or revenue came in above or
        below what analysts expected, and the share price reaction shows how the market took it. Each announcement is
        measured as follows:

        - The EPS Surprise and Revenue Surprise are (reported - estimate) / |estimate|.
        - The SUE (standardized unexpected earnings) divides the EPS surprise by the standard deviation of the
          earlier EPS surprises.
        - The Reaction is the share's return over the trading days around the announcement, the Benchmark Reaction
          that of the benchmark and the Abnormal Reaction the difference.
        - The Analyst Optimism is the estimate minus the reported EPS, divided by the share price, and the Forecast
          Error the absolute value of that difference.
        - The Surprise Streak counts the announcements in a row that beat or missed the consensus.

        This data requires a Premium FMP subscription.

        The EPS and revenue surprise are the reported figure less the consensus, as a fraction of the consensus's size,
        so 0.05 is a beat of 5% and a negative value a miss. The SUE divides the EPS surprise by the spread of the
        earlier EPS surprises, so a large SUE marks an unusual beat or miss for that company rather than a large sum of
        money. Read the reaction against the benchmark reaction, since the abnormal reaction is the part of the move the
        benchmark did not share.

        Also known as: earnings beat or miss, standardized unexpected earnings, SUE, forecast error.

        For more information, see the following papers:

        - Livnat, J., and Mendenhall, R. R. (2006). "Comparing the Post-Earnings Announcement Drift for Surprises
          Calculated from Analyst and Time Series Forecasts." Journal of Accounting Research, 44(1), 177-205.
        - Bernard, V. L., and Thomas, J. K. (1989). "Post-Earnings-Announcement Drift: Delayed Price Response or Risk
          Premium?" Journal of Accounting Research, 27 (Supplement), 1-36.
        - Loh, R. K., and Warachka, M. (2012). "Streaks in Earnings Surprises and the Cross-Section of Stock Returns."
          Management Science, 58(7), 1305-1321.
        - Frankel, R., and Lee, C. M. C. (1998). "Accounting Valuation, Market Expectation, and Cross-Sectional Stock
          Returns." Journal of Accounting and Economics, 25(3), 283-319.

        Data source:
        - FinancialModelingPrep, Earnings Report (earnings):
          https://site.financialmodelingprep.com/developer/docs/stable/earnings-company
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            window (int, optional): The trading days before and after the announcement the
                reaction covers. Defaults to 1, the three days -1, 0 and +1.
            sue_window (int, optional): The number of earlier announcements whose EPS surprises
                scale the SUE. Defaults to 8 (two years of quarterly reports).
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding set on the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per reported announcement the EPS, Estimated EPS, EPS Surprise,
                Revenue, Estimated Revenue, Revenue Surprise, SUE, Reaction, Analyst Optimism,
                Forecast Error, Surprise Streak, Benchmark Reaction and Abnormal Reaction. The
                surprises, reactions, optimism and error are decimals (0.05 is 5%).

        Notes:
            - Each ticker's own trading days are used. An announcement too close to the start date or end date of the
              Toolkit for its window has no reaction, and the SUE needs as many earlier announcements as its window.
              The full reporting history is retrieved for this, so it is usually available.
        - The SUE uses the sample standard deviation of the EPS surprises of the announcements in the SUE window before
          it. Only surprises known at the time are used, so it can be compared across companies and over time. This
          follows Livnat and Mendenhall (2006), "Comparing the Post-Earnings Announcement Drift for Surprises Calculated
          from Analyst and Time Series Forecasts", with the analyst consensus as the expectation. Bernard and Thomas
          (1989), "Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium?", scale a time-series
          surprise the same way and show that shares keep drifting in the direction of the SUE for weeks after the
          announcement.
        - The Reaction compounds the share's (dividend-adjusted) returns from window days before to window days after
          the announcement. Day 0 is the announcement date or, when that isn't a trading day, the next one.
        - The Abnormal Reaction is a market-adjusted return. It and the Benchmark Reaction need the Toolkit's
          `benchmark_ticker`.
        - The Analyst Optimism and Forecast Error are scaled by P, the share price at the close before day 0 (Frankel
          and Lee, 1998), so both compare across companies; a positive optimism is a consensus that was too high. P is
          the close as traded, as the EPS of that day is: the dividend-adjusted close falls with every later dividend.
          It is taken in the currency and unit of the EPS, which FinancialModelingPrep publishes in dollars for a
          listing in dollars and in the currency the company reports in for any other listing (pounds or dollars for a
          London share quoted in pence), so both measures are the same with any currency of the Toolkit. A company that
          changed the currency it reports in has each announcement taken in the currency of the period it reports on.
        - The Surprise Streak counts +1, +2, ... for beats and -1, -2, ... for misses, the earnings streak of Loh and
          Warachka (2012), who find that investors underreact to a streak of surprises of the same sign.
        - The source doesn't say whether a company reported before the open or after the close. A window of one day on
          either side, the default, covers days -1, 0 and +1, so the reaction is captured either way: on day 0 for a
          report before the open and on day +1 for one after the close. This is the three-day window of the
          post-earnings drift literature.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-06-01",
            end_date="2025-12-31",
        )

        toolkit.get_earnings_surprise(
            show_columns=["EPS Surprise", "SUE", "Surprise Streak", "Forecast Error", "Abnormal Reaction"]
        )
        ```

        Which returns:

        | date                |   EPS Surprise |    SUE |   Surprise Streak |   Forecast Error |   Abnormal Reaction |
        |:--------------------|---------------:|-------:|------------------:|-----------------:|--------------------:|
        | 2024-08-28 00:00:00 |         0.0625 | 1.2834 |                 7 |           0.0003 |             -0.0658 |
        | 2024-11-20 00:00:00 |         0.08   | 2.2478 |                 8 |           0.0004 |              0.0371 |
        | 2025-02-26 00:00:00 |         0.0495 | 2.1    |                 9 |           0.0003 |             -0.0574 |
        | 2025-05-28 00:00:00 |         0.0991 | 5.0616 |                10 |           0.0005 |              0.0413 |
        | 2025-08-27 00:00:00 |         0.0396 | 3.6518 |                11 |           0.0002 |             -0.008  |
        | 2025-11-19 00:00:00 |         0.0317 | 3.322  |                12 |           0.0002 |             -0.0122 |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Premium subscription. You can get 15% off by using "
                "the above affiliate link which also supports the project."
            )
            return pd.DataFrame()

        # The whole reporting history, so the SUE of the first announcements in the period
        # is scaled by the surprises before it.
        earnings, _ = self._collect_per_ticker(
            dataset="earnings_calendar",
            tickers=self._tickers,
            ticker_axis=ticker_model.TICKER_ON_INDEX,
            parameters={
                "start_date": None,
                "end_date": self._end_date,
                "actual_dates": True,
                "user_subscription": self._fmp_plan,
            },
            collector=lambda tickers: _get_earnings_calendar(
                tickers=tickers,
                api_key=self._api_key,
                start_date=None,
                end_date=self._end_date,
                actual_dates=True,
                sleep_timer=self._sleep_timer,
                user_subscription=self._fmp_plan,
            ),
        )

        # The unrounded prices, with a column per ticker even for a single one.
        historical_data = self._get_module_historical_data("daily")

        if earnings.empty or historical_data.empty:
            return pd.DataFrame()

        prices = historical_data["Adj Close"]
        closes = self._get_close_in_eps_currency(historical_data.get("Close", prices))
        # A date only another ticker traded on is filled with volume 0; leaving it out keeps
        # each ticker's own trading days.
        traded = historical_data["Volume"] != 0
        benchmark_prices = (
            prices["Benchmark"].where(traded["Benchmark"])
            if "Benchmark" in prices.columns
            else None
        )

        surprises = {}
        for ticker in self._tickers:
            if ticker not in earnings.index.get_level_values(0) or ticker not in prices:
                continue
            surprise = earnings_model.get_earnings_surprise(
                earnings=earnings.loc[ticker],
                prices=prices[ticker].where(traded[ticker]),
                benchmark_prices=benchmark_prices,
                window=window,
                sue_window=sue_window,
                close_prices=closes[ticker].where(traded[ticker]),
            )
            surprises[ticker] = surprise.loc[self._start_date : self._end_date]

        if not surprises:
            return pd.DataFrame()

        earnings_surprise = apply_rounding(
            pd.concat(surprises, axis=0),
            rounding if rounding is not None else self._rounding,
        )

        if len(self._tickers) == 1:
            return earnings_surprise.loc[self._tickers[0]]

        return earnings_surprise

    def get_stock_news(
        self,
        pages: int = 1,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest news articles for the tickers of this Toolkit instance, whether they are stocks,
        cryptocurrencies or currency pairs.

        News articles are the qualitative companion to the Toolkit's quantitative data. Financial Modeling Prep
        collects the articles of financial publishers per ticker, and the articles here cover the Toolkit's start and
        end date.

        Each ticker is matched with the right news feed. A currency pair such as EURUSD or EURUSD=X is searched in the
        forex news. Any other ticker is searched in both the stock and the crypto news, since a ticker such as BTCUSD
        cannot be told apart from a stock by its format; the feed it does not belong to simply returns nothing.

        The feed carries no sentiment score, so counting articles shows how much coverage a ticker received, not how the
        news was received. It holds only the articles Financial Modeling Prep collects, so a ticker with no rows in the
        dates had no article in the feed searched for its type, which is no coverage in those dates rather than a quiet
        company.

        Also known as: ticker news, company news feed, crypto news, forex news.

        Data source:
        - FinancialModelingPrep, Search Stock News (news/stock):
          https://site.financialmodelingprep.com/developer/docs/stable/search-stock-news
        - FinancialModelingPrep, Search Crypto News (news/crypto):
          https://site.financialmodelingprep.com/developer/docs/stable/search-crypto-news
        - FinancialModelingPrep, Search Forex News (news/forex):
          https://site.financialmodelingprep.com/developer/docs/stable/search-forex-news

        Args:
            pages (int, optional): The number of pages to collect per news feed, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The latest news articles for the specified tickers, newest first.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        stock_news = toolkit.get_stock_news(limit=5)

        stock_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher       | Title                                                               |
        |:--------------------|:---------|:----------------|:--------------------------------------------------------------------|
        | 2025-12-31 17:34:00 | AAPL     | GuruFocus       | Market Today: Buffett era ends; Tesla warns; stocks cap strong 2025 |
        | 2025-12-31 16:11:00 | AAPL     | The Motley Fool | Here Are My Top 2 Stocks to Buy for 2026 and Beyond                 |
        | 2025-12-31 14:35:53 | AAPL     | Schwab Network  | Ca$htag$: Apple (AAPL) Strong Holiday Season                        |
        | 2025-12-31 14:15:00 | MSFT     | The Motley Fool | The Best Tech Stocks to Buy in January for 2026 Gains               |
        | 2025-12-31 14:14:48 | AAPL     | CNBC Television | Apple's AI challenges in 2026                                       |
        """
        currency_pairs = [
            ticker
            for ticker in self._tickers
            if currencies_model.is_currency_pair(ticker)
        ]
        other_tickers = [
            ticker for ticker in self._tickers if ticker not in currency_pairs
        ]
        search = {
            "api_key": self._api_key,
            "limit": limit,
            "pages": pages,
            "start_date": self._start_date,
            "end_date": self._end_date,
            "user_subscription": self._fmp_plan,
        }

        news_frames = []

        if other_tickers:
            # The crypto feed is asked first because it only returns crypto tickers, which
            # are then left out of the stock feed request. The stock feed carries crypto
            # articles as well, so asking it for both would let them use up its limit.
            crypto_news = _search_crypto_news(symbols=other_tickers, **search)
            crypto_tickers = (
                set(crypto_news["Symbol"]) if not crypto_news.empty else set()
            )
            stock_tickers = [
                ticker for ticker in other_tickers if ticker not in crypto_tickers
            ]

            news_frames.append(crypto_news)

            if stock_tickers:
                news_frames.append(_search_stock_news(symbols=stock_tickers, **search))

        if currency_pairs:
            # The forex feed knows the pairs without the "=X" suffix Yahoo Finance uses.
            news_frames.append(
                _search_forex_news(
                    symbols=[
                        pair.upper().removesuffix("=X") for pair in currency_pairs
                    ],
                    **search,
                )
            )

        news_frames = [frame for frame in news_frames if not frame.empty]

        if not news_frames:
            return pd.DataFrame()

        # A crypto ticker without recent crypto news is still asked of the stock feed, so
        # an article can come back from both feeds; it is kept once.
        stock_news = pd.concat(news_frames).sort_index(ascending=False)
        stock_news = stock_news[~stock_news.duplicated(subset=["Symbol", "URL"])]

        return stock_news

    def get_press_releases(
        self,
        pages: int = 1,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest official company press releases for the tickers of this Toolkit instance, such as earnings
        announcements and corporate communications.

        A press release is an official statement a company issues itself, for example to announce its earnings or
        another corporate event. Financial Modeling Prep collects the releases of the tickers, and the releases here
        cover the Toolkit's start and end date.

        A count of releases reflects how often a company chose to announce, not how much happened to it, and a period
        without releases means none is in FMP's feed for the Toolkit's dates.

        Also known as: corporate announcements, company press release feed.

        Data source:
        - FinancialModelingPrep, Search Press Releases (news/press-releases):
          https://site.financialmodelingprep.com/developer/docs/stable/search-press-releases

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The latest press releases for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        press_releases = toolkit.get_press_releases(limit=5)

        press_releases[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher     | Title                                                                                                 |
        |:--------------------|:---------|:--------------|:------------------------------------------------------------------------------------------------------|
        | 2025-12-18 09:00:00 | MSFT     | PRNewsWire    | Cognizant and Microsoft Expand Partnership to Advance AI Transformation and Frontier Firm Experiences |
        | 2025-12-18 04:00:00 | MSFT     | Business Wire | Reply Recognized as a Microsoft Azure Expert Managed Services Provider for the Sixth Consecutive Year |
        | 2025-12-17 20:00:00 | AAPL     | Business Wire | Apple announces changes to iOS in Japan                                                               |
        | 2025-12-17 16:30:00 | MSFT     | Accesswire    | ProsperOps Achieves Microsoft Azure IP Co-Sell Status                                                 |
        | 2025-12-17 08:00:00 | MSFT     | Business Wire | EcoVadis Wins Microsoft Local Partner Award FY25 in AI Transformation - Scale Category                |
        """
        press_releases = _search_press_releases(
            api_key=self._api_key,
            symbols=self._tickers,
            limit=limit,
            pages=pages,
            start_date=self._start_date,
            end_date=self._end_date,
            user_subscription=self._fmp_plan,
        )

        return press_releases

    @transform_result
    def get_revenue_geographic_segmentation(
        self,
        overwrite: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the revenue by geographic segmentation (e.g. United States, Europe, Asia).

        The geographic segments are the split of a company's revenue over the regions it sells in (e.g. United States,
        Europe, Asia), as companies report them in their filings. The split shows where a company earns its money, and
        so how exposed it is to each region.

        Each breakdown sits under the same year or quarter as the income statement it splits up: the calendar period
        most of the fiscal period falls in (see "Fiscal periods and calendar periods" on the Toolkit), so NVIDIA's
        fiscal year ending in January 2025 is 2024. A fiscal period ending after the end date is left out, and with
        `point_in_time` a breakdown counts from the filing date of its statements, as the statements do.

        This data requires a Premium FMP subscription.

        A region's share of a period is its value over the total of the regions in that period, not its growth. A blank
        period is missing rather than zero revenue, so compare regions only over periods where they are all reported.

        Also known as: revenue by region, geographic revenue breakdown.

        Data source:
        - FinancialModelingPrep, Revenue Geographic Segments (revenue-geographic-segmentation):
          https://site.financialmodelingprep.com/developer/docs/stable/revenue-geographic-segments

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The revenue by geographic segmentation for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_revenue_geographic_segmentation()
        ```

        Which returns:

        |                      |        2021 |        2022 |       2023 |        2024 |        2025 |
        |:---------------------|------------:|------------:|-----------:|------------:|------------:|
        | Americas             | 1.53306e+11 | 1.69658e+11 | 1.6256e+11 | 1.67045e+11 | 1.78353e+11 |
        | Europe               | 8.9307e+10  | 9.5118e+10  | 9.4294e+10 | 1.01328e+11 | 1.11032e+11 |
        | Greater China        | 6.8366e+10  | 7.42e+10    | 7.2559e+10 | 6.6952e+10  | 6.4377e+10  |
        | Japan                | 2.8482e+10  | 2.5977e+10  | 2.4257e+10 | 2.5052e+10  | 2.8703e+10  |
        | Rest of Asia Pacific | 2.6356e+10  | 2.9375e+10  | 2.9615e+10 | 3.0658e+10  | 3.3696e+10  |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Professional or Enterprise subscription. "
                "You can get 15% off by using the above affiliate link which also supports the project."
            )
            return None

        if self._revenue_geographic_segmentation.empty or overwrite:
            if self._point_in_time and self._statistics_statement.empty:
                # The filing dates of the statements say when each breakdown became public.
                self.get_balance_sheet_statement()

            (
                self._revenue_geographic_segmentation,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="revenue_geographic_segmentation",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={
                    "quarter": (
                        self._quarterly if self._fmp_plan == "Premium" else False
                    ),
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                },
                collector=lambda tickers: _get_revenue_segmentation(
                    tickers=tickers,
                    method="geographic",
                    api_key=self._api_key,
                    quarter=self._quarterly if self._fmp_plan == "Premium" else False,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                    fiscal_year_adjustments=self._fiscal_year_adjustments,
                ),
            )
            # A breakdown is filed with the statements of its period, so with point_in_time it
            # counts from their filing date, like the statements themselves.
            self._revenue_geographic_segmentation = self._remove_unfiled_periods(
                self._revenue_geographic_segmentation
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._revenue_geographic_segmentation.empty:
            return self._revenue_geographic_segmentation.loc[self._tickers[0]]

        return self._revenue_geographic_segmentation

    @transform_result
    def get_revenue_product_segmentation(
        self,
        overwrite: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the revenue by product segmentation (e.g. iPad, Advertisement, Windows).

        The product segments are the split of a company's revenue over its products or business lines (e.g. iPad,
        Advertisement, Windows), as companies report them in their filings. The split shows which products drive the
        revenue and how much a company depends on each of them.

        Each breakdown sits under the same year or quarter as the income statement it splits up: the calendar period
        most of the fiscal period falls in (see "Fiscal periods and calendar periods" on the Toolkit), so NVIDIA's
        fiscal year ending in January 2025 is 2024. A fiscal period ending after the end date is left out, and with
        `point_in_time` a breakdown counts from the filing date of its statements, as the statements do.

        This data requires a Premium FMP subscription.

        A line's share is read against the total of the lines in the same period, so a high share means the company
        depends on that line. Compare the lines within one period rather than their absolute sizes across companies that
        report them differently.

        Also known as: revenue by product, product segment revenue.

        Data source:
        - FinancialModelingPrep, Revenue Product Segmentation (revenue-product-segmentation):
          https://site.financialmodelingprep.com/developer/docs/stable/revenue-product-segmentation

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The revenue by product segmentation for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_revenue_product_segmentation()
        ```

        Which returns:

        |                            |       2021 |       2022 |       2023 |        2024 |
        |:---------------------------|-----------:|-----------:|-----------:|------------:|
        | Automotive                 | 5.66e+08   | 9.03e+08   | 1.091e+09  | 1.694e+09   |
        | Data Center                | 1.0613e+10 | 1.5005e+10 | 4.7525e+10 | 1.15186e+11 |
        | Gaming                     | 1.2462e+10 | 9.067e+09  | 1.0447e+10 | 1.135e+10   |
        | OEM And Other              | 1.162e+09  | 4.55e+08   | 3.06e+08   | 3.89e+08    |
        | Professional Visualization | 2.111e+09  | 1.544e+09  | 1.553e+09  | 1.878e+09   |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Professional or Enterprise subscription. You can get 15% off by using "
                "the above affiliate link which also supports the project."
            )
            return None

        if self._revenue_product_segmentation.empty or overwrite:
            if self._point_in_time and self._statistics_statement.empty:
                # The filing dates of the statements say when each breakdown became public.
                self.get_balance_sheet_statement()

            (
                self._revenue_product_segmentation,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="revenue_product_segmentation",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={
                    "quarter": (
                        self._quarterly if self._fmp_plan == "Premium" else False
                    ),
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                },
                collector=lambda tickers: _get_revenue_segmentation(
                    tickers=tickers,
                    method="product",
                    api_key=self._api_key,
                    quarter=self._quarterly if self._fmp_plan == "Premium" else False,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                    fiscal_year_adjustments=self._fiscal_year_adjustments,
                ),
            )
            # A breakdown is filed with the statements of its period, so with point_in_time it
            # counts from their filing date, like the statements themselves.
            self._revenue_product_segmentation = self._remove_unfiled_periods(
                self._revenue_product_segmentation
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._revenue_product_segmentation.empty:
            return self._revenue_product_segmentation.loc[self._tickers[0]]

        return self._revenue_product_segmentation

    @transform_result
    def get_historical_data(
        self,
        enforce_source: str | None = None,
        period: str = "daily",
        return_column: str = "Adj Close",
        include_dividends: bool = True,
        fill_nan: bool = True,
        overwrite: bool = False,
        rounding: int | None = None,
        show_ticker_separation: bool = True,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the historical prices, volumes, dividends and returns of the tickers.

        Historical data is the record of how a ticker traded over time: for each period its open, high, low, close and
        adjusted close price, its volume and dividends, and the return and cumulative return that follow from them.
        The cumulative return is the growth of 1 invested at the start: 1.0 on the first date and 1.25 after a 25%
        gain.

        The adjusted close takes out every dividend paid up to today, as Financial Modeling Prep's own adjusted close
        does, without its rounding to cents: whatever the end date, the adjusted close of a date agrees with Financial
        Modeling Prep's to within that rounding, and the returns are those of the close with the dividends reinvested.

        The benchmark ticker comes along with the results, SPY (the S&P 500) by default but any ticker can be chosen,
        as models such as CAPM, Alpha and Beta measure a ticker against it.

        With an API key in the Toolkit, the data comes from Financial Modeling Prep, a more stable source that uses
        the subscription. Yahoo Finance can be enforced as the source instead, and is used automatically when the
        collection from Financial Modeling Prep fails.

        Volatility, Excess Return and Excess Volatility are dedicated calculations in the Risk module (e.g.
        `toolkit.risk.get_volatility`, `toolkit.risk.get_excess_volatility`) and the Performance module (e.g.
        `toolkit.performance.get_excess_return`).

        The cumulative return is the growth of one unit invested at the first date, so 1.25 means a 25% gain since then,
        and it is read against the benchmark column. The adjusted close includes dividends, so compare adjusted closes
        across dates for a total return, and use the close for the price actually traded.

        Also known as: OHLCV, price history, open high low close volume.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            enforce_source (str, optional): The historical source to enforce. Options are:
                "FinancialModelingPrep" (Financial Modeling Prep), "YahooFinance" (Yahoo Finance). Defaults to no
                enforcement.
            period (str): The interval at which the historical data should be returned. Options are: "daily"
                (daily data), "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to "daily".
            return_column (str): The column to use for the return calculation. Defaults to "Adj Close".
            include_dividends (bool): Defines whether to include dividends in the return calculation. Without
                them the Return is the price return, calculated on the Close rather than on the
                dividend-adjusted close of `return_column`. Defaults to True.
            fill_nan (bool): Defines whether to forward fill NaN values. This defaults
            to True to prevent holes in the dataset. This is especially relevant for
            technical indicators.
            overwrite (bool): Defines whether to overwrite the existing data. If this is not enabled, the function
            will return the earlier retrieved data. This is done to prevent too many API calls. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_ticker_separation (bool, optional): A boolean representing whether to show which tickers
            acquired data from FinancialModelingPrep and which tickers acquired data from YahooFinance. Defaults to True.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Raises:
            ValueError: If an invalid value is specified for period.

        Returns:
            pandas.DataFrame: The historical data for the specified tickers.

        Notes:
            - The columns are: Open (the opening price for the period), High (the highest price), Low (the lowest
              price), Close (the closing price), Adj Close (the adjusted closing price), Volume, Dividends, Return
              (the return for the period) and Cumulative Return (the product of ($$1 + Return$$)).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CAT", "DE", "URI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_historical_data(show_columns=["Close"]).tail()
        ```

        Which returns:

        | Date       |    CAT |     DE |    URI |   Benchmark |
        |:-----------|-------:|-------:|-------:|------------:|
        | 2025-12-24 | 583.76 | 467.44 | 824.77 |      690.38 |
        | 2025-12-26 | 583    | 468.93 | 827.94 |      690.31 |
        | 2025-12-29 | 578.71 | 470.24 | 819.51 |      687.85 |
        | 2025-12-30 | 577.39 | 469.94 | 817.25 |      687.01 |
        | 2025-12-31 | 572.87 | 465.57 | 809.32 |      681.92 |
        """
        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        # A euro rate is built after the prices below, on their trading days.
        risk_free_rate_retrieved = self._daily_risk_free_rate.empty or overwrite
        if (
            risk_free_rate_retrieved
            and self._risk_free_rate not in EURO_RISK_FREE_RATES
        ):
            self.get_treasury_data(
                risk_free_rate=self._risk_free_rate,
                show_errors=False,
                fill_nan=fill_nan,
            )

        resolved_enforce_source = (
            enforce_source if enforce_source is not None else self._enforce_source
        )
        # The data is kept unrounded, so every calculation on it is exact; only the returned
        # frame is rounded. Rounded returns would move results: a downside beta selects the
        # periods the benchmark fell, and a return rounded to 0 drops out of that selection.
        resolved_rounding = rounding if rounding is not None else self._rounding
        # The adjusted close holds the dividends (FinancialModelingPrep's and Yahoo Finance's
        # alike), so without them the Return is the price return on the Close.
        if not include_dividends and return_column == "Adj Close":
            return_column = "Close"
        daily_historical_params = (
            resolved_enforce_source,
            return_column,
            include_dividends,
            fill_nan,
        )
        # Auto-invalidate only data we fetched ourselves before, on a param change; never touches pre-supplied `historical`.
        params_changed = (
            self._daily_historical_data_params is not None
            and self._daily_historical_data_params != daily_historical_params
        )

        if self._daily_historical_data.empty or overwrite or params_changed:
            self._daily_historical_data, self._invalid_tickers = _get_historical_data(
                tickers=(
                    self._tickers + [self._benchmark_ticker]
                    if self._benchmark_ticker
                    else self._tickers
                ),
                api_key=self._api_key,
                enforce_source=resolved_enforce_source,
                start=self._start_date,
                end=self._end_date,
                interval="1d",
                return_column=return_column,
                include_dividends=include_dividends,
                fill_nan=fill_nan,
                rounding=None,
                sleep_timer=self._sleep_timer,
                show_ticker_separation=show_ticker_separation,
                show_errors=True,
                user_subscription=self._fmp_plan,
                cache=self._cache,
            )
            self._daily_historical_data_params = daily_historical_params

            # Change the benchmark ticker name to Benchmark
            if not self._daily_historical_data.empty:
                self._daily_historical_data = self._daily_historical_data.rename(
                    columns={self._benchmark_ticker: "Benchmark"}, level=1
                )

            # Converted here, where the prices enter the Toolkit, so every period and module
            # calculates in the currency without a conversion of its own.
            if self._currency and not self._daily_historical_data.empty:
                self._listed_daily_historical_data = self._daily_historical_data
                self._daily_historical_data, self._currency_warnings = (
                    self._convert_to_currency(
                        self._daily_historical_data, self._start_date, return_column
                    )
                )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if self._daily_historical_data.empty:
            return pd.DataFrame()

        # On every request, as the MCP server keeps a Toolkit for many of them.
        for warning in self._currency_warnings:
            logger.warning(warning)

        # Named as the other periods are, whichever is requested first.
        if self._daily_historical_data.index.name != "Date":
            self._daily_historical_data = self._daily_historical_data.rename_axis(
                "Date"
            )

        if risk_free_rate_retrieved:
            if self._risk_free_rate in EURO_RISK_FREE_RATES:
                self._daily_risk_free_rate = self._get_euro_risk_free_rate()
            # Once per retrieval, now that the trading days are known.
            self._warn_before_first_rate(
                self._daily_risk_free_rate,
                (
                    "euro area AAA spot rate"
                    if self._risk_free_rate in EURO_RISK_FREE_RATES
                    else "Treasury yield"
                ),
            )

        if period == "daily":
            historical_data = self._daily_historical_data.loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

        elif period in ("weekly", "monthly", "quarterly", "yearly"):
            if getattr(self, f"_{period}_risk_free_rate").empty or overwrite:
                if self._risk_free_rate in EURO_RISK_FREE_RATES:
                    # The rate of a period is the average of its daily rates, as for the
                    # Treasury yields (see _average_risk_free_rate).
                    setattr(
                        self,
                        f"_{period}_risk_free_rate",
                        (
                            _calculate_period_average(
                                period=period,
                                daily_data=self._daily_risk_free_rate,
                                columns=RATE_COLUMNS,
                                observed_days=self._rate_quote_days,
                            )
                            if not self._daily_risk_free_rate.empty
                            else pd.DataFrame()
                        ),
                    )
                else:
                    self.get_treasury_data(
                        period=period, risk_free_rate=self._risk_free_rate
                    )

            # Every module (risk, performance, models, ...) asks for a period again each
            # time it is accessed, so the conversion is kept until the daily data it was made
            # from or one of its settings changes. The daily data is compared by identity, as
            # it is replaced rather than changed when it is retrieved again.
            settings = (
                self._start_date,
                self._end_date,
                return_column,
            )
            converted_from = self._period_historical_data_sources.get(period)

            if (
                overwrite
                or getattr(self, f"_{period}_historical_data").empty
                or converted_from is None
                or converted_from[0] is not self._daily_historical_data
                or converted_from[1] != settings
            ):
                setattr(
                    self,
                    f"_{period}_historical_data",
                    _convert_daily_to_other_period(
                        period=period,
                        daily_historical_data=self._daily_historical_data,
                        start=self._start_date,
                        end=self._end_date,
                        rounding=None,
                        return_column=return_column,
                    ),
                )
                self._period_historical_data_sources[period] = (
                    self._daily_historical_data,
                    settings,
                )

            historical_data = getattr(self, f"_{period}_historical_data").loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

        else:
            raise InvalidArgumentError(
                "Please choose from daily, weekly, monthly, quarterly or yearly as period."
            )

        historical_data = apply_rounding(historical_data, resolved_rounding)

        if len(self._tickers) == 1 and not self._benchmark_ticker:
            return historical_data.xs(self._tickers[0], level=1, axis="columns")

        return historical_data

    @transform_result
    def get_intraday_data(
        self,
        period: str | None = None,
        return_column: str = "Close",
        fill_nan: bool = True,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the intraday prices, volumes and returns of the tickers.

        Intraday data is the record of how a ticker traded within the day, in intervals from one minute to four hours:
        for each interval its open, high, low and close price and its volume, and the return and cumulative return
        that follow from them. The cumulative return is the growth of 1 invested at the start: 1.0 on the first date
        and 1.25 after a 25% gain.

        The data covers the start date to the end date of the Toolkit, both days included, but intraday data is available
        for a shorter period than daily data. Without an API key, or with one of the Free plan, it comes from Yahoo
        Finance, which keeps one-minute prices for a week, prices per 5 to 30 minutes for about 60 days and hourly
        prices for about two years.

        The times are in UTC, each bar at the minute it starts, so the bars of tickers on different exchanges line up
        by the moment they traded: New York's first hourly bar of the day, from 09:30 local time, is at 14:30 (13:30
        in summer) and Amsterdam's, from 09:00, at 08:00 (07:00 in summer). A cryptocurrency, currency pair or
        commodity trades around the clock, with hourly bars from the full hour. The start and end date are UTC days as
        well. A ticker without a bar at a time another ticker has one, as it is outside the trading hours of its
        exchange or its bars start at other minutes (New York's hourly bars at 30 minutes past the hour, those of
        Amsterdam or a cryptocurrency at the full hour), repeats its last close there with a Volume of 0 and no
        Return (see `fill_nan`).

        The benchmark ticker comes along with the results, SPY (the S&P 500) by default but any ticker can be chosen,
        as models such as CAPM, Alpha and Beta measure a ticker against it.

        Volatility is a dedicated calculation in the Risk module (e.g. `toolkit.risk.get_volatility`).

        Each bar is the open, high, low, close and volume of its interval, labelled with the minute it starts in UTC, so
        the bars of different tickers line up by the moment they traded.

        Also known as: tick data, minute data, intraday price history.

        Data source:
        - FinancialModelingPrep, 1 Min Interval Stock Chart (historical-chart/1min):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-1-min
        - FinancialModelingPrep, 5 Min Interval Stock Chart (historical-chart/5min):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-5-min
        - FinancialModelingPrep, 15 Min Interval Stock Chart (historical-chart/15min):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-15-min
        - FinancialModelingPrep, 30 Min Interval Stock Chart (historical-chart/30min):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-30-min
        - FinancialModelingPrep, 1 Hour Interval Stock Chart (historical-chart/1hour):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-1-hour
        - FinancialModelingPrep, 4 Hour Interval Stock Chart (historical-chart/4hour):
          https://site.financialmodelingprep.com/developer/docs/stable/intraday-4-hour
        - Yahoo Finance, through yfinance, for the tickers the plan does not cover.

        Args:
            period (str | None, optional): The intraday interval to fetch. Options are: "1min" (1 minute), "5min"
                (5 minutes), "15min" (15 minutes), "30min" (30 minutes), "1hour" (1 hour). Defaults to None, the
                interval the Toolkit is set to (its `intraday_period`), or "1hour" without one.
            return_column (str, optional): The column to use for the return calculation. Defaults to "Close".
            fill_nan (bool, optional): Defines whether to forward fill NaN values. Defaults to True.
            rounding (int | None, optional): Defines the number of decimal places to round the data to. Defaults to
                None, which uses the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pandas.DataFrame: The intraday data for the specified tickers, indexed by the minute each bar starts, in
            UTC.

        Notes:
            - The time zone of each ticker's exchange comes from Yahoo Finance's description of the listing; a ticker
              whose exchange time zone is not known keeps the exchange's own time, with a warning.
            - The columns are: Open (the opening price for the period), High (the highest price), Low (the lowest
              price), Close (the closing price), Volume, Return (the return for the period) and Cumulative Return (the
              product of ($$1 + Return$$)).
            - The data is retrieved once per period, return column and NaN filling, so calling again with other values
              retrieves it again.
            - The other modules calculate on the interval retrieved last.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-12-29",
            end_date="2025-12-31",
        )

        toolkit.get_intraday_data(period="1hour", show_columns=["Close"]).tail()
        ```

        Which returns:

        | date             |   NVDA |   Benchmark |
        |:-----------------|-------:|------------:|
        | 2025-12-31 16:30 | 188.92 |      685    |
        | 2025-12-31 17:30 | 188.97 |      685.35 |
        | 2025-12-31 18:30 | 188.05 |      685.04 |
        | 2025-12-31 19:30 | 187.13 |      682.69 |
        | 2025-12-31 20:30 | 186.53 |      681.87 |
        """
        if not self._api_key and self._enforce_source == "FinancialModelingPrep":
            self._missing_api_key_message()
            return None

        # The other modules calculate on the bars retrieved here, so another interval than the
        # one the Toolkit was given is only used when it is asked for, and only by that call:
        # a call without one answers the same whatever was asked before it.
        period = period or self._default_intraday_period

        if period not in ["1min", "5min", "15min", "30min", "1hour"]:
            raise InvalidArgumentError(
                "Please choose from 1min, 5min, 15min, 30min or 1hour as period."
            )

        # Retrieved again when a setting that changes the data does, so a call with another
        # return_column does not get the returns of the first call. The data is kept
        # unrounded, as the modules calculate on it; only the returned frame is rounded.
        intraday_params = (period, return_column, fill_nan)
        # None means the data was not retrieved here (it is empty, or was set on the Toolkit).
        params_changed = (
            self._intraday_historical_data_params is not None
            and self._intraday_historical_data_params != intraday_params
        )

        if (
            self._intraday_historical_data.empty
            or self._intraday_period != period
            or params_changed
        ):
            (
                self._intraday_historical_data,
                self._invalid_tickers,
            ) = _get_historical_data(
                tickers=(
                    self._tickers + [self._benchmark_ticker]
                    if self._benchmark_ticker
                    else self._tickers
                ),
                api_key=self._api_key,
                enforce_source=self._enforce_source,
                start=self._start_date,
                end=self._end_date,
                interval=period,
                return_column=return_column,
                include_dividends=False,
                fill_nan=fill_nan,
                rounding=None,
                sleep_timer=self._sleep_timer,
                show_errors=True,
                log_message="Obtaining intraday data",
                user_subscription=self._fmp_plan,
                cache=self._cache,
            )
            self._intraday_historical_data_params = intraday_params

            # Change the benchmark ticker name to Benchmark
            if not self._intraday_historical_data.empty:
                self._intraday_historical_data = self._intraday_historical_data.rename(
                    columns={self._benchmark_ticker: "Benchmark"}, level=1
                )

        # Save the period to prevent having to reacquire the data
        self._intraday_period = period

        if self._intraday_historical_data.empty:
            return pd.DataFrame()

        # Converting every minute at a rate of that minute needs intraday exchange rates.
        if self._currency:
            logger.warning(
                "The intraday data is in the currency each ticker is listed in, not converted "
                "to %s.",
                self._currency,
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        historical_data = apply_rounding(
            self._intraday_historical_data.loc[self._start_date : self._end_date, :],
            rounding if rounding is not None else self._rounding,
        )

        # The first row of the window has no preceding observation, so its Return stays NaN rather than being reported as an unchanged period.

        if len(self._tickers) == 1 and not self._benchmark_ticker:
            return historical_data.xs(self._tickers[0], level=1, axis="columns")

        return historical_data

    def get_dividend_calendar(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the dividends of the tickers with their declaration, record and payment dates.

        A dividend is a payment a company makes to its shareholders, and each comes with a few dates: the declaration
        date on which the company announces it, the record date on which a shareholder must be registered to receive
        it and the payment date. Financial Modeling Prep lists every dividend of the tickers with the amount, the
        adjusted amount and the annualized dividend yield at the time of the dividend, as a decimal (0.0054 is 0.54%).

        The dividends cover the Toolkit's start and end date; when the end date is today or later (the default), the
        dividends scheduled after today are included too. A company that pays no dividend is logged as having no
        dividend data.

        The yield is the one reported for each dividend against the price on that date, so if the price has risen since,
        today's yield is lower than the dated one. The amounts are in each listing's currency and are not converted to
        the Toolkit's, and dividends dated after today are scheduled rather than paid, so the company can still change
        them.

        Also known as: dividend dates, ex-dividend date, dividend history.

        Data source:
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, through yfinance, for the tickers the plan does not cover.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The dividend calendar for the specified tickers.

        Notes:
            - The columns are: Date (the date of the dividend), Adj Dividend (the adjusted dividend amount), Dividend
              (the dividend amount), Yield (the annualized dividend yield), Record Date, Payment Date and Declaration
              Date.
            - A ticker that the plan of the key does not cover, or that has no key at all, is taken from Yahoo Finance,
              as are the payments before the latest ones a Free plan gives. Yahoo Finance has the adjusted dividend
              only, so the other columns are empty.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_dividend_calendar(show_columns=["Dividend"])
        ```

        Which returns:

        | date       |   Dividend |
        |:-----------|-----------:|
        | 2021-02-22 |       1.01 |
        | 2021-05-24 |       1.06 |
        | 2021-08-23 |       1.06 |
        | 2021-11-22 |       1.06 |
        | 2022-02-18 |       1.06 |
        | 2022-05-23 |       1.13 |
        | 2022-08-22 |       1.13 |
        | 2022-11-21 |       1.13 |
        | 2023-02-17 |       1.13 |
        | 2023-05-22 |       1.19 |
        | 2023-08-25 |       1.19 |
        | 2023-11-20 |       1.19 |
        | 2024-02-16 |       1.19 |
        | 2024-05-20 |       1.24 |
        | 2024-08-27 |       1.24 |
        | 2024-11-26 |       1.24 |
        | 2025-02-18 |       1.24 |
        | 2025-05-27 |       1.3  |
        | 2025-08-26 |       1.3  |
        | 2025-11-25 |       1.3  |
        """
        retrieves = self._dividend_calendar.empty or overwrite

        if retrieves:
            self._dividend_calendar = pd.DataFrame()
            self._unanswered_events.pop("dividend calendar", None)

        if retrieves or "dividend calendar" in self._unanswered_events:
            with hold_errors() as held_errors:
                if (
                    retrieves
                    and self._api_key
                    and self._enforce_source != "YahooFinance"
                ):
                    (
                        self._dividend_calendar,
                        self._invalid_tickers,
                    ) = self._collect_per_ticker(
                        dataset="dividend_calendar",
                        tickers=self._tickers,
                        ticker_axis=ticker_model.TICKER_ON_INDEX,
                        parameters={
                            "start_date": self._start_date,
                            "end_date": self._end_date,
                            "user_subscription": self._fmp_plan,
                        },
                        collector=lambda tickers: _get_dividend_calendar(
                            tickers=tickers,
                            api_key=self._api_key,
                            start_date=self._start_date,
                            end_date=self._end_date,
                            sleep_timer=self._sleep_timer,
                            user_subscription=self._fmp_plan,
                        ),
                        report_missing=self._enforce_source == "FinancialModelingPrep",
                    )

            self._dividend_calendar, self._invalid_tickers = (
                self._complete_events_with_yahoo_finance(
                    "dividend calendar",
                    self._dividend_calendar,
                    self._invalid_tickers,
                    yfinance_model.get_dividend_calendar,
                    held_errors,
                )
            )

        if self._dividend_calendar.empty:
            return self._dividend_calendar

        dividend_calendar = apply_rounding(
            self._dividend_calendar,
            rounding if rounding is not None else self._rounding,
        )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._dividend_calendar.empty:
            return dividend_calendar.loc[self._tickers[0]]

        if dividend_calendar.empty and self._fmp_plan == "Free":
            logger.warning(
                "Dividend data is only available for Premium subscriptions and higher. Get 15% off by using the following link: "
                "https://www.jeroenbouma.com/fmp"
            )

        return dividend_calendar

    @transform_result
    def get_esg_scores(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Environmental, Social and Governance (ESG) scores of the tickers.

        Environmental, Social and Governance (ESG) scores are a metric investors and organizations use to assess a
        company's sustainability and ethical practices. They rate a company's performance in three areas:

        - Environmental (E): how the company affects the planet and how it mitigates environmental risks, with factors
          such as carbon emissions, energy efficiency, water management and waste reduction. A high environmental
          score indicates a commitment to eco-friendly practices and a smaller ecological footprint.
        - Social (S): how the company treats its employees, customers, suppliers and the communities in which it
          operates, with factors such as labor practices, diversity and inclusion, human rights, product safety and
          community engagement. A strong social score reflects positive relationships and a positive contribution to
          society.
        - Governance (G): the company's internal structures, policies and leadership, such as board independence,
          executive compensation, transparency and anti-corruption measures. A high governance score signifies strong
          leadership and a commitment to high ethical standards and accountability.

        Together the scores give a holistic view of a company's sustainability and ethical practices. Investors use
        them to identify socially responsible investments and to guide capital towards companies that prioritize
        long-term sustainability and responsible business practices.

        The three dimensions can point in different directions for the same company, so read them separately before the
        combined score. The scores are FMP's own and not on a scale the Toolkit defines, so compare a company with its
        earlier years or with its industry.

        Also known as: environmental, social and governance scores, sustainability scores.

        Data source:
        - FinancialModelingPrep, ESG Investment Search (esg-disclosures):
          https://site.financialmodelingprep.com/developer/docs/stable/esg-search

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The ESG scores for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "SHEL", "BP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_esg_scores(show_columns=["ESG Score"])
        ```

        Which returns:

        | date   |   XOM |   SHEL |    BP |
        |:-------|------:|-------:|------:|
        | 2021   | 66.2  |        | 66.14 |
        | 2022   | 66.13 |  65.39 | 67.54 |
        | 2023   | 66.55 |  64.16 | 67.86 |
        | 2024   | 66.31 |  64.17 | 66.14 |
        | 2025   | 66.26 |  61.74 | 65.49 |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
                "\nThis functionality also requires a Premium subscription. You can get 15% off by using "
                "the above affiliate link which also supports the project."
            )
            return None

        if self._esg_scores.empty or overwrite:
            (
                self._esg_scores,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="esg_scores",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                parameters={
                    "quarter": self._quarterly,
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                },
                collector=lambda tickers: _get_esg_scores(
                    tickers=tickers,
                    api_key=self._api_key,
                    quarter=self._quarterly,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                ),
            )

        esg_scores = apply_rounding(
            self._esg_scores, rounding if rounding is not None else self._rounding
        )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._esg_scores.empty:
            return esg_scores.xs(self._tickers[0], axis=1, level=1)

        return esg_scores

    def get_esg_ratings(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the ESG risk rating of each company per fiscal year: a letter rating, the industry the company is rated in
        and its rank within that industry.

        An ESG risk rating places a company on a letter scale and ranks it against the companies of its own industry.
        Where the ESG scores give the Environmental, Social and Governance scores themselves, the rating compares the
        company within its industry, which is how ESG scores are best compared: what counts as a good environmental
        record differs between an oil producer and a software company. Financial Modeling Prep publishes the rating
        per fiscal year, and the ratings here cover the fiscal years of the Toolkit's start and end date.

        The ESG risk rating is a letter rating per fiscal year, and the industry rank is written as a position out of
        the companies in its industry, so "1 out of 5" is the first of five. Read the rank against that count and
        against the rating's own history, because a letter that stays the same can still hide a change in rank. Ratings
        from different providers diverge widely, as Berg, Kölbel and Rigobon (2022) show, so this rating is FMP's view
        and not a fact about the company.

        Also known as: ESG rating, ESG risk rating, sustainability rating, ESG industry rank.

        For more information, see the following paper:

        - Berg, F., Kölbel, J. F., and Rigobon, R. (2022). "Aggregate Confusion: The Divergence of ESG Ratings." Review
          of Finance, 26(6), 1315-1344.

        Data source:
        - FinancialModelingPrep, ESG Ratings (esg-ratings):
          https://site.financialmodelingprep.com/developer/docs/stable/esg-ratings

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The ESG Risk Rating (a letter), the Industry Rank (text such as "5 out of 7") and the
            Industry per fiscal year (rows),
            with the measure and the ticker as column levels (only the measure for a single ticker).

        Notes:
            The ratings are Financial Modeling Prep's, so they can differ from other ESG rating providers' ratings,
            which often disagree (Berg, Kölbel and Rigobon, 2022, "Aggregate Confusion: The Divergence of ESG
            Ratings"). The average scores per sector come from Discovery's ESG benchmark. A company
            without a rating returns no data and stays among the Toolkit's tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_esg_ratings(show_columns="ESG Risk Rating")
        ```

        Which returns:

        | Fiscal Year   | AAPL   | MSFT   |
        |:--------------|:-------|:-------|
        | 2020          | B      | B      |
        | 2021          | B      | B      |
        | 2022          | B      | B      |
        | 2023          | B      | B      |
        | 2024          | B      | B      |
        | 2025          | B      | B      |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._esg_ratings.empty or overwrite:
            self._esg_ratings, _ = self._collect_per_ticker(
                dataset="esg_ratings",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                parameters={"start_date": self._start_date, "end_date": self._end_date},
                collector=lambda tickers: _get_esg_ratings(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
            )

        if len(self._tickers) == 1 and not self._esg_ratings.empty:
            return self._esg_ratings.xs(self._tickers[0], axis=1, level=1)

        return self._esg_ratings

    def get_market_risk_premium(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the equity risk premium of every country, the extra return investors require there for holding equities.

        The equity risk premium is the extra return investors require for holding equities. For a country it is the
        equity risk premium of a mature market plus a country risk premium, the country's default spread scaled by the
        volatility of its equities relative to its bonds, following Aswath Damodaran (2012), and it gives
        country-specific costs of equity and discount rates in a multi-country setting. The table gives the country
        risk premium and the total equity risk premium, which already includes it, for every country.

        In a cost of equity the premium can be applied in one of two ways: beta times the total equity risk premium,
        or beta times the mature market premium with the country risk premium added on top. For a company that earns
        its revenue in several countries the premium can be weighted by where the revenue comes from rather than by
        where the company is listed.

        A higher total premium for a country means a higher cost of equity there and a lower value for the same cash
        flows. The total already includes the country risk premium, so the two are not added together, and the premium
        is a model input estimated with Damodaran's method rather than an observed return.

        Also known as: market risk premium, MRP.

        For more information, see the following book:

        - Damodaran, A. (2012). "Investment Valuation: Tools and Techniques for Determining the Value of Any Asset."
          Wiley, 3rd edition.

        Data source:
        - Aswath Damodaran (NYU Stern), Country Default Spreads and Risk Premiums:
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html
        - FinancialModelingPrep, Market Risk Premium (market-risk-premium), when his website cannot be reached:
          https://site.financialmodelingprep.com/developer/docs/stable/market-risk-premium

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The market risk premium by country, including the continent, Country
            Risk Premium and Total Equity Risk Premium (both as decimals, 0.0446 for 4.46%).

        The premiums are decimal fractions (0.0446 for 4.46%).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AMZN", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        market_risk_premium = toolkit.get_market_risk_premium()

        market_risk_premium.loc[
            ["United States", "Germany", "Japan", "Brazil", "India", "South Africa"],
            ["Country Risk Premium", "Total Equity Risk Premium"],
        ]
        ```

        Which returns:

        | Country       |   Country Risk Premium |   Total Equity Risk Premium |
        |:--------------|-----------------------:|----------------------------:|
        | United States |                 0.0023 |                      0.0446 |
        | Germany       |                 0      |                      0.0423 |
        | Japan         |                 0.0091 |                      0.0514 |
        | Brazil        |                 0.0324 |                      0.0747 |
        | India         |                 0.0285 |                      0.0708 |
        | South Africa  |                 0.039  |                      0.0813 |
        """
        if self._market_risk_premium.empty or overwrite:
            # Imported when first used, as only the Cost of Equity needs the premiums.
            from financetoolkit.economics.sources import (  # noqa: PLC0415
                damodaran_model,
            )

            self._market_risk_premium = damodaran_model.get_market_risk_premium(
                api_key=(
                    None
                    if self._enforce_source == "YahooFinance"
                    else self._api_key or None
                ),
                overwrite=overwrite,
            )

        return self._market_risk_premium

    def _get_statement_profile(self) -> pd.DataFrame:
        """
        Returns the company profiles of the tickers, with the profile items as index and the
        tickers as columns, for the models that need a company's industry or IPO date (which
        Yahoo Finance does not give).

        Returns:
            pd.DataFrame: The profiles, or an empty DataFrame when they are not available.
        """
        # With remove_invalid_tickers, the profile drops invalid tickers from the Toolkit;
        # reading it for a model must not change the Toolkit's tickers.
        toolkit_tickers = self._tickers
        try:
            profile = self.get_profile()
        finally:
            self._tickers = toolkit_tickers

        return profile if profile is not None else pd.DataFrame()

    def _get_country_risk_premiums(self) -> pd.Series:
        """
        Returns the annual equity risk premium of each company's country: Damodaran's Total
        Equity Risk Premium (the market risk premium) of the country in the company profile.
        The Cost of Equity of the Models uses it as the market risk premium. Tickers without
        a profile country (such as an ETF) or with a country the table does not cover are NaN.

        The table holds the latest premiums only, so every historical period gets today's
        premium of its country.

        Returns:
            pd.Series: The premiums as decimals, indexed by ticker.
        """
        # Imported when first used, as only the Cost of Equity needs the country names.
        from financetoolkit.economics.helpers import COUNTRY_CODES  # noqa: PLC0415

        tickers = self._get_statement_tickers("Models")
        premiums = pd.Series(index=tickers, dtype=float)

        # With remove_invalid_tickers, the profile drops invalid tickers from the Toolkit.
        # Reading the countries must not change the Toolkit's tickers; the invalid tickers it
        # records stay, so a later get_profile (which reuses the profile) still drops them.
        toolkit_tickers = self._tickers

        try:
            market_risk_premium = self.get_market_risk_premium()

            if market_risk_premium.empty:
                return premiums

            profile = self.get_profile()

            if profile is None or profile.empty or "Country" not in profile.index:
                return premiums

            country_premiums = market_risk_premium["Total Equity Risk Premium"]
            country_premiums = country_premiums[~country_premiums.index.duplicated()]

            codes = profile.loc["Country"].reindex(tickers).dropna().astype(str)
            # FinancialModelingPrep gives the code of a country and Yahoo Finance its name.
            code_of_name = {
                name: code for code, name in COUNTRY_CODES.items()
            } | RISK_PREMIUM_CODES
            countries = codes.map(lambda country: code_of_name.get(country, country))
            countries = countries.map(
                lambda code: RISK_PREMIUM_COUNTRIES.get(
                    code.upper(), COUNTRY_CODES.get(code.upper(), code)
                )
            )
            premiums = countries.map(country_premiums).astype(float).reindex(tickers)
            unmatched = sorted(set(codes[premiums.reindex(codes.index).isna()]))
        except (KeyError, ValueError, TypeError) as error:
            logger.info("The country equity risk premiums are not available: %s", error)
            return premiums
        finally:
            self._tickers = toolkit_tickers

        if unmatched:
            logger.warning(
                "No country equity risk premium is available for the countries %s, so the "
                "historical market risk premium is used for their companies.",
                ", ".join(unmatched),
            )

        return premiums

    @transform_result
    def get_commitment_of_traders(
        self,
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
        transform: str | list[str] | None = None,
    ):
        """
        Get the CFTC Commitment of Traders (COT) report for the tickers the Toolkit was initialized with.

        The Commitment of Traders (COT) report, published weekly by the U.S. Commodity Futures Trading Commission
        (CFTC), breaks down the open interest in futures markets by trader type: Non-Commercial (large speculators),
        Commercial (hedgers) and Non-Reportable (small traders), which shows the positioning in commodity, currency,
        interest rate and stock index futures markets. The report shows the positions of
        Tuesday and is published on Friday. It covers only the futures markets the CFTC tracks, so tickers without a
        corresponding futures contract (e.g. most individual equities) return no data.

        Positioning can be read from the net position of the non-commercial traders (long minus short), as a share of
        open interest and against its own history: an extreme reading points to a crowded trade. The CFTC classifies
        as commercial the traders who use futures to hedge their business, so a large commercial net short in a
        commodity reflects the hedging of physical supply rather than a bearish view.

        Next to the long and short positions of every group, the report gives each group's net position and the net of
        the non-commercial and commercial traders as a share of open interest. The shares of open interest are
        decimals (0.559 is 55.9%). The spread positions of the non-commercial traders (long and short in the same
        market) cancel out, so they are not part of the net, and the three net positions add up to zero, as every long
        contract has a short side.

        The formula is as follows, with the names spaced where the columns have a hyphen (Non-Commercial Net) and
        OI Non Commercial Net and OI Commercial Net the columns % OI Non-Commercial Net and % OI Commercial Net:

        - Non Commercial Net = Non Commercial Long - Non Commercial Short
        - Commercial Net = Commercial Long - Commercial Short
        - Non Reportable Net = Non Reportable Long - Non Reportable Short
        - OI Non Commercial Net = Non Commercial Net / Open Interest
        - OI Commercial Net = Commercial Net / Open Interest

        A positive net position means speculators hold more long than short contracts, and its share of open interest
        puts that in relation to the market's size. Commercial traders mostly use futures to hedge physical business, so
        their net short reflects hedging rather than a bearish view, and the report is as of Tuesday and published on
        Friday.

        Also known as: COT report, CFTC positioning data, speculator/hedger positioning, net
        speculative position, managed money positioning.

        Data source:
        - FinancialModelingPrep, COT Report (commitment-of-traders-report):
          https://site.financialmodelingprep.com/developer/docs/stable/cot-report

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Commitment of Traders report for the specified tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_commitment_of_traders(
            show_columns=["Non-Commercial Long", "Non-Commercial Short", "Non-Commercial Net", "% OI Non-Commercial Net"]
        ).tail()
        ```

        Which returns:

        | date                |   Non-Commercial Long |   Non-Commercial Short |   Non-Commercial Net |   % OI Non-Commercial Net |
        |:--------------------|----------------------:|-----------------------:|---------------------:|--------------------------:|
        | 2025-12-02 00:00:00 |                261331 |                  43771 |               217560 |                  0.519869 |
        | 2025-12-09 00:00:00 |                268485 |                  44599 |               223886 |                  0.517573 |
        | 2025-12-16 00:00:00 |                280920 |                  46942 |               233978 |                  0.496671 |
        | 2025-12-23 00:00:00 |                290161 |                  49461 |               240700 |                  0.489125 |
        | 2025-12-30 00:00:00 |                275592 |                  44419 |               231173 |                  0.479745 |
        """
        if not self._api_key:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
                "following link: https://www.jeroenbouma.com/fmp"
            )
            return None

        if self._commitment_of_traders.empty or overwrite:
            (
                self._commitment_of_traders,
                self._invalid_tickers,
            ) = self._collect_per_ticker(
                dataset="commitment_of_traders",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                parameters={
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                },
                collector=lambda tickers: _get_commitment_of_traders(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        if len(self._tickers) == 1 and not self._commitment_of_traders.empty:
            return self._commitment_of_traders.xs(self._tickers[0], axis=1, level=1)

        return self._commitment_of_traders

    def _missing_api_key_message(self) -> None:
        """Logs the standard message for the datasets that require a FinancialModelingPrep key."""
        logger.error(
            "The requested data requires the api_key parameter to be set, consider obtaining a key with the "
            "following link: https://www.jeroenbouma.com/fmp"
            "\nThis functionality also requires a Premium subscription. You can get 15% off by using "
            "the above affiliate link which also supports the project."
        )

    def _remove_invalid(self) -> None:
        """Drops the tickers without data when `remove_invalid_tickers` is set, as the other getters do."""
        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

    def get_executives(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the key executives of each company: their title, pay, gender, year of birth and whether they are still
        active.

        A company's key executives are the officers who lead it. Financial Modeling Prep lists them with their title,
        pay, gender, year of birth and whether they are still active. The list shows who leads the company and how the
        leadership team is composed, which is useful when assessing management quality or when following a change at
        the top.

        The list describes who leads the company and not how well they lead it, so a change in it is a change in the
        leadership team.

        Also known as: management team, company officers, leadership.

        Data source:
        - FinancialModelingPrep, Company Executives (key-executives):
          https://site.financialmodelingprep.com/developer/docs/stable/company-executives

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The executives per ticker, indexed by their name. Pay is only
            disclosed for the executives named in the proxy statement, so the best paid
            come first and the executives without disclosed pay follow.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_executives(show_columns=["Title", "Year Born"])
        ```

        Which returns:

        | Name                 | Title                                                                             |   Year Born |
        |:---------------------|:----------------------------------------------------------------------------------|------------:|
        | Mary Callahan Erdoes | Chief Executive Officer of Asset & Wealth Management and Executive Vice President |        1967 |
        | Douglas Petno        | CEO of the Commercial & Investment Bank and Co-President                          |        1966 |
        | Troy Larry Rohrbaugh | CEO of Consumer & Community Banking and Co-President                              |        1970 |
        | Jeremy Barnum        | Executive Vice President & Chief Financial Officer                                |        1973 |
        | James Dimon          | Chairman & Chief Executive Officer                                                |        1956 |
        | Jennifer A. Piepszak | Chief Operating Officer                                                           |        1971 |
        | Daniel Eduardo Pinto | Vice Chairman                                                                     |        1963 |
        | Todd Anthony Combs   | Head Strategic Investment Group of Security & Resiliency Initiative               |        1971 |
        | Lori Ann Beer        | Global Chief Information Officer                                                  |        1968 |
        | Elena A. Korablina   | MD, Firmwide Controller & Principal Accounting Officer                            |        1974 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._executives.empty or overwrite:
            self._executives, self._invalid_tickers = self._collect_per_ticker(
                dataset="executives",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                collector=lambda tickers: _get_executives(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
            )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._executives.empty:
            return self._executives.loc[self._tickers[0]]

        return self._executives

    def get_executive_compensation(
        self,
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the compensation of each company's executives per year as reported in the proxy statement (DEF 14A):
        salary, bonus, stock and option awards, incentive plan compensation, other compensation and the total.

        Executive compensation is what a company pays its executives each year, as it reports in the proxy statement
        (DEF 14A) it files with the SEC: the salary, bonus, stock and option awards, incentive plan compensation, other
        compensation and the total. Comparing pay with the company's performance shows how well management incentives
        are aligned with shareholders. The years cover the Toolkit's start and end date.

        Each row is one person and one year, and the total is the sum of the parts. Stock and option awards are the
        values the proxy reports for the grant, so a year's total can swing with the timing of grants, and one
        executive's totals across years show the trend more reliably than executives compared with each other.

        Also known as: executive pay, management compensation, proxy statement compensation.

        Data source:
        - FinancialModelingPrep, Executive Compensation (governance-executive-compensation):
          https://site.financialmodelingprep.com/developer/docs/stable/executive-compensation

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The compensation per ticker, indexed by year and executive.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_executive_compensation(show_columns=["Salary", "Incentive Plan Compensation"])
        ```

        Which returns:

        |      |                                                     |   Salary |   Incentive Plan Compensation |
        |:-----|:----------------------------------------------------|---------:|------------------------------:|
        | 2025 | Douglas Petno Co-CEO, Commercial & Investment Bank  |  1000000 |                      26500000 |
        | 2025 | James Dimon Chairman and CEO                        |  1500000 |                      41500000 |
        | 2025 | Jeremy Barnum CFO                                   |  1000000 |                      18500000 |
        | 2025 | Mary Callahan Erdoes CEO, Asset & Wealth Management |  1000000 |                      30000000 |
        | 2025 | Troy Rohrbaugh Co-CEO, Commercial & Investment Bank |  1000000 |                      26500000 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._executive_compensation.empty or overwrite:
            self._executive_compensation, self._invalid_tickers = (
                self._collect_per_ticker(
                    dataset="executive_compensation",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_executive_compensation(
                        tickers=tickers,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        user_subscription=self._fmp_plan,
                    ),
                )
            )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._executive_compensation.empty:
            return self._executive_compensation.loc[self._tickers[0]]

        return self._executive_compensation

    def get_company_notes(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the securities other than common stock that each company has registered for listing, mostly notes with
        their coupon and maturity in the title (e.g. "1.625% Notes due 2026") and the exchange they are listed on.

        Besides its common stock, a company can register other securities for listing on an exchange, mostly notes
        with their coupon and maturity in the title (e.g. "1.625% Notes due 2026"). Financial Modeling Prep lists them
        with the exchange they are listed on. The list can include notes that have since matured or been redeemed and
        other securities such as depositary shares of preferred stock, so it shows which debt a company has listed
        rather than what is outstanding today.

        The coupon and maturity in each title identify the note, so compare the maturity with today's date before
        treating a note as outstanding.

        Also known as: listed debt, bonds issued, debt securities.

        Data source:
        - FinancialModelingPrep, Company Notes (company-notes):
          https://site.financialmodelingprep.com/developer/docs/stable/company-notes

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The notes per ticker, indexed by their title.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_company_notes(show_columns=["Exchange"])
        ```

        Which returns:

        | Title                        | Exchange   |
        |:-----------------------------|:-----------|
        | Floating Rate Notes Due 2019 | NYSE       |
        | 0.000% Notes Due 2021        | NYSE       |
        | 1.125% Notes Due 2022        | NYSE       |
        | 0.75% Notes Due 2023         | NYSE       |
        | 0.500% Notes Due 2024        | NYSE       |
        | 1.875% Notes Due 2026        | NYSE       |
        | 1.125% Notes Due 2027        | NYSE       |
        | 1.625% Notes Due 2035        | NYSE       |
        | 1.100% Notes Due 2036        | NYSE       |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._company_notes.empty or overwrite:
            self._company_notes, self._invalid_tickers = self._collect_per_ticker(
                dataset="company_notes",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                collector=lambda tickers: _get_company_notes(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
            )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._company_notes.empty:
            return self._company_notes.loc[self._tickers[0]]

        return self._company_notes

    @transform_result
    def get_employee_count(
        self,
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
        transform: str | list[str] | None = None,
    ):
        """
        Get the number of employees each company reported in its annual filings over time.

        The employee count is the number of employees a company reports in its annual filings. The most recent figure is
        the current one and the earlier ones show how the workforce developed, which can be set against revenue or
        profit to see how productive the workforce is. The figures cover the Toolkit's start and end date.

        A company reports the count once a year, so a change between two filings can reflect a restructuring or a
        reclassification as well as hiring.

        Also known as: headcount, number of employees, workforce size.

        Data source:
        - FinancialModelingPrep, Historical Employee Count (historical-employee-count):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-employee-count

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The employee count per reporting year (rows) and ticker (columns). The
                year is the calendar year in which the fiscal year ends, the period of the annual
                filing: Walmart's count at the end of January 2025 is 2025, a year after the label of
                its financial statements for that fiscal year (2024), which follow the calendar year
                holding most of it. A 52/53-week year ending in the first week of January
                (2 January 2021) counts as the year before (2020). The revenue and net income per
                employee match the counts on the period end dates, so they divide each year by the
                headcount of that year.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["WMT", "AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_employee_count()
        ```

        Which returns:

        | Period   |     WMT |    AMZN |
        |:---------|--------:|--------:|
        | 2021     | 2300000 | 1608000 |
        | 2022     | 2300000 | 1541000 |
        | 2023     | 2100000 | 1525000 |
        | 2024     | 2100000 | 1556000 |
        | 2025     | 2100000 | 1576000 |
        """
        counts = self._collect_employee_count(overwrite=overwrite)

        if counts is None or counts.empty:
            return counts

        return counts.loc[counts.index >= pd.Period(self._start_date[:4], freq="Y")]

    def _collect_employee_count(self, overwrite: bool = False) -> pd.DataFrame | None:
        """The employee counts from the start of the year before the start date, see the employee count."""
        if not self._api_key:
            self._missing_api_key_message()
            return None

        # A quarter takes the count of the fiscal year before it (align_employee_count), so
        # the counts are collected from the start of the year before the start date; the
        # rows shown start at the start date's year.
        count_start_date = f"{int(self._start_date[:4]) - 1}-01-01"

        if self._employee_count.empty or overwrite:
            self._employee_count, self._invalid_tickers = self._collect_per_ticker(
                dataset="employee_count",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                parameters={
                    "start_date": count_start_date,
                    "end_date": self._end_date,
                    "user_subscription": self._fmp_plan,
                },
                collector=lambda tickers: _get_employee_count(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=count_start_date,
                    end_date=self._end_date,
                    sleep_timer=self._sleep_timer,
                    user_subscription=self._fmp_plan,
                ),
            )

        self._remove_invalid()

        return self._employee_count

    def get_shares_float(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the free float of each company: the number of shares available for public trading, the number of shares
        outstanding and the free float as the share of the outstanding shares that can be traded (as a decimal).

        The free float is the number of a company's shares available for public trading. Financial Modeling Prep
        publishes it next to the number of shares outstanding and as a share of those outstanding shares, as a
        decimal. A low free float means few shares are available to trade.

        A low free float means a small tradable supply, so the same buying or selling moves the price more, and it is
        read beside the trading volume rather than alone.

        Also known as: free float, float shares, public float, share liquidity.

        Data source:
        - FinancialModelingPrep, Company Share Float and Liquidity (shares-float):
          https://site.financialmodelingprep.com/developer/docs/stable/shares-float

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The share float figures (rows) per ticker (columns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["META", "GOOGL", "BRK-B"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_shares_float().loc[["Free Float"]]
        ```

        Which returns:

        |            |     META |    GOOGL |    BRK-B |
        |:-----------|---------:|---------:|---------:|
        | Free Float | 0.863739 | 0.893911 | 0.656007 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._shares_float.empty or overwrite:
            self._shares_float, self._invalid_tickers = self._collect_per_ticker(
                dataset="shares_float",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                collector=lambda tickers: _get_shares_float(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
            )

        self._remove_invalid()

        return self._shares_float

    def get_mergers_acquisitions(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the mergers and acquisitions each company took part in, as the acquirer or as the target, based on the
        merger filings (S-4) with the SEC.

        A merger or an acquisition is a deal in which one company takes over another, or two companies combine, and the
        deal is registered with the SEC in a merger filing (S-4). Financial Modeling Prep lists every deal a company
        took part in, as the acquirer or as the target, with the other party, the filing date and a link to the filing.
        The deals cover the Toolkit's start and end date.

        A deal in the list may not have closed, so the list shows deal activity and not the outcome of the deals, and a
        long list is not in itself a measure of success.

        Also known as: M&A, acquisitions, mergers, takeovers.

        Data source:
        - FinancialModelingPrep, Search Mergers & Acquisitions (mergers-acquisitions-search):
          https://site.financialmodelingprep.com/developer/docs/stable/search-mergers-acquisitions
        - FinancialModelingPrep, Company Profile Data (profile):
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The deals per ticker, indexed by their transaction date.

        Notes:
            - The search uses the company name from the profile, so the profile is retrieved first when it is not
              available yet. Deals of companies with a similar name are left out: only the deals in which the ticker
              itself is involved are kept.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CVX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_mergers_acquisitions(show_columns=["Role", "Acquirer Name", "Target Name"])
        ```

        Which returns:

        | Transaction Date    | Role     | Acquirer Name   | Target Name      |
        |:--------------------|:---------|:----------------|:-----------------|
        | 2021-03-22 00:00:00 | Acquirer | CHEVRON CORP    | NBLX             |
        | 2023-06-20 00:00:00 | Acquirer | CHEVRON CORP    | PDC Energy, Inc. |
        | 2023-08-03 00:00:00 | Acquirer | CHEVRON CORP    | PDC              |
        | 2024-02-26 00:00:00 | Acquirer | CHEVRON CORP    | Hess             |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._mergers_acquisitions.empty or overwrite:
            profile = self.get_profile()
            company_names = (
                profile.loc["Company Name"].to_dict()
                if profile is not None and "Company Name" in profile.index
                else {}
            )

            self._mergers_acquisitions, self._invalid_tickers = (
                self._collect_per_ticker(
                    dataset="mergers_acquisitions",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_mergers_acquisitions(
                        tickers=tickers,
                        company_names=company_names,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        user_subscription=self._fmp_plan,
                    ),
                )
            )

        # A company without deals is not an invalid ticker, so nothing is removed here.

        if len(self._tickers) == 1 and not self._mergers_acquisitions.empty:
            return self._mergers_acquisitions.loc[self._tickers[0]]

        return self._mergers_acquisitions

    def get_stock_splits(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the stock splits of each company, with the split ratio as a numerator and denominator.

        A stock split divides each share into several, or in a reverse split combines several into one. It changes the
        number of shares but not the value of the company, which is why historical prices are adjusted for splits. The
        split ratio is a numerator and a denominator: a 4-for-1 split has numerator 4 and denominator 1, while a
        reverse split has a numerator smaller than its denominator. The splits cover the Toolkit's start and end date.

        Shares and price per share move inversely: a 4-for-1 split multiplies the share count by four and divides the
        price by four. Historical prices are already adjusted for splits, but a per-share figure reported before a split
        is not, so check its date against the split. An empty result means no split is recorded in the dates.

        Also known as: share splits, reverse splits, split history.

        Data source:
        - FinancialModelingPrep, Stock Split Details (splits):
          https://site.financialmodelingprep.com/developer/docs/stable/splits-company
        - Yahoo Finance, through yfinance, for the tickers the plan does not cover.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The splits per ticker, indexed by their date.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "AAPL", "TSLA", "GOOGL", "AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_stock_splits()[["Numerator", "Denominator"]]
        ```

        Which returns:

        |       | Date       |   Numerator |   Denominator |
        |:------|:-----------|------------:|--------------:|
        | NVDA  | 2021-07-20 |           4 |             1 |
        | NVDA  | 2024-06-10 |          10 |             1 |
        | AAPL  | 2020-08-31 |           4 |             1 |
        | TSLA  | 2020-08-31 |           5 |             1 |
        | TSLA  | 2022-08-25 |           3 |             1 |
        | GOOGL | 2022-07-18 |          20 |             1 |
        | AMZN  | 2022-06-06 |          20 |             1 |
        """
        retrieves = self._stock_splits.empty or overwrite

        if retrieves:
            self._stock_splits = pd.DataFrame()
            self._unanswered_events.pop("stock splits", None)

        if retrieves or "stock splits" in self._unanswered_events:
            with hold_errors() as held_errors:
                if (
                    retrieves
                    and self._api_key
                    and self._enforce_source != "YahooFinance"
                ):
                    self._stock_splits, self._invalid_tickers = (
                        self._collect_per_ticker(
                            dataset="stock_splits",
                            tickers=self._tickers,
                            ticker_axis=ticker_model.TICKER_ON_INDEX,
                            parameters={
                                "start_date": self._start_date,
                                "end_date": self._end_date,
                                "user_subscription": self._fmp_plan,
                            },
                            collector=lambda tickers: _get_stock_splits(
                                tickers=tickers,
                                api_key=self._api_key,
                                start_date=self._start_date,
                                end_date=self._end_date,
                                user_subscription=self._fmp_plan,
                            ),
                            report_missing=self._enforce_source
                            == "FinancialModelingPrep",
                        )
                    )

            self._stock_splits, self._invalid_tickers = (
                self._complete_events_with_yahoo_finance(
                    "stock splits",
                    self._stock_splits,
                    self._invalid_tickers,
                    yfinance_model.get_stock_splits,
                    held_errors,
                )
            )

        # A company that never split is not an invalid ticker, so nothing is removed here.

        if len(self._tickers) == 1 and not self._stock_splits.empty:
            return self._stock_splits.loc[self._tickers[0]]

        return self._stock_splits

    @transform_result
    def get_insider_trade_statistics(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get quarterly statistics on the trades of each company's insiders.

        Company insiders (officers, directors and large shareholders) report their trades in the company's shares on
        Form 4. Financial Modeling Prep sums these filings up per quarter: the number of acquisitions and disposals,
        their ratio, the number of shares acquired and disposed of, and the number of open market purchases and sales.

        Purchases by insiders have been followed by higher returns, while their sales say less about the future
        (Lakonishok and Lee, 2001). Many disposals are routine, such as sales to cover taxes on vested stock awards.
        The statistics cover the Toolkit's start and end date.

        A value above one means insiders acquired more than they disposed of in the quarter, and the open market
        purchases and sales are the discretionary trades, so they say more than the totals do.

        Also known as: insider trading statistics, Form 4 statistics.

        For more information, see the following paper:

        - Lakonishok, J., and Lee, I. (2001). "Are Insider Trades Informative?" The Review of Financial Studies, 14(1),
          79-111.

        Data source:
        - FinancialModelingPrep, Insider Trade Statistics (insider-trading/statistics):
          https://site.financialmodelingprep.com/developer/docs/stable/insider-trade-statistics

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The statistics per ticker, indexed by quarter.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["META"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_insider_trade_statistics(show_columns=["Acquired Transactions", "Disposed Transactions"])
        ```

        Which returns:

        | Period   |   Acquired Transactions |   Disposed Transactions |
        |:---------|------------------------:|------------------------:|
        | 2024Q1   |                     206 |                    1965 |
        | 2024Q2   |                      59 |                     322 |
        | 2024Q3   |                      38 |                     664 |
        | 2024Q4   |                      56 |                     487 |
        | 2025Q1   |                      77 |                     992 |
        | 2025Q2   |                      67 |                     194 |
        | 2025Q3   |                      50 |                     271 |
        | 2025Q4   |                      41 |                      82 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._insider_trade_statistics.empty or overwrite:
            self._insider_trade_statistics, self._invalid_tickers = (
                self._collect_per_ticker(
                    dataset="insider_trade_statistics",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_insider_trade_statistics(
                        tickers=tickers,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        user_subscription=self._fmp_plan,
                    ),
                )
            )

        insider_trade_statistics = apply_rounding(
            self._insider_trade_statistics,
            rounding if rounding is not None else self._rounding,
        )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._insider_trade_statistics.empty:
            return insider_trade_statistics.loc[self._tickers[0]]

        return insider_trade_statistics

    @transform_result
    def get_institutional_ownership(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the institutional ownership of each company per quarter.

        Institutional investment managers that manage over $100 million in US equities report their holdings every
        quarter in Form 13F. Financial Modeling Prep sums these filings up per company and quarter: the number of
        holders and its change, the shares and value they hold, their share of the shares outstanding and its change,
        the positions opened, increased, reduced and closed, the put/call ratio of the options they report and the
        share of the shares outstanding held by the ten largest holders.

        Institutional ownership shows how widely professional investors hold a company. A rising number of holders and
        ownership points to growing interest, while many closed and reduced positions can signal the opposite. A high
        ownership of the ten largest holders means a few holders own much of the company. The demand of institutions
        moves share prices (Gompers and Metrick, 2001), and changes in institutional ownership go together with
        returns (Sias, Starks and Titman, 2006).

        The ownership covers the Toolkit's start and end date.

        Also known as: 13F holdings, institutional holders, institutional investors, ownership
        concentration.

        For more information, see the following papers:

        - Gompers, P. A., and Metrick, A. (2001). "Institutional Investors and Equity Prices." The Quarterly Journal
          of Economics, 116(1), 229-259.
        - Sias, R. W., Starks, L. T., and Titman, S. (2006). "Changes in Institutional Ownership and Stock Returns:
          Assessment and Methodology." The Journal of Business, 79(6), 2869-2910.

        Data source:
        - FinancialModelingPrep, Positions Summary (institutional-ownership/symbol-positions-summary):
          https://site.financialmodelingprep.com/developer/docs/stable/positions-summary
        - FinancialModelingPrep, Filings Extract With Analytics By Holder
          (institutional-ownership/extract-analytics/holder):
          https://site.financialmodelingprep.com/developer/docs/stable/filings-extract-with-analytics-by-holder

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The ownership per ticker, indexed by quarter.

        Notes:
            - The figures are dated by the quarter end the holdings are reported for, but the
              filings only become public up to 45 days later. Each quarter shows from the day
              its filing deadline has passed; a quarter still within its 45 days is left out,
              as its totals are still filling up. Late and amended filings can still change a
              quarter slightly afterwards.
            - Ownership, Ownership Change and Top 10 Ownership are decimals of the shares
              outstanding as Financial Modeling Prep reports them (0.63 is 63%), and the
              changes compare with the previous quarter. Ownership Change is the change in
              percentage points, as a decimal.
            - 13F filings cover US-listed shares only, so companies listed elsewhere have no
              data, and the filings include holdings managed for clients (index funds
              included). Ownership can exceed 100% when shares are lent out and the borrowed
              shares are held by another filer.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_institutional_ownership(
            show_columns=["Holders", "Ownership", "Ownership Change", "New Positions", "Closed Positions", "Top 10 Ownership"]
        )
        ```

        Which returns:

        | Period   |   Holders |   Ownership |   Ownership Change |   New Positions |   Closed Positions |   Top 10 Ownership |
        |:---------|----------:|------------:|-------------------:|----------------:|-------------------:|-------------------:|
        | 2025Q1   |      5882 |      0.6263 |             0      |             167 |                240 |             0.3302 |
        | 2025Q2   |      5893 |      0.6319 |             0.0056 |             206 |                212 |             0.332  |
        | 2025Q3   |      5898 |      0.6165 |            -0.0155 |             204 |                198 |             0.3267 |
        | 2025Q4   |      6416 |      0.6474 |             0.0309 |             733 |                210 |             0.3343 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._institutional_ownership.empty or overwrite:
            self._institutional_ownership, self._invalid_tickers = (
                self._collect_per_ticker(
                    dataset="institutional_ownership",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_institutional_ownership(
                        tickers=tickers,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        user_subscription=self._fmp_plan,
                    ),
                )
            )

        institutional_ownership = apply_rounding(
            self._institutional_ownership,
            rounding if rounding is not None else self._rounding,
        )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._institutional_ownership.empty:
            return institutional_ownership.loc[self._tickers[0]]

        return institutional_ownership

    def get_congressional_trades(
        self,
        chamber: str = "both",
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the trades members of the United States Congress disclosed in each company: who traded, when, which way
        and for how much.

        Congressional trades are the trades that members of the Senate and the House of Representatives, their spouses
        and dependent children disclose under the STOCK Act of 2012: every trade over $1,000, in a Periodic Transaction
        Report within 45 days. Financial Modeling Prep collects these disclosures per company: who traded, when, which
        way and for how much. The amount is disclosed as a range, such as $1,001 - $15,000.

        Studies of these trades disagree on whether they beat the market: Ziobrowski, Cheng, Boyd and Ziobrowski
        (2004) found that senators' purchases outperformed by about 12% a year in 1993-1998, while Eggers and
        Hainmueller (2013) found that the portfolios of members of Congress lagged the market in 2004-2008. They do
        show which companies lawmakers, who vote on the rules those companies work under, buy and sell.

        The trades cover the Toolkit's start and end date, by the transaction date.

        Also known as: congressional trading disclosures, STOCK Act disclosures, politician trades.

        For more information, see the following papers:

        - Ziobrowski, A. J., Cheng, P., Boyd, J. W., and Ziobrowski, B. J. (2004). "Abnormal Returns from the Common
          Stock Investments of the U.S. Senate." Journal of Financial and Quantitative Analysis, 39(4), 661-676.
        - Eggers, A. C., and Hainmueller, J. (2013). "Capitol Losses: The Mediocre Performance of Congressional Stock
          Portfolios." The Journal of Politics, 75(2), 535-551.

        Data source:
        - FinancialModelingPrep, Senate Trading Activity (senate-trades):
          https://site.financialmodelingprep.com/developer/docs/stable/senate-trading
        - FinancialModelingPrep, U.S. House Trades (house-trades):
          https://site.financialmodelingprep.com/developer/docs/stable/house-trading

        Args:
            chamber (str): The chamber whose members' trades to get. Options are: "senate" (the Senate), "house" (the
                House of Representatives), "both" (the trades of both). Defaults to "both".
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The trades per ticker, indexed by transaction date, with the Disclosure Date, the Chamber,
            the member's Name and District, the Owner (the member, a spouse, a child or a joint account), the
            Asset Description and Asset Type, the Type of trade (a purchase, a full or partial sale or an exchange),
            the Amount as disclosed with its lower (Amount Low) and upper (Amount High) bound in US dollars, and
            the Link to the disclosure. An open-ended amount such as "Over $50,000,000" has no upper
            bound (NaN).

        Notes:
            A company no member traded in the date range returns no data and stays
            among the Toolkit's tickers.

            Amount Low and Amount High give the disclosed range as numbers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-07-01",
            end_date="2026-11-30",
        )

        toolkit.get_congressional_trades(show_columns=["Chamber", "Name", "Type", "Amount"])
        ```

        Which returns:

        | Transaction Date    | Chamber   | Name                 | Type           | Amount              |
        |:--------------------|:----------|:---------------------|:---------------|:--------------------|
        | 2026-07-21 00:00:00 | Senate    | Shelley Moore Capito | Sale (Partial) | $1,001 - $15,000    |
        | 2026-07-30 00:00:00 | House     | Rich McCormick       | Sale           | $1,001 - $15,000    |
        | 2026-08-13 00:00:00 | House     | Cleo Fields          | Purchase       | $1,001 - $15,000    |
        | 2026-08-13 00:00:00 | House     | Ed Case              | Purchase       | $1,001 - $15,000    |
        | 2026-08-18 00:00:00 | House     | John J. McGuire      | Sale (Partial) | $1,001 - $15,000    |
        | 2026-08-20 00:00:00 | House     | Scott Franklin       | Sale           | $1,001 - $15,000    |
        | 2026-08-20 00:00:00 | House     | Scott Franklin       | Sale           | $1,001 - $15,000    |
        | 2026-09-04 00:00:00 | House     | Ro Khanna            | Sale           | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Cleo Fields          | Purchase       | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Kevin Hern           | Sale           | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Kevin Hern           | Sale           | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Kevin Hern           | Sale           | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Kevin Hern           | Sale           | $1,001 - $15,000    |
        | 2026-09-08 00:00:00 | House     | Kevin Hern           | Sale           | $1,001 - $15,000    |
        | 2026-09-22 00:00:00 | House     | Pete Sessions        | Sale           | $100,001 - $250,000 |
        | 2026-10-02 00:00:00 | House     | Ro Khanna            | Purchase       | $15,001 - $50,000   |
        | 2026-10-02 00:00:00 | House     | Pete Sessions        | Sale           | $250,001 - $500,000 |
        | 2026-10-14 00:00:00 | House     | Harriet Hageman      | Sale           | $1,001 - $15,000    |
        | 2026-10-21 00:00:00 | Senate    | Shelley Moore Capito | Sale (Partial) | $1,001 - $15,000    |
        | 2026-11-16 00:00:00 | House     | Ed Case              | Purchase       | $1,001 - $15,000    |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        check_congress_chamber(chamber)

        if (
            self._congressional_trades.empty
            or overwrite
            or self._congressional_trades_chamber != chamber
        ):
            self._congressional_trades, _ = self._collect_per_ticker(
                dataset="congressional_trades",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={
                    "chamber": chamber,
                    "start_date": self._start_date,
                    "end_date": self._end_date,
                },
                collector=lambda tickers: _get_congressional_trades(
                    tickers=tickers,
                    api_key=self._api_key,
                    chamber=chamber,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
            )
            self._congressional_trades_chamber = chamber

        if len(self._tickers) == 1 and not self._congressional_trades.empty:
            return self._congressional_trades.loc[self._tickers[0]]

        return self._congressional_trades

    def get_beneficial_ownership(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the major shareholders of each company: the investors that own more than 5% of a class of its shares, from
        their Schedule 13D and 13G filings.

        Beneficial ownership filings are the Schedule 13D, or the short Schedule 13G for passive investors such as index
        funds, that anyone who comes to own more than 5% of a class of a company's voting shares files with the SEC
        within days (Section 13(d) of the Securities Exchange Act), with an amendment when the holding changes
        materially. Each filing gives the shares the investor owns, the power to vote and to sell them, alone or shared
        with others, and its percentage of the class. A new 13D in particular can announce an activist investor, which
        comes with positive abnormal returns around the filing (Brav, Jiang, Partnoy and Thomas, 2008).

        The filings cover the Toolkit's start and end date, by the filing date.

        A 13D is filed by an investor with an active intent and a 13G by a passive holder such as an index fund, so the
        form shows what kind of holder it is. The percentage is the stake on the filing date, which can be months old,
        so check the date before reading it as current.

        Also known as: 13D filings, 13G filings, major holders, 5% holders, blockholders, activist stakes.

        For more information, see the following paper:

        - Brav, A., Jiang, W., Partnoy, F., and Thomas, R. (2008). "Hedge Fund Activism, Corporate Governance, and
          Firm Performance." The Journal of Finance, 63(4), 1729-1775.

        Data source:
        - FinancialModelingPrep, Acquisition Ownership (acquisition-of-beneficial-ownership):
          https://site.financialmodelingprep.com/developer/docs/stable/acquisition-ownership

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The filings per ticker, indexed by filing date, with the Reporting Person, its Type (such as
            IA for an investment adviser), Citizenship or Place of Organization, the Amount Beneficially Owned
            (shares), the Percent of Class (a decimal), the Sole and Shared Voting Power and Sole and Shared
            Dispositive Power (shares), the Accepted Date, the CUSIP and the URL of the filing.

        Notes:
            A filing names one reporting person per row; a group that files together has a row per member. A
            company without filings in the date range returns no data and stays among
            the Toolkit's tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2026-11-30",
        )

        toolkit.get_beneficial_ownership(show_columns=["Reporting Person", "Percent of Class"])
        ```

        Which returns:

        | Filing Date         | Reporting Person            |   Percent of Class |
        |:--------------------|:----------------------------|-------------------:|
        | 2025-07-29 00:00:00 | The Vanguard Group          |             0.0947 |
        | 2026-03-26 00:00:00 | The Vanguard Group          |             0      |
        | 2026-04-29 00:00:00 | Vanguard Capital Management |             0.0748 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._beneficial_ownership.empty or overwrite:
            self._beneficial_ownership, _ = self._collect_per_ticker(
                dataset="beneficial_ownership",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={"start_date": self._start_date, "end_date": self._end_date},
                collector=lambda tickers: _get_beneficial_ownership(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
            )

        beneficial_ownership = apply_rounding(
            self._beneficial_ownership,
            rounding if rounding is not None else self._rounding,
        )

        if len(self._tickers) == 1 and not beneficial_ownership.empty:
            return beneficial_ownership.loc[self._tickers[0]]

        return beneficial_ownership

    def get_mutual_fund_holders(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the mutual funds that hold each company: the shares each fund holds, how that changed since its previous
        disclosure and how much of the fund the company makes up.

        Registered funds disclose their portfolio holdings every quarter in Form N-PORT. Where
        the institutional ownership sums up the 13F filings of every investment manager, the mutual fund holders are
        the funds themselves, largest holding first, with the change in shares since each fund's previous report
        showing which funds are buying and which are selling.

        The holders are those of each fund's latest disclosure, whatever the Toolkit's dates, so the date of the
        positions differs between funds.

        The change in shares since the previous report shows whether a fund is buying or selling, and the weight is the
        company's share of the fund, so a large weight means the fund is concentrated in the company and not that it
        owns much of the company.

        Also known as: fund holders, mutual fund ownership, N-PORT holdings.

        Data source:
        - FinancialModelingPrep, Mutual Fund & ETF Disclosure (funds/disclosure-holders-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/latest-disclosures

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The holders per ticker, indexed by fund (Holder) with the most shares first, with the Shares
            held, the Change in shares since the fund's previous disclosure, the Weight of the company in the fund
            (a decimal), the Date Reported and the fund's CIK.

        Notes:
            A company without fund holders returns no data and stays among the Toolkit's
            tickers. The ETFs that hold a company come from the ETF holders.

            Date Reported is the date of each fund's positions.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-01-01",
            end_date="2026-11-30",
        )

        toolkit.get_mutual_fund_holders().head()
        ```

        Which returns:

        | Holder                        |     Shares |   Change |   Weight | Date Reported   |        CIK |
        |:------------------------------|-----------:|---------:|---------:|:----------------|-----------:|
        | VANGUARD INDEX FUNDS          | 1010329645 | -6668424 |   0.0618 | 2026-09-30      | 0000036405 |
        | iSHARES TRUST                 |  334481010 | -8103745 |   0.0277 | 2026-09-30      | 0001100663 |
        | FIDELITY CONCORD STREET TRUST |  252647178 |  3579909 |   0.0566 | 2026-08-31      | 0000819118 |
        | SPDR S&P 500 ETF TRUST        |  179068000 |  1101954 |   0.0737 | 2026-09-30      | 0000884394 |
        | INVESCO QQQ TRUST, SERIES 1   |  110420418 | -2511990 |   0.0733 | 2026-09-30      | 0001067839 |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if self._mutual_fund_holders.empty or overwrite:
            self._mutual_fund_holders, _ = self._collect_per_ticker(
                dataset="mutual_fund_holders",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                collector=lambda tickers: _get_mutual_fund_holders(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
            )

        mutual_fund_holders = apply_rounding(
            self._mutual_fund_holders,
            rounding if rounding is not None else self._rounding,
        )

        if len(self._tickers) == 1 and not mutual_fund_holders.empty:
            return mutual_fund_holders.loc[self._tickers[0]]

        return mutual_fund_holders

    @transform_result
    def get_short_volume(
        self,
        history_days: int | None = 92,
        window: int = 20,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the daily short sale volume of each company.

        Short sale volume is the number of shares sold short during a day. FINRA publishes it in its Reg SHO files,
        one per trading day from August 2018, for securities listed in the United States. Next to the shares sold
        short come the short exempt shares among them, the total number of shares reported to FINRA and the short
        volume ratio, the short volume divided by the total volume as a decimal. The z-score of that ratio, (ratio −
        mean) / sample standard deviation over the trading days of the window before each day, shows how unusual a day
        is without the day being part of its own comparison. A ratio well above its usual level means an unusually
        large share of the day's selling was short selling.

        Short sale volume is not short interest, the short positions still open, which FINRA publishes twice a month
        through api.finra.org. Market makers also sell short to fill buy orders, so short
        volume is part of ordinary trading. Heavy short selling predicts lower returns in the following weeks
        (Boehmer, Jones and Zhang, 2008; Diether, Lee and Werner, 2009).

        The short volume ratio is the share of the day's volume sold short, as a decimal, so 0.4 is 40%. Its z-score
        compares the day with the ratio over the earlier days, so it marks an unusual day for that company and is not
        comparable across companies. Short volume is not short interest, the positions still open, which is read from
        the short interest data.

        Also known as: short sale volume, short volume ratio, daily short volume, Reg SHO
        short volume.

        For more information, see the following papers:

        - Boehmer, E., Jones, C. M., and Zhang, X. (2008). "Which Shorts Are Informed?" The Journal of Finance, 63(2),
          491-527.
        - Diether, K. B., Lee, K.-H., and Werner, I. M. (2009). "Short-Sale Strategies and Return Predictability."
          The Review of Financial Studies, 22(2), 575-607.

        Data source:
        - FINRA, Daily Short Sale Volume Files, Consolidated NMS (CNMSshvol):
          https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files

        Args:
            history_days (int | None): The number of calendar days before the Toolkit's end date to
            retrieve, never before its start date. Defaults to 92, about three months. None
            retrieves the Toolkit's whole date range (one download per trading day).
            window (int): The number of earlier trading days the z-score compares with.
            Defaults to 20, about a month.
            rounding (int | None): The number of decimals to round the results to. Defaults to
            None, which uses the rounding of the Toolkit.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Short Volume, Short Exempt Volume, Total Volume, Short Volume
            Ratio and Short Volume Ratio Z-Score per ticker (columns) per trading day (index).

        Notes:
            Short Volume Ratio = Short Volume / Total Volume. A ticker FINRA has no data for
            is left out with a warning.

            The total volume is only the volume reported to FINRA's facilities (the Trade Reporting Facilities, where
            off-exchange trades are reported, and the Alternative Display Facility), not the consolidated volume of
            all exchanges, so it is lower than the volume of the historical data. The short volume includes the short
            exempt volume, and volumes include fractional shares.

            A ticker with an exchange suffix (such as ASML.AS) has no data. Each day is a separate download of about
            half a megabyte, so only the days of history before the Toolkit's end date are retrieved, by default about
            three months (some 65 files, a few seconds). The days are cached per ticker, so a rerun only downloads the
            days that are new.

            The z-score is empty for the first days of the window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GME"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-09-01",
            end_date="2026-10-30",
        )

        toolkit.get_short_volume().drop(columns="Short Exempt Volume").tail()
        ```

        Which returns:

        | Date       |   Short Volume |   Total Volume |   Short Volume Ratio |   Short Volume Ratio Z-Score |
        |:-----------|---------------:|---------------:|---------------------:|-----------------------------:|
        | 2026-10-26 |    1.64656e+06 |    3.75988e+06 |               0.4379 |                      -2.0905 |
        | 2026-10-27 |    1.34555e+06 |    2.42539e+06 |               0.5548 |                      -0.5315 |
        | 2026-10-28 |    1.51079e+06 |    2.53413e+06 |               0.5962 |                       0.0279 |
        | 2026-10-29 |    1.34307e+06 |    2.34151e+06 |               0.5736 |                      -0.2147 |
        | 2026-10-30 |    2.39821e+06 |    4.14535e+06 |               0.5785 |                      -0.1479 |
        """
        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)

        if history_days is not None:
            start = max(start, end - pd.Timedelta(days=history_days))

        symbols = {
            ticker: finra_model.to_finra_symbol(ticker) for ticker in self._tickers
        }
        uncovered = [ticker for ticker, symbol in symbols.items() if symbol is None]
        symbols = {
            ticker: symbol for ticker, symbol in symbols.items() if symbol is not None
        }

        volumes = finra_model.collect_short_volume(
            symbols=list(dict.fromkeys(symbols.values())),
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
        )

        statistics = {}

        for ticker, symbol in symbols.items():
            if volumes[symbol].empty:
                uncovered.append(ticker)
                continue

            statistics[ticker] = finra_model.get_short_volume_ratio_statistics(
                volumes[symbol], window
            )

        if uncovered:
            logger.warning(
                "FINRA has no short sale volume for the following tickers, which it only "
                "reports for securities listed in the United States: %s",
                ", ".join(uncovered),
            )

        if not statistics:
            return pd.DataFrame()

        # Metrics on the outer level and tickers on the inner level, as in the historical data.
        short_volume = pd.concat(statistics, axis=1).swaplevel(axis=1)
        short_volume = short_volume[
            pd.MultiIndex.from_product(
                [statistics[next(iter(statistics))].columns, list(statistics)]
            )
        ]
        short_volume = apply_rounding(
            short_volume, rounding if rounding is not None else self._rounding
        )

        if len(statistics) == 1:
            short_volume = short_volume.droplevel(1, axis=1)

        return short_volume

    def _get_share_history(
        self, tickers: list[str]
    ) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
        """
        The weighted average shares, adjusted for every split, and the stock splits of each
        ticker from the start date up to today, whatever the end date.

        Args:
            tickers (list[str]): The tickers.

        Returns:
            tuple[dict[str, pd.Series], dict[str, pd.Series]]: The weighted average shares by
            the middle date of each quarter, with the years before the first quarter, and the
            new shares per old share by split date, both without the tickers that have none.
        """
        if not tickers:
            return {}, {}

        today = datetime.now().strftime("%Y-%m-%d")
        start = pd.Timestamp(self._start_date)
        # A year earlier, so that a recent start date has a published statement too.
        first_statement = (start - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
        average_shares: dict[str, pd.Series] = {}

        for quarterly in (True, False):
            # A plan with a few quarters can have years that start earlier.
            missing = [
                ticker
                for ticker in tickers
                if ticker not in average_shares
                or average_shares[ticker].index[0] > start + pd.DateOffset(months=3)
            ]
            if not missing:
                break
            statements = self._other_toolkit(
                missing, first_statement, today, quarterly=quarterly
            ).get_income_statement()
            if not isinstance(statements, pd.DataFrame) or statements.empty:
                continue
            if statements.index.nlevels == 1:
                statements = pd.concat({missing[0]: statements})
            starts = statements.columns.to_timestamp(how="start")
            middles = starts + (statements.columns.to_timestamp(how="end") - starts) / 2
            for ticker in missing:
                if (ticker, "Weighted Average Shares") not in statements.index:
                    continue
                shares = pd.Series(
                    pd.to_numeric(
                        statements.loc[(ticker, "Weighted Average Shares")],
                        errors="coerce",
                    ).to_numpy(),
                    index=middles,
                )
                shares = shares[shares > 0].sort_index()
                if ticker in average_shares:
                    quarters = average_shares[ticker]
                    shares = pd.concat(
                        [shares[shares.index < quarters.index[0]], quarters]
                    )
                if not shares.empty:
                    average_shares[ticker] = shares

        splits = self._other_toolkit(
            tickers, self._start_date, today
        ).get_stock_splits()
        if not isinstance(splits, pd.DataFrame) or splits.empty:
            return average_shares, {}
        if splits.index.nlevels == 1:
            splits = pd.concat({tickers[0]: splits})
        ratios = splits["Numerator"].astype(float) / splits["Denominator"].astype(float)
        ratios = ratios[~ratios.index.duplicated()]
        ratios = ratios[ratios.map(finra_model.is_stock_split)]

        return average_shares, {
            ticker: ratios.loc[ticker]
            for ticker in ratios.index.get_level_values(0).unique()
        }

    @transform_result
    def get_short_interest(
        self,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the short interest of each company: the shares sold short and not yet bought back, twice a month, with the
        days to cover and the short interest as a share of the float.

        Short interest is the number of shares sold short and not yet bought back. FINRA collects it from its member
        firms under Rule 4560 for the settlement dates in the middle and at the end of each month, and publishes each
        settlement date about a week and a half later, so the latest figure lags today. Its history starts at the end
        of 2017 and covers securities listed in the United States only.

        Next to the short interest come the average daily volume over the reporting cycle up to the settlement date,
        the days to cover (how many days of that volume the short positions amount to) and the short interest to float
        (the part of the shares available for public trading that is sold short, as a decimal). A high and rising
        short interest shows that many investors bet on a fall; with many days to cover, buying back the shares takes
        long and can drive the price up sharply (a short squeeze).

        Short interest counts the positions still open at the settlement date, unlike the daily short sale volume of
        the short volume, which counts every short sale of the day, also those closed again soon after.

        The formulas are as follows:

        - Days to Cover = Short Interest / Average Daily Volume
        - Short Interest to Float = Short Interest / Float Shares
        - Float Shares = Float Today * (Shares Outstanding / Shares Outstanding Today) / Split Ratio

        The data is published twice a month for each settlement date and only after a delay, so read a change between
        settlement dates rather than the latest figure as the current position.

        For more information, see the following papers:

        - Dechow, P. M., Hutton, A. P., Meulbroek, L., and Sloan, R. G. (2001). "Short-Sellers,
          Fundamental Analysis, and Stock Returns." Journal of Financial Economics, 61(1), 77-106.
        - Asquith, P., Pathak, P. A., and Ritter, J. R. (2005). "Short Interest, Institutional
          Ownership, and Stock Returns." Journal of Financial Economics, 78(2), 243-276.
        - Hong, H., Li, W., Ni, S. X., Scheinkman, J. A., and Yan, P. (2015). "Days to Cover
          and Stock Returns." NBER Working Paper 21166.

        Also known as: short interest, days to cover, short interest ratio, short float,
        short interest as a percentage of float, Rule 4560.

        Args:
            rounding (int | None): The number of decimals to round the results to. Defaults to
            None, which uses the rounding of the Toolkit.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Short Interest, Average Daily Volume, Days to Cover and Short
            Interest to Float per ticker (columns) per settlement date (index), between the
            Toolkit's start and end date.

        Notes:
        - The average daily volume is FINRA's: the consolidated volume of the business days
          since the previous settlement date, without trades that are not reported to the
          tape, so the days to cover match FINRA's own figure.
        - The short interest and the volume are in the shares of each settlement date, so they jump at a stock split:
          after a 4-for-1 split, four times as many shares are sold short.
        - The float has no history, so that of an earlier settlement date is estimated from today's, with the
          weighted average shares of the financial statements and the stock splits since (not the spin-offs). The part of the shares
          that insiders and other long-term owners hold is taken to be the same as today. Without an API key, or for a
          company the float is unknown for (or reported as less than 1% of the shares, an error in the source), the
          Short Interest to Float is NaN.
        - A ticker FINRA has no short interest for is left out with a warning.
        - A ticker with an exchange suffix (such as ASML.AS) has no data.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GME"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-08-01",
            end_date="2026-11-27",
        )

        toolkit.get_short_interest()
        ```

        Which returns:

        | Date       |   Short Interest |   Average Daily Volume |   Days to Cover |   Short Interest to Float |
        |:-----------|-----------------:|-----------------------:|----------------:|--------------------------:|
        | 2026-08-14 |      5.40366e+07 |            1.01713e+07 |          5.3126 |                    0.1283 |
        | 2026-08-31 |      5.699e+07   |            5.86424e+06 |          9.7182 |                    0.1351 |
        | 2026-09-15 |      3.90691e+07 |            9.10597e+06 |          4.2905 |                    0.0926 |
        | 2026-09-30 |      4.26737e+07 |            1.07279e+07 |          3.9778 |                    0.1011 |
        | 2026-10-15 |      4.80316e+07 |            1.20036e+07 |          4.0014 |                    0.1138 |
        | 2026-10-30 |      4.23938e+07 |            8.08133e+06 |          5.2459 |                    0.1005 |
        | 2026-11-13 |      4.10544e+07 |            5.97783e+06 |          6.8678 |                    0.0973 |
        """
        symbols = {
            ticker: finra_model.to_finra_symbol(ticker, separator="")
            for ticker in self._tickers
        }
        uncovered = [ticker for ticker, symbol in symbols.items() if symbol is None]
        symbols = {
            ticker: symbol for ticker, symbol in symbols.items() if symbol is not None
        }

        positions = finra_model.collect_short_interest(
            symbols=list(dict.fromkeys(symbols.values())),
            start_date=self._start_date,
            end_date=self._end_date,
        )

        float_shares = pd.Series(dtype=float)
        if self._api_key:
            shares_float = self.get_shares_float()
            if isinstance(shares_float, pd.DataFrame) and (
                "Float Shares" in shares_float.index
            ):
                float_shares = pd.to_numeric(
                    shares_float.loc["Float Shares"], errors="coerce"
                )
                # FMP gives BRK-B the float of BRK-A, 0.09% of its shares; a listed stock with so few
                # shares to trade is such an error.
                if "Free Float" in shares_float.index:
                    float_shares = float_shares.mask(
                        pd.to_numeric(shares_float.loc["Free Float"], errors="coerce")
                        < MINIMUM_FREE_FLOAT
                    )

        known_float = [
            ticker
            for ticker, symbol in symbols.items()
            if not positions[symbol].empty
            and pd.notna(float_shares.get(ticker, float("nan")))
        ]
        with logger_model.log_nothing():
            average_shares, split_ratios = self._get_share_history(known_float)
        if without_history := [
            ticker for ticker in known_float if ticker not in average_shares
        ]:
            logger.warning(
                "The number of shares over time is unknown for %s, so the Short Interest to Float uses "
                "today's float on every date, adjusted for stock splits only.",
                ", ".join(without_history),
                extra=logger_model.QUALIFIES_ANSWER,
            )
        statistics = {}

        for ticker, symbol in symbols.items():
            if positions[symbol].empty:
                uncovered.append(ticker)
                continue

            short_interest = positions[symbol]["Short Interest"]
            statistics[ticker] = positions[symbol].assign(
                **{
                    "Days to Cover": finra_model.get_days_to_cover(
                        short_interest, positions[symbol]["Average Daily Volume"]
                    ),
                    "Short Interest to Float": finra_model.get_short_interest_to_float(
                        short_interest,
                        finra_model.get_historical_float(
                            float_shares.get(ticker, float("nan")),
                            short_interest.index,
                            average_shares.get(ticker),
                            split_ratios.get(ticker),
                        ),
                    ),
                }
            )

        if uncovered:
            logger.warning(
                "FINRA has no short interest for the following tickers, which it only "
                "reports for securities listed in the United States: %s",
                ", ".join(uncovered),
            )

        if not statistics:
            return pd.DataFrame()

        # Metrics on the outer level and tickers on the inner level, as in the historical data.
        short_interest = pd.concat(statistics, axis=1).swaplevel(axis=1)
        short_interest = short_interest[
            pd.MultiIndex.from_product(
                [statistics[next(iter(statistics))].columns, list(statistics)]
            )
        ]
        short_interest = apply_rounding(
            short_interest, rounding if rounding is not None else self._rounding
        )

        if len(statistics) == 1:
            short_interest = short_interest.droplevel(1, axis=1)

        return short_interest

    def get_stock_grades(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ):
        """
        Get the grades analysts gave each company: per date and grading company the previous and the new grade, and
        whether the grade was upgraded, downgraded or maintained.

        Stock grades are the grades analysts give the companies they follow, changed as their view changes. Financial
        Modeling Prep lists every grade per date and grading company, with the previous and the new grade and whether
        the grade was upgraded, downgraded or maintained. Following how the grades change over time shows how sentiment
        among analysts develops. The grades cover the Toolkit's start and end date.

        The grades are each firm's own labels, so read the direction in the Action column rather than comparing labels
        across firms. A period without rows means no grade was published in it, not that the view stayed the same.

        Also known as: analyst ratings, upgrades and downgrades, analyst grades.

        Data source:
        - FinancialModelingPrep, Stock Grades (grades):
          https://site.financialmodelingprep.com/developer/docs/stable/grades
        - Yahoo Finance, through yfinance, without a key or plan: the grades of companies listed in the United States.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The grades per ticker, indexed by date and grading company.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NKE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-10-01",
            end_date="2025-12-31",
        )

        toolkit.get_stock_grades()
        ```

        Which returns:

        |            |                       | Previous Grade   | New Grade      | Action   |
        |:-----------|:----------------------|:-----------------|:---------------|:---------|
        | 2025-10-01 | Barclays              | Equal Weight     | Equal Weight   | Maintain |
        | 2025-10-01 | JP Morgan             | Overweight       | Overweight     | Maintain |
        | 2025-10-01 | Morgan Stanley        | Equal Weight     | Equal Weight   | Maintain |
        | 2025-10-01 | Needham               | Buy              | Buy            | Maintain |
        | 2025-10-01 | Piper Sandler         | Overweight       | Overweight     | Maintain |
        | 2025-10-01 | Stifel                | Hold             | Hold           | Maintain |
        | 2025-10-01 | Telsey Advisory Group | Market Perform   | Market Perform | Maintain |
        | 2025-10-01 | Truist Securities     | Buy              | Buy            | Maintain |
        | 2025-10-02 | Keybanc               | Sector Weight    | Overweight     | Upgrade  |
        | 2025-11-13 | Wells Fargo           | Equal Weight     | Overweight     | Upgrade  |
        | 2025-12-09 | Citigroup             | Neutral          | Neutral        | Maintain |
        | 2025-12-10 | Telsey Advisory Group | Market Perform   | Market Perform | Maintain |
        | 2025-12-12 | BTIG                  | Buy              | Buy            | Maintain |
        | 2025-12-19 | B of A Securities     | Buy              | Buy            | Maintain |
        | 2025-12-19 | Barclays              | Equal Weight     | Equal Weight   | Maintain |
        | 2025-12-19 | Bernstein             | Outperform       | Outperform     | Maintain |
        | 2025-12-19 | Citigroup             | Neutral          | Neutral        | Maintain |
        | 2025-12-19 | Goldman Sachs         | Buy              | Buy            | Maintain |
        | 2025-12-19 | Guggenheim            | Buy              | Buy            | Maintain |
        | 2025-12-19 | Needham               | Buy              | Buy            | Maintain |
        | 2025-12-19 | Piper Sandler         | Overweight       | Overweight     | Maintain |
        | 2025-12-19 | Stifel                | Hold             | Hold           | Maintain |
        | 2025-12-19 | Telsey Advisory Group | Market Perform   | Market Perform | Maintain |
        | 2025-12-19 | Truist Securities     | Buy              | Buy            | Maintain |
        | 2025-12-19 | UBS                   | Neutral          | Neutral        | Maintain |
        | 2025-12-19 | Wells Fargo           | Overweight       | Overweight     | Maintain |
        """
        self._stock_grades, self._invalid_tickers = self._collect_or_complete(
            dataset="stock_grades",
            stored=self._stock_grades,
            overwrite=overwrite,
            ticker_axis=ticker_model.TICKER_ON_INDEX,
            collector=lambda: self._collect_per_ticker(
                dataset="stock_grades",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={"start_date": self._start_date, "end_date": self._end_date},
                collector=lambda tickers: _get_stock_grades(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
                report_missing=False,
            )[0],
            retrieve=lambda ticker: yfinance_model.get_stock_grades(
                ticker, self._start_date, self._end_date
            ),
        )

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._stock_grades.empty:
            return self._stock_grades.loc[self._tickers[0]]

        return self._stock_grades

    def get_price_targets(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the analysts' price targets of each company and the measures they are read with.

        A price target is the share price an analyst expects in about twelve months. The consensus target relative to
        today's price shows how much upside analysts see, the range of the targets how much they disagree, and the
        change in the average target whether they have been raising or cutting their targets.

        Financial Modeling Prep publishes the current targets, and the measures read from them are:

        - Target Consensus, Target Median, Target High and Target Low: the current targets.
        - Price: the latest traded share price (the quote).
        - Upside: Target Consensus / Price − 1.
        - Dispersion: (Target High − Target Low) / Target Consensus. Dispersion in analysts' forecasts is a measure of
          disagreement, studied for earnings forecasts by Diether, Malloy and Scherbina (2002).
        - Revision Momentum: Last Quarter Average / Last Year Average − 1, positive when the targets published over
          the last quarter are higher than those of the last year.
        - Latest Target Date and Days Since Latest Target: the date of the most recent target and the calendar days
          since. The consensus is made of every analyst's current target, so when no target was published for a while
          it can be months old; the Last Month and Last Quarter Count and Average are the recent consensus.
        - Last Month, Last Quarter, Last Year and All Time Count and Average: the number of targets published in each
          window and their average.

        The targets are today's, whatever the Toolkit's dates. The targets as they were published over time come from
        the price target history.

        Upside is the consensus target over today's price, minus one, so a positive value means analysts expect a gain
        from today's quote. Dispersion is the range of targets over the consensus, where a wide range means the analysts
        disagree, and Revision Momentum compares the last quarter's average target with the last year's, so a positive
        value means targets have been raised. The Latest Target Date shows how old the consensus is, since it can rest
        on targets that are months old.

        Also known as: analyst price target, consensus price target, target upside, stale
        price targets.

        For more information, see the following paper:

        - Diether, K. B., Malloy, C. J., and Scherbina, A. (2002). "Differences of Opinion and the Cross Section of
          Stock Returns." The Journal of Finance, 57(5), 2113-2141.

        Data source:
        - FinancialModelingPrep, Price Target Consensus (price-target-consensus):
          https://site.financialmodelingprep.com/developer/docs/stable/price-target-consensus
        - FinancialModelingPrep, Price Target Summary (price-target-summary):
          https://site.financialmodelingprep.com/developer/docs/stable/price-target-summary
        - FinancialModelingPrep, Price Target News (price-target-news):
          https://site.financialmodelingprep.com/developer/docs/stable/price-target-news
        - FinancialModelingPrep, Stock Quote (quote): https://site.financialmodelingprep.com/developer/docs/stable/quote
        - Yahoo Finance, through yfinance, without a key or plan: the current targets, and for companies listed in the
          United States the number and average per window.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The price targets and their measures with a column per ticker.
            Upside, Dispersion and Revision Momentum are decimals (0.05 is 5%), the Latest
            Target Date is text (YYYY-MM-DD).

        Notes:
            A window without published targets has no average (NaN). The targets are those
            of the analysts covered by Financial Modeling Prep, so they can differ from
            other data providers' consensus.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "NVDA", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_price_targets()
        ```

        Which returns:

        |                          | AAPL       | NVDA       | MSFT       |
        |:-------------------------|:-----------|:-----------|:-----------|
        | Target Consensus         | 341.03     | 252.63     | 617.97     |
        | Target Median            | 352.5      | 230.0      | 630.0      |
        | Target High              | 400.0      | 465.0      | 750.0      |
        | Target Low               | 245.0      | 78.0       | 440.0      |
        | Price                    | 354.05     | 129.86     | 476.88     |
        | Upside                   | -0.0368    | 0.9454     | 0.2959     |
        | Dispersion               | 0.4545     | 1.5319     | 0.5016     |
        | Revision Momentum        | 0.0702     | -0.1827    | 0.0795     |
        | Latest Target Date       | 2026-11-04 | 2026-12-07 | 2026-12-08 |
        | Days Since Latest Target | 35.0       | 2.0        | 1.0        |
        | Last Month Count         | 0.0        | 28.0       | 4.0        |
        | Last Month Average       |            | 233.71     | 647.5      |
        | Last Quarter Count       | 17.0       | 32.0       | 39.0       |
        | Last Quarter Average     | 354.29     | 238.41     | 632.64     |
        | Last Year Count          | 59.0       | 97.0       | 101.0      |
        | Last Year Average        | 331.04     | 291.7      | 586.06     |
        | All Time Count           | 277.0      | 371.0      | 310.0      |
        | All Time Average         | 240.05     | 159.08     | 472.93     |
        """
        self._price_targets, self._invalid_tickers = self._collect_or_complete(
            dataset="price_targets",
            stored=self._price_targets,
            overwrite=overwrite,
            ticker_axis=ticker_model.TICKER_ON_COLUMNS,
            collector=lambda: self._collect_per_ticker(
                dataset="price_targets",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                collector=lambda tickers: _get_price_targets(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
                report_missing=False,
            )[0],
            retrieve=yfinance_model.get_price_targets,
        )

        self._remove_invalid()

        if self._price_targets.empty:
            return self._price_targets

        quote = self.get_quote()
        prices = (
            quote.loc["Price"]
            if isinstance(quote, pd.DataFrame) and "Price" in quote.index
            else pd.Series(dtype=float)
        )

        return apply_rounding(
            _add_price_target_metrics(
                # The targets are prices, in the currency of the quote's price.
                self._convert_at_latest_rate(
                    self._price_targets,
                    [
                        row
                        for row in self._price_targets.index
                        if str(row).startswith("Target ")
                        or str(row).endswith(" Average")
                    ],
                ),
                prices,
            ),
            rounding if rounding is not None else self._rounding,
        )

    def get_price_target_history(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get every price target analysts published for each company.

        Every price target is a dated forecast of the share price about a year ahead. Financial Modeling Prep lists
        every target analysts published per date and analyst company: the target (adjusted for stock splits), the
        share price when it was published and the upside it implied at that moment, and the analyst company's previous
        target with the change. Following the targets over time shows how analysts revise their expectations, and
        unlike today's consensus each row only uses what was known on its date.

        A previous target is the analyst company's target before this one, when it published one in the year before: a
        price target looks about a year ahead, so an older one no longer stands. Without one, the target is new
        coverage (an initiation, or a company returning after more than a year). The target change is the price target
        over the previous target, minus one.

        The targets cover the Toolkit's start and end date; the previous targets are looked up over the year before
        the start date as well.

        The price target history lists every target an analyst published, with the share price on that date and the
        upside it implied then, so each row is a revision as it happened. A positive target change means the analyst
        raised its target over its own previous one, and a missing previous target means new coverage rather than an
        unchanged view, so count those rows separately. Upside is measured against the share price on the publication
        date, not today's quote, so compare a target with the price it was set against rather than with the current
        price.

        Also known as: price target changes, analyst target revisions, price target news.

        Data source:
        - FinancialModelingPrep, Price Target News (price-target-news):
          https://site.financialmodelingprep.com/developer/docs/stable/price-target-news
        - Yahoo Finance, through yfinance, without a key or plan: the targets of companies listed in the United States,
          adjusted for the stock splits since, with the closing price of the trading day before.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The price targets per ticker, indexed by date and analyst company,
            with the Price Target, the Price When Posted, the Implied Upside
            (Price Target / Price When Posted − 1, a decimal), the Previous Target, the
            Previous Date (text, YYYY-MM-DD) and the Target Change (a decimal).

        Notes:
            The targets come from the news articles that report them. A target reported by
            several publishers on the same day is kept once; a change of target that no
            article reported is missing, so the previous target can be older than the
            company's last change. The news sometimes lists a target under another analyst
            company than the article names; such a target is credited to the company the
            article's title names, or dropped when the article already lists that company.

            Previous Target and Previous Date hold the previous target, and Target Change is Price Target / Previous
            Target − 1.

            The median of the latest target per company over a window against the same companies' previous targets
            follows from these columns, e.g. with history.loc["2026-11-09":].groupby(level="Analyst Company").last().

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-11-01",
            end_date="2025-11-30",
        )

        toolkit.get_price_target_history(
            show_columns=["Price Target", "Implied Upside", "Previous Target", "Target Change"]
        )
        ```

        Which returns:

        | Date       | Analyst Company      |   Price Target |   Implied Upside |   Previous Target |   Target Change |
        |:-----------|:---------------------|---------------:|-----------------:|------------------:|----------------:|
        | 2025-11-03 | Loop Capital Markets |            350 |           0.7285 |               250 |          0.4    |
        | 2025-11-14 | Wells Fargo          |            265 |           0.4208 |                   |                 |
        | 2025-11-20 | Barclays             |            275 |           0.4163 |               240 |          0.1458 |
        | 2025-11-20 | Bernstein            |            275 |           0.4744 |                   |                 |
        | 2025-11-20 | Deutsche Bank        |            215 |           0.1527 |               140 |          0.5357 |
        | 2025-11-20 | Evercore ISI         |            352 |           0.9067 |               261 |          0.3487 |
        | 2025-11-20 | Jefferies            |            250 |           0.2814 |               220 |          0.1364 |
        | 2025-11-20 | KeyBanc              |            275 |           0.4477 |               190 |          0.4474 |
        | 2025-11-20 | Mizuho Securities    |            245 |           0.3271 |               235 |          0.0426 |
        | 2025-11-20 | Morgan Stanley       |            235 |           0.2599 |               210 |          0.119  |
        | 2025-11-20 | Raymond James        |            272 |           0.5058 |               150 |          0.8133 |
        | 2025-11-20 | Robert W. Baird      |            275 |           0.4744 |               225 |          0.2222 |
        | 2025-11-20 | Susquehanna          |            250 |           0.3403 |                   |                 |
        """
        self._price_target_history, self._invalid_tickers = self._collect_or_complete(
            dataset="price_target_history",
            stored=self._price_target_history,
            overwrite=overwrite,
            ticker_axis=ticker_model.TICKER_ON_INDEX,
            collector=lambda: self._collect_per_ticker(
                dataset="price_target_history",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                parameters={"start_date": self._start_date, "end_date": self._end_date},
                collector=lambda tickers: _get_price_target_history(
                    tickers=tickers,
                    api_key=self._api_key,
                    start_date=self._start_date,
                    end_date=self._end_date,
                    user_subscription=self._fmp_plan,
                ),
                report_missing=False,
            )[0],
            retrieve=lambda ticker: yfinance_model.get_price_target_history(
                ticker, self._start_date, self._end_date
            ),
        )

        price_target_history = apply_rounding(
            self._price_target_history,
            rounding if rounding is not None else self._rounding,
        )

        self._remove_invalid()

        if len(self._tickers) == 1 and not price_target_history.empty:
            return price_target_history.loc[self._tickers[0]]

        return price_target_history

    def get_analyst_recommendations(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get how many analysts recommend each company as a strong buy, buy, hold, sell or strong sell, per month.

        Analyst recommendations rate the companies analysts follow as a strong buy, buy, hold, sell or strong sell.
        Financial Modeling Prep counts these recommendations per company and month, with the number of analysts, the
        share of them recommending a (strong) buy and the mean recommendation on the conventional scale from 1 (strong
        buy) to 5 (strong sell), as used by I/B/E/S and Zacks. A falling mean recommendation means analysts are turning
        more positive; changes in consensus recommendations predict returns (Jegadeesh, Kim, Krische and Lee, 2004).

        The counts cover the Toolkit's start and end date.

        A falling Mean Recommendation means the average view has become more positive, and the Buy Share is the fraction
        of analysts rating buy or strong buy. Read a move in the mean against the number of analysts behind it, because
        a month with few analysts can shift the mean on one rating, and the Buy Share is blank in a month without
        analysts.

        Also known as: buy/hold/sell ratings, recommendation trends.

        For more information, see the following papers:

        - Barber, B., Lehavy, R., McNichols, M., and Trueman, B. (2001). "Can Investors Profit from the Prophets? Security
          Analyst Recommendations and Stock Returns." Journal of Finance, 56(2), 531-563.
        - Jegadeesh, N., Kim, J., Krische, S. D., and Lee, C. M. C. (2004). "Analyzing the Analysts: When Do
          Recommendations Add Value?" The Journal of Finance, 59(3), 1083-1124.

        Data source:
        - FinancialModelingPrep, Historical Stock Grades (grades-historical):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-grades
        - Yahoo Finance, through yfinance, without a key or plan: the latest four months.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The recommendations per ticker, indexed by month, with the Strong
            Buy, Buy, Hold, Sell and Strong Sell counts, the number of Analysts, the Buy
            Share (a decimal) and the Mean Recommendation.

        Notes:
            The mean recommendation is (1 × Strong Buy + 2 × Buy + 3 × Hold + 4 × Sell +
            5 × Strong Sell) / Analysts. The individual grade changes behind the counts come
            from the stock grades.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-07-01",
            end_date="2025-12-31",
        )

        toolkit.get_analyst_recommendations()
        ```

        Which returns:

        |      | Date       |   Strong Buy |   Buy |   Hold |   Sell |   Strong Sell |   Analysts |   Buy Share |   Mean Recommendation |
        |:-----|:-----------|-------------:|------:|-------:|-------:|--------------:|-----------:|------------:|----------------------:|
        | AAPL | 2025-07-01 |            6 |    23 |     18 |      2 |             1 |         50 |      0.58   |                2.38   |
        | AAPL | 2025-08-01 |            5 |    23 |     15 |      1 |             1 |         45 |      0.6222 |                2.3333 |
        | AAPL | 2025-09-01 |            5 |    23 |     15 |      1 |             3 |         47 |      0.5957 |                2.4468 |
        | AAPL | 2025-10-01 |            6 |    24 |     15 |      2 |             3 |         50 |      0.6    |                2.44   |
        | AAPL | 2025-11-01 |            5 |    24 |     15 |      1 |             3 |         48 |      0.6042 |                2.4375 |
        | AAPL | 2025-12-01 |            5 |    24 |     15 |      1 |             3 |         48 |      0.6042 |                2.4375 |
        | NVDA | 2025-07-01 |           12 |    49 |      7 |      1 |             0 |         69 |      0.8841 |                1.9565 |
        | NVDA | 2025-08-01 |           11 |    49 |      6 |      1 |             1 |         68 |      0.8824 |                2      |
        | NVDA | 2025-09-01 |           11 |    48 |      6 |      1 |             0 |         66 |      0.8939 |                1.9545 |
        | NVDA | 2025-10-01 |           11 |    49 |      5 |      1 |             0 |         66 |      0.9091 |                1.9394 |
        | NVDA | 2025-11-01 |           11 |    50 |      4 |      1 |             0 |         66 |      0.9242 |                1.9242 |
        | NVDA | 2025-12-01 |           11 |    49 |      3 |      1 |             0 |         64 |      0.9375 |                1.9062 |
        """
        self._analyst_recommendations, self._invalid_tickers = (
            self._collect_or_complete(
                dataset="analyst_recommendations",
                stored=self._analyst_recommendations,
                overwrite=overwrite,
                ticker_axis=ticker_model.TICKER_ON_INDEX,
                collector=lambda: self._collect_per_ticker(
                    dataset="analyst_recommendations",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_analyst_recommendations(
                        tickers=tickers,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        user_subscription=self._fmp_plan,
                    ),
                    report_missing=False,
                )[0],
                retrieve=lambda ticker: yfinance_model.get_analyst_recommendations(
                    ticker, self._start_date, self._end_date
                ),
            )
        )

        analyst_recommendations = apply_rounding(
            self._analyst_recommendations,
            rounding if rounding is not None else self._rounding,
        )

        self._remove_invalid()

        if len(self._tickers) == 1 and not analyst_recommendations.empty:
            return analyst_recommendations.loc[self._tickers[0]]

        return analyst_recommendations

    def get_analyst_consensus(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get how many analysts recommend each company as a strong buy, buy, hold, sell or strong sell today, and the
        consensus of those recommendations.

        The analyst consensus sums up the recommendations of the analysts who follow a company, each a strong buy, buy,
        hold, sell or strong sell. Next to today's counts come the number of analysts, the share of them recommending a
        (strong) buy, the mean recommendation on the conventional scale from 1 (strong buy) to 5 (strong sell), as used
        by I/B/E/S and Zacks, and the consensus Financial Modeling Prep draws from the counts (such as "Buy"). Analysts'
        recommendations, and the changes in them, predict returns (Womack, 1996; Barber, Lehavy, McNichols and Trueman,
        2001).

        The consensus is today's, whatever the Toolkit's dates; the analyst recommendations give the counts per
        month.

        The formula is as follows:

        - Analysts = Strong Buy + Buy + Hold + Sell + Strong Sell
        - Buy Share = (Strong Buy + Buy) / Analysts
        - Mean Recommendation = (1 * Strong Buy + 2 * Buy + 3 * Hold + 4 * Sell + 5 * Strong Sell) / Analysts

        The consensus label is FMP's summary of the same counts and not a second, independent opinion, so read it with
        the counts behind it. Because it is a single snapshot, read it against the monthly counts in the analyst
        recommendations to see whether the view has moved.

        Also known as: consensus rating, street consensus.

        For more information, see the following papers:

        - Womack, K. L. (1996). "Do Brokerage Analysts' Recommendations Have Investment Value?" The Journal of
          Finance, 51(1), 137-167.
        - Barber, B., Lehavy, R., McNichols, M., and Trueman, B. (2001). "Can Investors Profit from the Prophets? Security
          Analyst Recommendations and Stock Returns." Journal of Finance, 56(2), 531-563.

        Data source:
        - FinancialModelingPrep, Stock Grades Summary (grades-consensus):
          https://site.financialmodelingprep.com/developer/docs/stable/grades-summary
        - Yahoo Finance, through yfinance, without a key or plan.

        Args:
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Strong Buy, Buy, Hold, Sell and Strong Sell counts, the number of Analysts, the Buy
            Share (a decimal), the Mean Recommendation and the Consensus (rows) per ticker (columns).

        Notes:
            The counts are those of the analysts covered by Financial Modeling Prep, so they can differ from other
            data providers' counts. A company without analyst coverage returns no data
            and stays among the Toolkit's tickers.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "NVDA", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-01-01",
            end_date="2026-11-30",
        )

        toolkit.get_analyst_consensus()
        ```

        Which returns:

        |                     | AAPL   | NVDA   | MSFT   |
        |:--------------------|:-------|:-------|:-------|
        | Strong Buy          | 1.0    | 2.0    | 0.0    |
        | Buy                 | 70.0   | 53.0   | 68.0   |
        | Hold                | 32.0   | 24.0   | 15.0   |
        | Sell                | 9.0    | 3.0    | 0.0    |
        | Strong Sell         | 0.0    | 0.0    | 0.0    |
        | Analysts            | 112.0  | 82.0   | 83.0   |
        | Buy Share           | 0.6339 | 0.6707 | 0.8193 |
        | Mean Recommendation | 2.4375 | 2.3415 | 2.1807 |
        | Consensus           | Buy    | Buy    | Buy    |
        """
        self._analyst_consensus, _ = self._collect_or_complete(
            dataset="analyst_consensus",
            stored=self._analyst_consensus,
            overwrite=overwrite,
            ticker_axis=ticker_model.TICKER_ON_COLUMNS,
            collector=lambda: self._collect_per_ticker(
                dataset="analyst_consensus",
                tickers=self._tickers,
                ticker_axis=ticker_model.TICKER_ON_COLUMNS,
                collector=lambda tickers: _get_analyst_consensus(
                    tickers=tickers,
                    api_key=self._api_key,
                    user_subscription=self._fmp_plan,
                ),
                report_missing=False,
            )[0],
            retrieve=yfinance_model.get_analyst_consensus,
        )

        return apply_rounding(
            self._analyst_consensus,
            rounding if rounding is not None else self._rounding,
        )

    def _collect_or_complete(  # noqa: PLR0913
        self,
        dataset: str,
        stored: pd.DataFrame,
        overwrite: bool,
        ticker_axis: str,
        collector: Callable[[], pd.DataFrame],
        retrieve: Callable[[str], pd.DataFrame | pd.Series | None],
        report_missing: bool = True,
        report_refusals: bool = False,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Collect a dataset from Financial Modeling Prep, and from Yahoo Finance for the tickers it has none
        of (no key, or a plan without them), once per instance. The tickers Yahoo Finance did not answer
        for are asked for again on the next call.

        Args:
            dataset (str): The name of the dataset, such as "price_targets".
            stored (pd.DataFrame): What was collected before, empty if nothing was.
            overwrite (bool): Whether to collect it again.
            ticker_axis (str): Whether the ticker is on the columns or the index, see `ticker_model`.
            collector (Callable[[], pd.DataFrame]): Retrieves the tickers from Financial Modeling Prep.
            retrieve (Callable[[str], pd.DataFrame | pd.Series | None]): Retrieves a ticker from Yahoo
                Finance, None when it could not be reached.
            report_missing (bool): Whether to name the tickers neither source has data for. Defaults to
                True.
            report_refusals (bool): Whether to say why Financial Modeling Prep has no data for the tickers
                Yahoo Finance has less of as well. Defaults to False.

        Returns:
            tuple[pd.DataFrame, list[str]]: The data and the tickers without any.
        """
        label = dataset.replace("_", " ")
        on_index = ticker_axis == ticker_model.TICKER_ON_INDEX
        unanswered = self._unanswered_events.pop(dataset, None)
        held_errors: list = []

        if not stored.empty and not overwrite:
            if not unanswered:
                return stored, []
            data, missing = stored, unanswered
        else:
            data = pd.DataFrame()
            if self._api_key and self._enforce_source != "YahooFinance":
                with hold_errors() as held_errors:
                    data = collector()
            found = data.index.get_level_values(0) if on_index else data.columns
            missing = [ticker for ticker in self._tickers if ticker not in found]

        if missing and self._enforce_source == "FinancialModelingPrep":
            report_held_errors(held_errors, missing)
            if not self._api_key:
                self._missing_api_key_message()
                return data, []
            if report_missing:
                logger.warning(
                    "No %s data is available for %s.", label, ", ".join(missing)
                )
            return data, missing

        # A ticker that failed altogether is left out of the results, so each names its ticker.
        views = dict(
            run_in_parallel(
                lambda ticker: (ticker, retrieve(ticker)),
                [(ticker,) for ticker in missing],
            )
        )
        unreachable = [ticker for ticker in missing if views.get(ticker) is None]
        parts = {
            ticker: view
            for ticker, view in views.items()
            if view is not None and not view.empty
        }
        # A table that has columns but no rows has data on other dates only.
        other_dates = [
            ticker
            for ticker, view in views.items()
            if isinstance(view, pd.DataFrame) and view.empty and len(view.columns)
        ]
        without_data = [
            ticker
            for ticker in missing
            if ticker not in [*parts, *unreachable, *other_dates]
        ]
        report_held_errors(
            held_errors,
            (
                missing
                if report_refusals
                else unreachable + (without_data if report_missing else [])
            ),
        )

        if without_data and report_missing:
            logger.warning(
                "No %s data is available for %s.", label, ", ".join(without_data)
            )
        if other_dates:
            logger.warning(
                "No %s data is available for %s between %s and %s from Yahoo Finance%s.",
                label,
                ", ".join(other_dates),
                self._start_date,
                self._end_date,
                (
                    ", which has the latest four months only"
                    if dataset == "analyst_recommendations"
                    else ""
                ),
            )
        if unreachable:
            self._unanswered_events[dataset] = unreachable
            logger.warning(
                "Yahoo Finance could not be reached for the %s of %s.",
                label,
                ", ".join(unreachable),
                extra=logger_model.QUALIFIES_ANSWER,
            )
        if not parts:
            return data, without_data

        axis = 0 if on_index else 1
        combined = pd.concat(parts, axis=axis)
        if not data.empty:
            combined = pd.concat([data, combined], axis=axis)
        found = combined.index.get_level_values(0) if on_index else combined.columns
        # In the order of the tickers.
        in_order = [ticker for ticker in self._tickers if ticker in found]

        return (
            (
                pd.concat({ticker: combined.loc[ticker] for ticker in in_order})
                if on_index
                else combined[in_order]
            ),
            without_data,
        )

    def _collect_fund_data(
        self, dataset: str, overwrite: bool = False
    ) -> pd.DataFrame | None:
        """
        Collect a fund dataset of the tickers, once per instance. `toolkit.etf` presents them (the
        holdings, the information, the country weightings and the sector weightings) and builds its
        analyses on them.

        Financial Modeling Prep has all of them. Yahoo Finance has the information, the sector
        weightings and the ten largest holdings as well, for the funds without a key or plan.

        Args:
            dataset (str): The dataset: holdings, largest_holdings (the holdings, or the ten largest of
                the funds without them), holders (the funds that hold each ticker), information,
                country_weightings or sector_weightings.
            overwrite (bool, optional): Whether to collect the dataset again. Defaults to False.

        Returns:
            pd.DataFrame | None: The holdings per fund and asset, or the other datasets with a
            column per fund. None without an API key for the datasets that need one.
        """
        attribute = f"_etf_{dataset}"
        retrieve = {
            "information": yfinance_model.get_fund_information,
            "sector_weightings": yfinance_model.get_fund_sectors,
            "largest_holdings": yfinance_model.get_fund_holdings,
        }.get(dataset)

        if retrieve is None:
            if not self._api_key:
                self._missing_api_key_message()
                return None
            if getattr(self, attribute).empty or overwrite:
                setattr(self, attribute, self._collect_fund_data_with_key(dataset))
            return getattr(self, attribute)

        is_holdings = dataset == "largest_holdings"
        data, _ = self._collect_or_complete(
            dataset="fund_holdings" if is_holdings else f"fund_{dataset}",
            stored=getattr(self, attribute),
            overwrite=overwrite,
            ticker_axis=(
                ticker_model.TICKER_ON_INDEX
                if is_holdings
                else ticker_model.TICKER_ON_COLUMNS
            ),
            collector=lambda: (
                self._collect_all_holdings(overwrite)
                if is_holdings
                else self._collect_fund_data_with_key(dataset, report_missing=False)
            ),
            retrieve=retrieve,
            # Not every ticker is a fund, and the caller names the funds without weightings.
            report_missing=is_holdings,
            report_refusals=is_holdings,
        )
        setattr(self, attribute, data)

        if is_holdings and not data.empty:
            complete = (
                []
                if self._etf_holdings.empty
                else self._etf_holdings.index.get_level_values(0)
            )
            largest = [
                fund
                for fund in data.index.get_level_values(0).unique()
                if fund not in complete
            ]
            if largest:
                logger.warning(
                    "Only the ten largest holdings of %s are available, from Yahoo Finance. Financial "
                    "Modeling Prep has all of them, with an API key and a plan that includes them.",
                    ", ".join(largest),
                    extra=logger_model.QUALIFIES_ANSWER,
                )

        return data

    def _collect_all_holdings(self, overwrite: bool = False) -> pd.DataFrame:
        """The holdings of the funds from Financial Modeling Prep, kept for the analyses of all of them."""
        if self._etf_holdings.empty or overwrite:
            self._etf_holdings = self._collect_fund_data_with_key(
                "holdings", report_missing=False
            )

        return self._etf_holdings

    def _collect_fund_data_with_key(
        self, dataset: str, report_missing: bool = True
    ) -> pd.DataFrame:
        """A fund dataset from Financial Modeling Prep, see `_collect_fund_data`."""
        # The holdings have a row per asset of every fund, the other datasets a column per fund.
        collector, ticker_axis = {
            "holdings": (_get_etf_holdings, ticker_model.TICKER_ON_INDEX),
            "holders": (_get_etf_asset_exposure, ticker_model.TICKER_ON_INDEX),
            "information": (_get_etf_information, ticker_model.TICKER_ON_COLUMNS),
            "country_weightings": (
                _get_etf_country_weightings,
                ticker_model.TICKER_ON_COLUMNS,
            ),
            "sector_weightings": (
                _get_etf_sector_weightings,
                ticker_model.TICKER_ON_COLUMNS,
            ),
        }[dataset]
        # Not every ticker is a fund, so a ticker without fund data is not invalid.
        data, _ = self._collect_per_ticker(
            dataset=f"etf_{dataset}",
            tickers=self._tickers,
            ticker_axis=ticker_axis,
            collector=lambda tickers: collector(
                tickers=tickers,
                api_key=self._api_key,
                user_subscription=self._fmp_plan,
            ),
            report_missing=report_missing,
        )

        return data

    def get_earnings_call_transcripts(
        self,
        latest: bool = True,
        fiscal_period: str | None = None,
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the earnings call transcripts of each company: the full text of the call, with management's prepared
        remarks followed by the questions of analysts and the answers.

        An earnings call transcript is the full text of the call a company holds along with its results, in which
        management presents the quarter and answers the questions of analysts: management's prepared remarks followed by
        the questions and the answers. Transcripts explain the numbers in the financial statements in management's own
        words, and with that are an input for text analysis and AI models, e.g. to track sentiment, guidance or
        recurring themes over time.

        By default only the most recent transcript is retrieved. With a fiscal period (e.g. 2025Q4) it is the call of
        that fiscal quarter, and beyond the latest it is every transcript between the Toolkit's start and end date.

        A transcript is the full text of a call as management and the analysts said it, so it is a record of what was
        said, not a figure, and a word or theme count is only meaningful against the same company's earlier calls.

        Also known as: earnings call, conference call transcript, earnings transcript.

        Data source:
        - FinancialModelingPrep, Search Transcripts (earning-call-transcript):
          https://site.financialmodelingprep.com/developer/docs/stable/search-transcripts
        - FinancialModelingPrep, Transcripts Dates By Symbol (earning-call-transcript-dates):
          https://site.financialmodelingprep.com/developer/docs/stable/transcripts-dates-by-symbol

        Args:
            latest (bool): Whether to only retrieve the most recent transcript. When False,
                every transcript between the start_date and end_date is retrieved. Defaults to True.
            fiscal_period (str | None): The fiscal quarter of the call to retrieve, written as
                "2025Q4" (or "2025-Q4", "Q4 2025"). It is the company's own fiscal year, which
                differs from the calendar year for e.g. Apple and Microsoft. Takes precedence
                over latest. Defaults to None.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The date and transcript per ticker, indexed by fiscal period.

        Notes:
            - A transcript is long (often 40,000 to 60,000 characters) and every quarter is a separate request. A
              fiscal period without a transcript is logged together with the most recent periods that do have one.
              Each transcript is cached on its own, since a published transcript does not change, so a quarter is only
              retrieved once.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        transcripts = toolkit.get_earnings_call_transcripts(fiscal_period="2025Q4")

        transcripts["Transcript"].str[:80]
        ```

        Which returns:

        | Fiscal Period   | Transcript                                                                       |
        |:----------------|:---------------------------------------------------------------------------------|
        | 2025Q4          | Christa: Good afternoon. My name is Christa, and I will be your conference opera |
        """
        if not self._api_key:
            self._missing_api_key_message()
            return None

        if (
            self._earnings_call_transcripts.empty
            or overwrite
            or self._earnings_call_transcripts_selection != (latest, fiscal_period)
        ):
            self._earnings_call_transcripts, self._invalid_tickers = (
                self._collect_per_ticker(
                    dataset="earnings_call_transcripts_selection",
                    tickers=self._tickers,
                    ticker_axis=ticker_model.TICKER_ON_INDEX,
                    parameters={
                        "latest": latest,
                        "fiscal_period": fiscal_period,
                        "start_date": self._start_date,
                        "end_date": self._end_date,
                    },
                    collector=lambda tickers: _get_earnings_call_transcripts(
                        tickers=tickers,
                        api_key=self._api_key,
                        start_date=self._start_date,
                        end_date=self._end_date,
                        latest=latest,
                        user_subscription=self._fmp_plan,
                        fiscal_period=fiscal_period,
                    ),
                )
            )
            self._earnings_call_transcripts_selection = (latest, fiscal_period)

        self._remove_invalid()

        if len(self._tickers) == 1 and not self._earnings_call_transcripts.empty:
            return self._earnings_call_transcripts.loc[self._tickers[0]]

        return self._earnings_call_transcripts

    def get_historical_statistics(self, show_columns: str | list[str] | None = None):
        """
        Get statistics about each ticker's historical data, such as its currency, exchange and first trading date.

        Historical statistics describe where and how a ticker trades: the currency it is denoted in, the exchange it
        is listed on and its time zone, the type of instrument and the date it was first traded. They help to
        compare tickers listed on different exchanges and in different currencies.

        The historical statistics are listing facts about a ticker, such as its currency, exchange, time zone,
        instrument type and first trading date, and not measurements of its prices. The currency is the one the prices
        are quoted in, so it is what the currency conversions of the other data use. Read the first trading date before
        using a long history, because a ticker that began trading recently has a short record whatever the Toolkit's
        start date.

        Also known as: listing details, instrument information, exchange and currency.

        Data source:
        - Yahoo Finance, history metadata (`Ticker.get_history_metadata`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_history_metadata.html
        - FinancialModelingPrep, Company Profile Data (profile):
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the statistics for each ticker.

        Notes:
            - The rows are: Currency (the currency the instrument is denoted in), Symbol, Exchange Name (the exchange
              the instrument is listed on), Instrument Type, First Trade Date (the date the instrument was first
              traded), Regular Market Time (the time the instrument is traded), GMT Offset, Timezone (the timezone the
              instrument is traded in) and Exchange Timezone Name (the name of that timezone).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ASML.AS", "ASML"],
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_historical_statistics().loc[
            ["Currency", "Exchange Name", "Instrument Type", "First Trade Date", "Exchange Timezone Name"]
        ]
        ```

        Which returns:

        |                        | ASML.AS          | ASML             |
        |:-----------------------|:-----------------|:-----------------|
        | Currency               | EUR              | USD              |
        | Exchange Name          | AMS              | NMS              |
        | Instrument Type        | EQUITY           | EQUITY           |
        | First Trade Date       | 1998-07-20       | 1995-03-15       |
        | Exchange Timezone Name | Europe/Amsterdam | America/New_York |
        """

        if self._historical_statistics.empty:
            self._historical_statistics, _ = _get_historical_statistics(
                tickers=self._tickers,
                api_key=self._api_key if self._api_key is not None else None,
            )

        if len(self._tickers) == 1 and not self._historical_statistics.empty:
            return self._historical_statistics[self._tickers[0]]

        return self._historical_statistics

    @transform_result
    def get_treasury_data(
        self,
        enforce_source: str | None = None,
        period: str = "daily",
        risk_free_rate: str | None = None,
        fill_nan: bool = True,
        divide_ohlc_by: int | float | None = 100,
        rounding: int | None = None,
        show_errors: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Retrieve daily, weekly, monthly, quarterly or yearly US Treasury yields for four maturities, 13 weeks, 5
        years, 10 years and 30 years, from FinancialModelingPrep or YahooFinance.

        US Treasury yields are the interest rates the United States government pays on its debt. Four maturities are
        covered, 13 weeks, 5 years, 10 years and 30 years, from Financial Modeling Prep or Yahoo Finance. With the
        default division by 100 the yields are decimals (0.042 is 4.2%).

        A week, month, quarter or year holds the first (Open), highest, lowest and last (Close) yield of the period.
        The risk free rate the Performance, Risk and Models modules use for such a period is instead the average of
        the daily yields within it, which approximates what a holder earned over the period rather than where the
        yield happened to close at its end.

        A higher yield means new buyers of the debt earn more and that discounting at this rate is higher, and a yield's
        change is read against the same maturity's earlier values. The periodic rows hold the open, high, low and close
        yield of each week, month, quarter or year, and the risk free rate the models use is the average of the daily
        yields in the period, not its close.

        Also known as: US Treasury yields, Treasury rates.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            period (str): The interval at which the treasury data should be returned. Options are: "daily"
                (daily data), "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to "daily".
            fill_nan (bool): Defines whether to forward fill NaN values. This defaults
            to True to prevent holes in the dataset. This is especially relevant for
            technical indicators.
            risk_free_rate (str | None, optional): One maturity to return. Options are: "13w" (13-week
                Treasury bill), "5y" (5-year Treasury note), "10y" (10-year Treasury note), "30y" (30-year
                Treasury bond). Defaults to None, which returns all four. The Toolkit's own risk free rate
                stays the maturity set on the Toolkit either way.
            divide_ohlc_by (int | float | None, optional): A value to divide the yields by. Treasury
                yields are published in percent, so this defaults to 100 to return decimals.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding set on the Toolkit.
            show_errors (bool, optional): Whether to report retrieval errors. Defaults to False.
            enforce_source (str | None, optional): Forces this specific call to use a given
                source. Options are: "FinancialModelingPrep" (Financial Modeling Prep),
                "YahooFinance" (Yahoo Finance). This takes precedence
                over the source set on the Toolkit itself. Defaults to None, which falls back to
                the Toolkit's own enforce_source.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the treasury data.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_treasury_data(period="monthly")["Close"]
        ```

        Which returns:

        | Date    |   13 Week |   5 Year |   10 Year |   30 Year |
        |:--------|----------:|---------:|----------:|----------:|
        | 2025-01 |    0.0419 |   0.0436 |    0.0457 |    0.0481 |
        | 2025-02 |    0.0419 |   0.0403 |    0.0423 |    0.0452 |
        | 2025-03 |    0.0419 |   0.0398 |    0.0425 |    0.0461 |
        | 2025-04 |    0.0419 |   0.0375 |    0.0418 |    0.0468 |
        | 2025-05 |    0.0423 |   0.0398 |    0.0442 |    0.0493 |
        | 2025-06 |    0.0419 |   0.038  |    0.0423 |    0.0478 |
        | 2025-07 |    0.0424 |   0.0396 |    0.0436 |    0.0489 |
        | 2025-08 |    0.0404 |   0.037  |    0.0423 |    0.0492 |
        | 2025-09 |    0.0385 |   0.0373 |    0.0415 |    0.0473 |
        | 2025-10 |    0.0372 |   0.0372 |    0.041  |    0.0467 |
        | 2025-11 |    0.037  |   0.036  |    0.0402 |    0.0466 |
        | 2025-12 |    0.0355 |   0.0372 |    0.0416 |    0.0484 |
        """
        risk_free_names = TREASURY_RISK_FREE_RATES
        treasury_names = {
            "^IRX": "13 Week",
            "^FVX": "5 Year",
            "^TNX": "10 Year",
            "^TYX": "30 Year",
        }

        if risk_free_rate and risk_free_rate not in risk_free_names:
            raise InvalidArgumentError(
                "Please choose from 13w, 5y, 10y or 30y as risk_free_rate."
            )

        # Every maturity is retrieved and kept, so the Toolkit's own risk free rate stays
        # available; risk_free_rate only narrows what is returned.
        requested_maturity = risk_free_names[risk_free_rate] if risk_free_rate else None
        risk_free_rate_tickers = list(treasury_names)
        # The Toolkit's own risk free rate is set from the Treasury data only when it is a
        # Treasury yield; a euro rate comes from the ECB (see _get_euro_risk_free_rate).
        risk_free_rate = risk_free_names.get(self._risk_free_rate)

        specific_rates = (
            [
                treasury_names[ticker]
                in self._daily_treasury_data.columns.get_level_values(1)
                for ticker in risk_free_rate_tickers
            ]
            if not self._daily_treasury_data.empty
            else []
        )

        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        if self._daily_treasury_data.empty or False in specific_rates:
            # Collects when treasury data is empty or holds only the historical subselection.
            (
                self._daily_treasury_data,
                _,
            ) = _get_historical_data(
                tickers=risk_free_rate_tickers,
                api_key=self._api_key,
                enforce_source=(
                    enforce_source
                    if enforce_source is not None
                    else self._enforce_source
                ),
                start=self._start_date,
                end=self._end_date,
                divide_ohlc_by=divide_ohlc_by,
                rounding=None,
                show_errors=show_errors,
                fallback_subject="the Treasury yields",
                fill_nan=fill_nan,
                sleep_timer=self._sleep_timer,
                log_message="Obtaining treasury data",
                user_subscription=self._fmp_plan,
                cache=self._cache,
            )

            if not self._daily_treasury_data.empty:
                self._daily_treasury_data = self._daily_treasury_data.rename(
                    columns=treasury_names, level=1
                )
                self._daily_treasury_data = self._align_treasury_data_to_trading_days(
                    self._daily_treasury_data
                )
                if risk_free_rate is not None:
                    self._daily_risk_free_rate = self._carry_in_last_quote(
                        pd.concat(
                            [
                                self._get_treasury_quotes_before_start(
                                    risk_free_rate, treasury_names, divide_ohlc_by
                                ),
                                self._daily_treasury_data.xs(
                                    risk_free_rate, level=1, axis=1
                                ),
                            ]
                        )
                    )

            no_rate = self._daily_treasury_data.empty or (
                risk_free_rate is not None
                and (
                    self._daily_risk_free_rate.empty
                    or self._daily_risk_free_rate["Adj Close"].isna().all()
                )
            )
            if no_rate:
                logger.warning(
                    "No Treasury yield could be retrieved from Financial Modeling Prep or Yahoo Finance, so "
                    "the risk free rate (%s) is missing and the calculations that need it return no data.",
                    self._risk_free_rate,
                    extra=logger_model.QUALIFIES_ANSWER,
                )

            if self._daily_treasury_data.empty:
                return pd.DataFrame()

        if period == "daily":
            treasury_data = self._daily_treasury_data
        elif period in ("weekly", "monthly", "quarterly", "yearly"):
            treasury_data = _convert_daily_to_other_period(
                period=period,
                daily_historical_data=self._daily_treasury_data,
                start=self._start_date,
                end=self._end_date,
                rounding=None,
            )
            setattr(self, f"_{period}_treasury_data", treasury_data)
            if risk_free_rate is not None:
                setattr(
                    self,
                    f"_{period}_risk_free_rate",
                    self._average_risk_free_rate(
                        period=period,
                        treasury_data=treasury_data,
                        risk_free_rate=risk_free_rate,
                    ),
                )
        else:
            raise InvalidArgumentError(
                "Please choose from daily, weekly, monthly, quarterly or yearly as period."
            )

        # Kept unrounded, as the risk free rate of every module is taken from it; only the
        # returned frame is rounded.
        treasury_data = treasury_data.loc[self._start_date : self._end_date, :]
        if requested_maturity is not None:
            treasury_data = treasury_data.loc[
                :, treasury_data.columns.get_level_values(1) == requested_maturity
            ]
        return apply_rounding(
            treasury_data, rounding if rounding is not None else self._rounding
        )

    @transform_result
    def get_exchange_rates(
        self,
        period: str = "daily",
        return_column: str = "Adj Close",
        fill_nan: bool = True,
        overwrite: bool = False,
        rounding: int | None = None,
        show_ticker_separation: bool = True,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the exchange rates that convert the currency of the historical data into the currency of the financial
        statements.

        These exchange rates convert the financial statements of a ticker to the currency of its historical data, as the
        two can be in different currencies, e.g. the historical data in USD and the financial statements in EUR, and
        models that use both must adjust for this. In these rates the historical market data is the quote currency and
        the financial statements are the base currency.

        The exchange rates between any two currencies are available as well by supplying the pair as a ticker, such as
        USDEUR=X for the rate between USD and EUR.

        With an API key in the Toolkit, the data comes from Financial Modeling Prep, a more stable source that uses
        the subscription. Yahoo Finance can be enforced as the source instead, and is used automatically when the
        collection from Financial Modeling Prep fails.

        The rate is the price of one unit of the statements' currency in the market data's currency, so a value of 1.1
        for statements in EUR and market data in USD means one euro buys 1.1 dollars, and the statement amounts are
        multiplied by it. A rise means the statements' currency has strengthened against the market data's currency.
        Compare a ratio built from the two currencies at one rate per period, since mixing rates from different dates
        puts a currency move into the ratio.

        Also known as: currency exchange, FX rates, foreign exchange rates.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            period (str): The interval at which the exchange rates should be returned. Options are: "daily"
                (daily data), "weekly" (weekly data), "monthly" (monthly data), "quarterly" (quarterly data),
                "yearly" (yearly data). Defaults to "daily".
            return_column (str): The column to use for the return calculation. Defaults to "Adj Close".
            fill_nan (bool): Defines whether to forward fill NaN values. This defaults
            to True to prevent holes in the dataset. This is especially relevant for
            technical indicators.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the returned data to. Defaults
            to None, which uses the rounding of the Toolkit. The rates the financial statements are
            translated with are never rounded.
            show_ticker_separation (bool, optional): A boolean representing whether to show which tickers
            acquired data from FinancialModelingPrep and which tickers acquired data from YahooFinance. Defaults to True.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Raises:
            ValueError: If an invalid value is specified for period.

        Returns:
            pandas.DataFrame: The historical exchange rate data.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            "ASML",
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_exchange_rates(period="monthly")
        ```

        Which returns:

        | Date    |   Open |   High |    Low |   Close |   Adj Close |      Volume |   Return |   Cumulative Return |
        |:--------|-------:|-------:|-------:|--------:|------------:|------------:|---------:|--------------------:|
        | 2025-03 | 1.0402 | 1.0954 | 1.0388 |  1.0815 |        1.08 | 1.1265e+07  |   0.0385 |              0.8926 |
        | 2025-04 | 1.0815 | 1.1573 | 1.0778 |  1.1328 |        1.13 | 1.3243e+07  |   0.0463 |              0.9339 |
        | 2025-05 | 1.1328 | 1.1422 | 1.1065 |  1.1346 |        1.13 | 9.02118e+06 |   0      |              0.9339 |
        | 2025-06 | 1.1346 | 1.1788 | 1.1345 |  1.1787 |        1.18 | 8.07454e+06 |   0.0442 |              0.9752 |
        | 2025-07 | 1.1787 | 1.183  | 1.1401 |  1.1415 |        1.14 | 7.03696e+06 |  -0.0339 |              0.9421 |
        | 2025-08 | 1.1417 | 1.1743 | 1.1392 |  1.1707 |        1.17 | 3.44184e+06 |   0.0263 |              0.9669 |
        | 2025-09 | 1.1696 | 1.1919 | 1.1608 |  1.1734 |        1.17 | 3.49176e+06 |   0      |              0.9669 |
        | 2025-10 | 1.1736 | 1.1779 | 1.1522 |  1.1536 |        1.15 | 4.08101e+06 |  -0.0171 |              0.9504 |
        | 2025-11 | 1.153  | 1.1656 | 1.1469 |  1.1601 |        1.16 | 3.2838e+06  |   0.0087 |              0.9587 |
        | 2025-12 | 1.1594 | 1.1808 | 1.1589 |  1.1746 |        1.17 | 2.67505e+06 |   0.0086 |              0.9669 |
        """
        if not self._currencies or overwrite:
            if self._statistics_statement.empty:
                self.get_statistics_statement()

            if not self._statistics_statement.empty:
                reported_currencies = self._statistics_statement.xs(
                    "Reported Currency", axis=0, level=1
                )
                (
                    self._statement_currencies,
                    self._currencies,
                ) = currencies_model.determine_currencies(
                    statement_currencies=reported_currencies,
                    # With a currency the prices are in it, and so the statements go to it.
                    historical_currencies=(
                        pd.Series(self._currency, index=reported_currencies.index)
                        if self._currency
                        else self._get_listing_currencies(as_listed=True)
                    ),
                )

        # Separate same-currency comparisons from actual exchange rates; GBP and GBp are the same currency in different units, so there is no rate to retrieve for that pair either, and the unit difference is applied as a factor during conversion.
        currencies_to_collect_data_for = [
            currency
            for currency in self._currencies
            if currencies_model.get_major_currency(currency[:3])
            != currencies_model.get_major_currency(currency[3:6])
        ]
        currencies_to_fill_to_one = [
            currency
            for currency in self._currencies
            if currencies_model.get_major_currency(currency[:3])
            == currencies_model.get_major_currency(currency[3:6])
        ]

        # The statements keep fiscal periods that end shortly after the lookback start date, and
        # the average rate of such a period starts a fiscal period earlier.
        exchange_rate_start_date = min(
            self._get_exchange_rate_start_date(),
            self._exchange_rate_start_date or self._lookback_start_date,
        )

        if (
            self._daily_exchange_rate_data.empty
            or overwrite
            or exchange_rate_start_date < self._exchange_rate_start_date
        ):
            self._exchange_rate_start_date = exchange_rate_start_date
            if currencies_to_collect_data_for:
                # A handful of pairs need a different ticker than the generic BASE+QUOTE+"=X" (see currencies_model.NATIVE_MINOR_UNIT_TICKERS).
                fx_ticker_map = {
                    currency: currencies_model.get_fx_ticker(
                        currency[:3], currency[3:6]
                    )
                    for currency in currencies_to_collect_data_for
                }

                self._daily_exchange_rate_data, _ = _get_historical_data(
                    tickers=list(fx_ticker_map.values()),
                    api_key=self._api_key,
                    enforce_source=self._enforce_source,
                    start=exchange_rate_start_date,
                    end=self._end_date,
                    interval="1d",
                    return_column=return_column,
                    include_dividends=False,
                    fill_nan=fill_nan,
                    # Kept unrounded: the statements are translated from these rates and a rate
                    # such as KRWUSD or VNDUSD loses most (or all) of its value at four decimals.
                    # Only what this method returns is rounded.
                    rounding=None,
                    sleep_timer=self._sleep_timer,
                    show_ticker_separation=show_ticker_separation,
                    log_message="Obtaining currency exchange data",
                    user_subscription=self._fmp_plan,
                    cache=self._cache,
                )

                if self._daily_exchange_rate_data.empty:
                    # None of the requested pairs resolved on either provider; a NaN-filled placeholder keeps a valid date index so conversion can warn per ticker instead of failing outright.
                    self._daily_exchange_rate_data = pd.DataFrame(
                        data=float("nan"),
                        index=pd.PeriodIndex(
                            pd.date_range(
                                start=exchange_rate_start_date,
                                end=self._end_date,
                                freq="D",
                            )
                        ),
                        columns=pd.MultiIndex.from_product(
                            [
                                [
                                    "Open",
                                    "High",
                                    "Low",
                                    "Close",
                                    "Adj Close",
                                    "Volume",
                                    "Return",
                                    "Cumulative Return",
                                ],
                                currencies_to_collect_data_for,
                            ]
                        ),
                    )
                else:
                    # Map the requested ticker symbols back onto the canonical currency identifiers used everywhere else.
                    self._daily_exchange_rate_data = (
                        self._daily_exchange_rate_data.rename(
                            columns={v: k for k, v in fx_ticker_map.items()}, level=1
                        )
                    )
            else:
                # A placeholder DataFrame for when no conversion is needed.
                self._daily_exchange_rate_data = pd.DataFrame(
                    data=1,
                    index=pd.PeriodIndex(
                        pd.date_range(
                            start=exchange_rate_start_date,
                            end=self._end_date,
                            freq="D",
                        )
                    ),
                    columns=pd.MultiIndex.from_tuples(
                        [
                            ("Open", "USDUSD=X"),
                            ("High", "USDUSD=X"),
                            ("Low", "USDUSD=X"),
                            ("Close", "USDUSD=X"),
                            ("Adj Close", "USDUSD=X"),
                            ("Volume", "USDUSD=X"),
                            ("Return", "USDUSD=X"),
                            ("Cumulative Return", "USDUSD=X"),
                        ]
                    ),
                )

            # A ticker such as USDUSD=X should always be 1, added here.
            if currencies_to_fill_to_one:
                upper_columns = self._daily_exchange_rate_data.columns.get_level_values(
                    level=0
                ).unique()
                for currency in currencies_to_fill_to_one:
                    for column in upper_columns:
                        self._daily_exchange_rate_data[column, currency] = 1

                self._daily_exchange_rate_data = self._daily_exchange_rate_data.reindex(
                    upper_columns, axis=1, level=0
                )

        if period == "daily":
            historical_data = apply_rounding(
                self._daily_exchange_rate_data.loc[
                    self._start_date : self._end_date, :
                ],
                rounding if rounding is not None else self._rounding,
            )
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

            if len(self._currencies) == 1:
                return historical_data.xs(self._currencies[0], level=1, axis="columns")

            return historical_data

        if period == "weekly":
            self._weekly_exchange_rate_data = _convert_daily_to_other_period(
                period="weekly",
                daily_historical_data=self._daily_exchange_rate_data,
                start=self._start_date,
                end=self._end_date,
                rounding=rounding if rounding is not None else self._rounding,
            )

            historical_data = self._weekly_exchange_rate_data.loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

            if len(self._currencies) == 1:
                return historical_data.xs(self._currencies[0], level=1, axis="columns")

            return historical_data

        if period == "monthly":
            self._monthly_exchange_rate_data = _convert_daily_to_other_period(
                period="monthly",
                daily_historical_data=self._daily_exchange_rate_data,
                start=self._start_date,
                end=self._end_date,
                rounding=rounding if rounding is not None else self._rounding,
            )

            historical_data = self._monthly_exchange_rate_data.loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

            if len(self._currencies) == 1:
                return historical_data.xs(self._currencies[0], level=1, axis="columns")

            return historical_data

        if period == "quarterly":
            self._quarterly_exchange_rate_data = _convert_daily_to_other_period(
                period="quarterly",
                daily_historical_data=self._daily_exchange_rate_data,
                start=self._start_date,
                end=self._end_date,
                rounding=rounding if rounding is not None else self._rounding,
            )

            historical_data = self._quarterly_exchange_rate_data.loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

            if len(self._currencies) == 1:
                return historical_data.xs(self._currencies[0], level=1, axis="columns")

            return historical_data

        if period == "yearly":
            self._yearly_exchange_rate_data = _convert_daily_to_other_period(
                period="yearly",
                daily_historical_data=self._daily_exchange_rate_data,
                start=self._start_date,
                end=self._end_date,
                rounding=rounding if rounding is not None else self._rounding,
            )

            historical_data = self._yearly_exchange_rate_data.loc[
                self._start_date : self._end_date, :
            ]
            # The first row of the window has no preceding observation, so its Return stays NaN; Cumulative Return is already anchored at 1 there by its own calculation, so nothing depends on fabricating a zero.

            return historical_data

        raise InvalidArgumentError(
            "Please choose from daily, weekly, monthly, quarterly or yearly as period."
        )

    def _get_quarterly_statement(
        self,
        method: str,
        enforce_source: str | None = None,
        overwrite: bool = False,
        common_size: bool = False,
        trailing: int | None = None,
        only_source: str | None = None,
    ) -> tuple[pd.DataFrame, "Toolkit | None"]:
        """
        Collect a statement by quarter, for the trailing twelve months and the calendar years.

        A Toolkit with annual data collects the quarterly statements with a second Toolkit, which
        starts at the first day of the start year or three years before the end date, whichever is
        earlier.

        Args:
            method (str): The name of the method that returns the statement.
            enforce_source (str | None, optional): The source of the call. Defaults to None.
            overwrite (bool, optional): Whether to collect the statement again. Defaults to False.
            common_size (bool, optional): Whether to return a common-size statement. Defaults to False.
            trailing (int | None, optional): The number of quarters to sum over. Defaults to None.
            only_source (str | None, optional): The only source to collect from, without falling back
                to another one. Defaults to None.

        Returns:
            tuple[pd.DataFrame, Toolkit | None]: The quarterly statement with the tickers and line items
            as index, and the Toolkit that collected it, or an empty frame and None without one.
        """
        custom_statements = any(self._custom_statements.values())

        # A call limited to one source can not use statements that may come from another one.
        if self._quarterly and (
            custom_statements or only_source in (None, self._enforce_source)
        ):
            source = self
        elif custom_statements:
            logger.warning(
                "Quarterly statements can not be collected next to the statements that were supplied.",
                extra=logger_model.QUALIFIES_ANSWER,
            )
            return pd.DataFrame(), None
        else:
            attribute = f"_quarterly_toolkit_{only_source}"
            source = getattr(self, attribute, None)

            if source is None:
                first_day = min(
                    datetime.strptime(self._start_date, "%Y-%m-%d").replace(
                        month=1, day=1
                    ),
                    datetime.strptime(self._end_date, "%Y-%m-%d")
                    - timedelta(days=3 * 365),
                )
                source = Toolkit(
                    tickers=[
                        ticker for ticker in self._tickers if ticker != "Portfolio"
                    ],
                    api_key=self._api_key,
                    start_date=first_day.strftime("%Y-%m-%d"),
                    end_date=self._end_date,
                    quarterly=True,
                    use_cached_data=self._cache,
                    enforce_source=only_source or self._enforce_source,
                    convert_currency=self._convert_currency,
                    benchmark_ticker=None,
                    rounding=None,
                    sleep_timer=self._sleep_timer,
                    progress_bar=False,
                    point_in_time=self._point_in_time,
                    basket=self._basket,
                    currency=self._currency,
                )
                setattr(self, attribute, source)

        options = {"trailing": trailing} if trailing else {}
        quarters = getattr(source, method)(
            enforce_source=only_source or enforce_source,
            overwrite=overwrite,
            rounding=12,
            common_size=common_size,
            **options,
        )

        if quarters is None or quarters.empty:
            logger.warning(
                "No quarterly statements could be retrieved.",
                extra=logger_model.QUALIFIES_ANSWER,
            )
            return pd.DataFrame(), None

        if not isinstance(quarters.index, pd.MultiIndex):
            quarters = pd.concat({source._tickers[0]: quarters})

        return quarters, source

    def _select_single_ticker(self, statement: pd.DataFrame) -> pd.DataFrame:
        """
        Return the statement of the only ticker without the ticker level, as the statements do.

        Args:
            statement (pd.DataFrame): The statement with the tickers and line items as index.

        Returns:
            pd.DataFrame: The statement.
        """
        if (
            len(self._tickers) == 1
            and not statement.empty
            and self._tickers[0] in statement.index.get_level_values(0)
        ):
            return statement.loc[self._tickers[0]]

        return statement

    def _warn_about_missing_tickers(self, statement: pd.DataFrame, what: str) -> None:
        """
        Name the tickers that are absent from a statement built from quarters.

        Args:
            statement (pd.DataFrame): The statement with the tickers and line items as index.
            what (str): What was built, as named in the warning.
        """
        missing = [
            ticker
            for ticker in self._tickers
            if ticker != "Portfolio"
            and ticker not in statement.index.get_level_values(0)
        ]

        if missing:
            logger.warning(
                "There are no quarterly statements for %s, so there is no %s.",
                ", ".join(missing),
                what,
                extra=logger_model.QUALIFIES_ANSWER,
            )

    def _report_fiscal_year_ends(self) -> None:
        """
        Warn when the annual statements compare companies whose fiscal years end in different months.
        """
        statistics = self._statistics_statement

        if (
            self._quarterly
            or statistics.empty
            or "Period End Date" not in statistics.index.get_level_values(1)
        ):
            return

        months = {}

        for ticker, reported in statistics.xs("Period End Date", level=1).iterrows():
            dates = pd.to_datetime(reported.dropna(), errors="coerce").dropna()

            if ticker in self._tickers and ticker != "Portfolio" and not dates.empty:
                latest = pd.DatetimeIndex([dates.max()])
                months[ticker] = determine_period_end_months(latest)[0].strftime("%B")

        if len(set(months.values())) < 2:  # noqa: PLR2004
            return

        remedy = (
            ", which needs a paid FinancialModelingPrep plan. ttm=True compares their latest twelve months"
            if self._fmp_plan == "Free" or self._enforce_source == "YahooFinance"
            else ""
        )

        logger.warning(
            "The fiscal years of these companies end in different months (%s), so the same year covers "
            "different months. calendar_years=True on the balance sheet, income and cash flow statements "
            "is required to align them%s.",
            ", ".join(f"{ticker} {month}" for ticker, month in months.items()),
            remedy,
            extra=logger_model.QUALIFIES_ANSWER,
        )

    def _get_ttm_statement(
        self,
        method: str,
        enforce_source: str | None,
        overwrite: bool,
        rounding: int | None,
        common_size: bool,
    ) -> pd.DataFrame:
        """
        The trailing twelve months of a statement: the latest four quarters summed for an income or
        cash flow statement and the latest quarter for a balance sheet, each ticker taking the latest
        quarter it has reported.

        Args:
            method (str): The name of the method that returns the statement.
            enforce_source (str | None): The source of the call.
            overwrite (bool): Whether to collect the statement again.
            rounding (int | None): The number of decimals to round to.
            common_size (bool): Whether to return a common-size statement.

        Returns:
            pd.DataFrame: One column, "TTM", or an empty frame without quarterly figures.
        """
        quarters, _ = self._get_quarterly_statement(
            method,
            enforce_source,
            overwrite,
            common_size,
            trailing=(
                None if method == "get_balance_sheet_statement" else QUARTERS_PER_YEAR
            ),
        )

        if quarters.empty:
            return quarters

        ttm, latest = latest_period_values(quarters)

        if ttm.shape[1] == 0:
            logger.warning(
                "The quarterly statements hold no figures, so there is no TTM."
            )
            return pd.DataFrame()

        ttm.columns = ["TTM"]

        if len(set(latest.values())) > 1:
            logger.warning(
                "The TTM of the tickers ends in different quarters: %s.",
                ", ".join(f"{ticker} {period}" for ticker, period in latest.items()),
                extra=logger_model.QUALIFIES_ANSWER,
            )

        self._warn_about_missing_tickers(ttm, "TTM")

        ttm = apply_rounding(ttm, rounding if rounding is not None else self._rounding)

        return self._select_single_ticker(ttm)

    def _get_calendar_year_statement(
        self,
        method: str,
        enforce_source: str | None,
        overwrite: bool,
        rounding: int | None,
        common_size: bool,
        growth: bool,
        lag: int | list[int],
        compound: bool,
        transform: str | list[str] | None,
    ) -> pd.DataFrame:
        """
        A statement by calendar year, built from the quarters: the four quarters summed for an income
        or cash flow statement and the fourth quarter for a balance sheet. A year without all of them
        is left empty.

        Args:
            method (str): The name of the method that returns the statement.
            enforce_source (str | None): The source of the call.
            overwrite (bool): Whether to collect the statement again.
            rounding (int | None): The number of decimals to round to.
            common_size (bool): Whether to return a common-size statement.
            growth (bool): Whether to return the growth.
            lag (int | list[int]): The number of years to lag the growth with.
            compound (bool): Whether to return the compound annual growth.
            transform (str | list[str] | None): Time series steps to apply over the years.

        Returns:
            pd.DataFrame: The statement with the calendar years as columns.
        """
        only_source = None

        # Calendar years need the long quarterly history of a paid FinancialModelingPrep plan.
        if not any(self._custom_statements.values()):
            # A per-call enforce_source overrides the one the Toolkit was initialised with.
            chosen = enforce_source or self._enforce_source

            if self._fmp_plan == "Free" or chosen == "YahooFinance":
                raise InvalidArgumentError(CALENDAR_YEARS_PLAN_MESSAGE)

            only_source = "FinancialModelingPrep"

        quarters, source = self._get_quarterly_statement(
            method, enforce_source, overwrite, only_source=only_source
        )

        if source is None:
            return quarters

        # Every collected quarter, so that the year before the start date can be summed too.
        if method == "get_balance_sheet_statement":
            years = source._balance_sheet_statement
        elif method == "get_cash_flow_statement":
            years = trailing_cash_flow(source._cash_flow_statement, QUARTERS_PER_YEAR)
        else:
            raw = source._income_statement
            years = trailing_sum(raw, QUARTERS_PER_YEAR)

            # Share counts and the tax rate are averaged over the four quarters instead of summed.
            averages = raw.index.get_level_values(1).isin(INCOME_STATEMENT_AVERAGES)
            years.loc[averages] = years.loc[averages] / QUARTERS_PER_YEAR

        years = years.loc[:, years.columns.quarter == QUARTERS_PER_YEAR]
        years.columns = years.columns.asfreq("Y")
        filled = years.columns[years.notna().any(axis=0)]

        if filled.empty:
            logger.warning(
                "No ticker has all the quarters of a calendar year, so there are no calendar years.",
                extra=logger_model.QUALIFIES_ANSWER,
            )
            return pd.DataFrame()

        # Every year between the first and last, so a lag counts years.
        years = calendar_periods(years.loc[:, filled[0] : filled[-1]])

        self._warn_about_missing_tickers(years, "calendar year")
        self._warn_about_missing_years(years)

        if common_size:
            if method == "get_balance_sheet_statement":
                base_statement, base_item = years, "Total Assets"
                not_amounts = [
                    "Share Issued",
                    "Ordinary Shares Number",
                    "Treasury Shares Number",
                ]
            elif method == "get_income_statement":
                base_statement, base_item = years, "Revenue"
                not_amounts = INCOME_STATEMENT_NOT_AMOUNTS
            else:
                self._get_quarterly_statement(
                    "get_income_statement",
                    enforce_source,
                    overwrite,
                    only_source=only_source,
                )
                income = trailing_sum(source._income_statement, QUARTERS_PER_YEAR)

                if not income.empty:
                    income = income.loc[:, income.columns.quarter == QUARTERS_PER_YEAR]
                    income.columns = income.columns.asfreq("Y")

                base_statement, base_item = income, "Revenue"
                not_amounts = []

            if base_statement.empty:
                logger.warning(
                    "The common-size statement needs the revenue of the income statement, which could "
                    "not be retrieved, so it is left empty."
                )
                base = pd.DataFrame(columns=years.columns, dtype=float)
            else:
                base = base_statement.loc[
                    base_statement.index.get_level_values(1) == base_item
                ].droplevel(1)

            years = common_size_statement(years, base, not_amounts=not_amounts)

        if transform:
            years = transform_time_series(years, transform)

        if growth:
            years = calculate_growth(
                years,
                lag=lag,
                compound=compound,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )
        else:
            years = apply_rounding(
                years, rounding if rounding is not None else self._rounding
            )

        years = years.truncate(before=self._start_date, axis=1)

        return self._select_single_ticker(years)

    def _warn_about_missing_years(self, years: pd.DataFrame) -> None:
        """
        Name the calendar years within the date range that a ticker has no complete quarters for.

        Args:
            years (pd.DataFrame): The statement by calendar year.
        """
        end = pd.Timestamp(self._end_date)
        last_year = end.year if (end.month, end.day) == (12, 31) else end.year - 1
        expected = range(pd.Timestamp(self._start_date).year, last_year + 1)
        incomplete = []

        for ticker, rows in years.groupby(level=0, sort=False):
            complete = {
                period.year for period in rows.columns[rows.notna().any(axis=0)]
            }
            missing = [year for year in expected if year not in complete]

            if missing:
                incomplete.append(
                    f"{ticker} {missing[0]}"
                    if len(missing) == 1
                    else f"{ticker} {missing[0]}-{missing[-1]}"
                )

        if incomplete:
            logger.warning(
                "The quarterly statements do not cover these calendar years, so they are empty: %s.",
                ", ".join(incomplete),
                extra=logger_model.QUALIFIES_ANSWER,
            )

    def get_balance_sheet_statement(
        self,
        enforce_source: str | None = None,
        overwrite: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        compound: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
        common_size: bool = False,
        ttm: bool = False,
        calendar_years: bool = False,
    ):
        """
        Get the balance sheet statements of the tickers: their assets, liabilities and equity.

        The balance sheet statement is a financial statement that provides a snapshot of a company's financial
        position at a specific point in time. It shows the company's assets, liabilities and shareholders' equity in
        three main sections:

        - Assets: resources owned by the company that have economic value and can be used to generate revenue, divided
          into current and non-current assets.
        - Liabilities: obligations the company owes to external parties, also divided into current and non-current
          liabilities.
        - Shareholders' Equity: the company's net worth or book value, the difference between its assets and
          liabilities.

        As a snapshot at a point in time, the balance sheet has no trailing results.

        With currency conversion, the statement is converted to the currency of the historical data at the closing
        rate, the exchange rate at the end of each period (IAS 21.39).

        The common-size balance sheet (vertical analysis) shows every line as a share of the total assets at the end of
        the same period, so the make-up of the balance sheet can be compared across companies of different sizes and
        across the years of one company. Share counts are left out of it, and a period without positive total assets
        has no shares. The growth of a share is the growth of a ratio, so the common-size statement has no growth; the change
        in the shares, in percentage points, is their difference over time.

        The formula for the common-size balance sheet is as follows:

        - Common-Size Line = Line / Total Assets

        The balance sheet is a snapshot at each period end, so its amounts are stocks to compare across dates, not flows
        to add up over a year. With currency conversion each period is translated at its closing rate, so a currency
        move between two period ends shows in the converted amounts as well as in the business.

        Also known as: assets, liabilities, shareholders equity, financial position, common-size balance sheet,
        vertical analysis.

        For more information, see the following sources:

        - International Accounting Standards Board (2003). IAS 21 "The Effects of Changes in Foreign Exchange Rates",
          paragraphs 39-40. IFRS Foundation.
        - Fridson, M. and Alvarez, F. (2022). "Financial Statement Analysis: A Practitioner's Guide." Wiley, 5th
          edition.

        Data source:
        - FinancialModelingPrep, Balance Sheet Statement (balance-sheet-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/balance-sheet-statement
        - Yahoo Finance, balance sheet (`Ticker.get_balance_sheet`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_balance_sheet.html
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            enforce_source (str | None, optional): Forces this specific call to use a given
                source. Options are: "FinancialModelingPrep" (Financial Modeling Prep),
                "YahooFinance" (Yahoo Finance). This takes precedence
                over the source set on the Toolkit itself, so one instance can pull historical
                data from Yahoo Finance while still using a FinancialModelingPrep
                key for the financial statements (or the other way around). Defaults to None,
                which falls back to the Toolkit's own enforce_source.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            growth (bool): Defines whether to return the growth of the data. Defaults to False.
            lag (int | list[int]): Defines the number of periods to lag the growth data by.
            E.g. 4 with quarterly data gives the growth against the same quarter a year earlier. Defaults to 1.
            compound (bool): Defines whether the growth is the compound annual growth rate over the lag
            (e.g. lag=5, or lag=20 with quarterly data, for the five-year CAGR) instead of the total change.
            Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            common_size (bool): Defines whether to return the common-size balance sheet: every line as a decimal
            share of the total assets at the end of the same period. Can not be combined with growth.
            Defaults to False.
            ttm (bool): Defines whether to return only the trailing twelve months (TTM), as one column: the balance
            sheet of the latest quarter each ticker has reported. Toolkits with annual data collect the quarterly
            statements for it. Can not be combined with growth, transform or calendar_years. Defaults to False.
            calendar_years (bool): Defines whether to build calendar years from the quarterly statements, so that
            companies whose fiscal years end in different months cover the same months. Each year is the balance sheet
            of its fourth calendar quarter. A quarter counts toward the calendar quarter that holds most of it, so a
            year can differ from the calendar by a month. A year without all of its quarters is left empty. Not
            available with Yahoo Finance or the FinancialModelingPrep Free plan, which only hold the latest few
            quarters; statements you supply yourself work with any plan. Defaults to False.

        Returns:
            pd.DataFrame: A pandas DataFrame with the retrieved balance sheet statement data.

        Raises:
            InvalidArgumentError: If common_size and growth are combined.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NEE", "DUK", "SO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_balance_sheet_statement(show_columns=["Total Debt"])
        ```

        Which returns:

        |     |       2021 |       2022 |       2023 |       2024 |       2025 |
        |:----|-----------:|-----------:|-----------:|-----------:|-----------:|
        | DUK | 6.8263e+10 | 7.4911e+10 | 8.0457e+10 | 8.523e+10  | 9.0869e+10 |
        | NEE | 5.4827e+10 | 6.4966e+10 | 7.3211e+10 | 8.2333e+10 | 9.5619e+10 |
        | SO  | 5.547e+10  | 5.9135e+10 | 6.349e+10  | 6.6277e+10 | 7.4075e+10 |
        """
        if common_size and growth:
            raise InvalidArgumentError(COMMON_SIZE_GROWTH_MESSAGE)

        if ttm and (growth or transform or calendar_years):
            raise InvalidArgumentError(TTM_MESSAGE)

        convert_currency = bool(
            self._convert_currency
            and (self._balance_sheet_statement.empty or overwrite)
            and not self._custom_statements["balance_sheet_statement"]
        )

        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        # A per-call enforce_source overrides the one the Toolkit was initialised with.
        source = enforce_source if enforce_source is not None else self._enforce_source

        if (
            not self._api_key
            and self._balance_sheet_statement.empty
            and not self._custom_statements["balance_sheet_statement"]
            and source == "FinancialModelingPrep"
        ):
            logger.error(
                "The requested data requires the api_key parameter to be set or the enforce_source "
                "parameter set to 'YahooFinance', consider obtaining a key with the following link: "
                "https://www.jeroenbouma.com/fmp"
                "\nThe free plan allows for 250 requests per day, a limit of 5 years and has no "
                "quarterly data. Consider upgrading your plan. You can get 15% off by using the "
                "above affiliate link which also supports the project."
            )
            return None

        if ttm:
            return self._get_ttm_statement(
                "get_balance_sheet_statement",
                enforce_source,
                overwrite,
                rounding,
                common_size,
            )

        if calendar_years:
            return self._get_calendar_year_statement(
                "get_balance_sheet_statement",
                enforce_source,
                overwrite,
                rounding,
                common_size,
                growth,
                lag,
                compound,
                transform,
            )

        # Correct for the case where a Portfolio ticker exists
        ticker_list = [ticker for ticker in self._tickers if ticker != "Portfolio"]

        if (
            self._balance_sheet_statement.empty or overwrite
        ) and not self._custom_statements["balance_sheet_statement"]:
            (
                self._balance_sheet_statement,
                self._statistics_statement,
                self._invalid_tickers,
                _fy_adj,
            ) = collect_financial_statements(
                tickers=ticker_list,
                statement="balance",
                api_key=self._api_key,
                quarter=self._quarterly,
                start_date=self._lookback_start_date,
                end_date=self._end_date,
                rounding=None,
                fmp_statement_format=self._fmp_balance_sheet_statement_generic,
                fmp_statistics_format=self._fmp_statistics_statement_generic,
                yf_statistics_format=self._yf_statistics_statement_generic,
                yf_statement_format=self._yf_balance_sheet_statement_generic,
                sleep_timer=self._sleep_timer,
                user_subscription=self._fmp_plan,
                enforce_source=source,
                cache=self._cache,
            )
            self._fiscal_year_adjustments.update(_fy_adj)

            # Without statements there is nothing to convert, and the exchange rates would
            # ask for the statistics, which come with the balance sheet, again and again.
            if convert_currency and not self._balance_sheet_statement.empty:
                self.get_exchange_rates(
                    period="quarterly" if self._quarterly else "yearly",
                )

                if not self._statement_currencies.empty:
                    # A balance sheet is a position at the end of the period, so it is converted at
                    # the closing rate (IAS 21.39): the rate on the last day of the fiscal period.
                    self._balance_sheet_statement = currencies_model.convert_currencies(
                        financial_statement_data=self._balance_sheet_statement,
                        financial_statement_currencies=self._statement_currencies,
                        exchange_rate_data=self._get_statement_exchange_rates(
                            self._balance_sheet_statement, rate="closing"
                        ),
                        # Yahoo Finance's share counts are numbers of shares, not amounts.
                        items_not_to_adjust=[
                            "Share Issued",
                            "Ordinary Shares Number",
                            "Treasury Shares Number",
                        ],
                        financial_statement_name="balance sheet statement",
                        unconverted=self._unconverted_tickers,
                    )

            self._balance_sheet_statement = self._add_basket_total(
                self._remove_unfiled_periods(self._balance_sheet_statement)
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        self._report_fiscal_year_ends()

        balance_sheet_statement = self._balance_sheet_statement

        if common_size and not balance_sheet_statement.empty:
            total_assets = balance_sheet_statement.index.get_level_values(1) == (
                "Total Assets"
            )
            balance_sheet_statement = common_size_statement(
                balance_sheet_statement,
                balance_sheet_statement.loc[total_assets].droplevel(1),
                # Yahoo Finance's share counts are numbers of shares, not amounts.
                not_amounts=[
                    "Share Issued",
                    "Ordinary Shares Number",
                    "Treasury Shares Number",
                ],
            )

        # The steps run before the growth, as in every other method.
        if transform:
            balance_sheet_statement = transform_time_series(
                balance_sheet_statement, transform
            )

        if growth:
            self._balance_sheet_statement_growth = calculate_growth(
                balance_sheet_statement,
                lag=lag,
                compound=compound,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            ).truncate(before=self._start_date, axis=1)

        balance_sheet_statement = apply_rounding(
            balance_sheet_statement,
            rounding if rounding is not None else self._rounding,
        )

        balance_sheet_statement = balance_sheet_statement.truncate(
            before=self._start_date, axis=1
        )

        if len(self._tickers) == 1 and not self._balance_sheet_statement.empty:
            result = (
                self._balance_sheet_statement_growth.loc[self._tickers[0]]
                if growth
                else balance_sheet_statement.loc[self._tickers[0]]
            )
            return result

        result = (
            self._balance_sheet_statement_growth if growth else balance_sheet_statement
        )
        return result

    def get_income_statement(
        self,
        enforce_source: str | None = None,
        overwrite: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        compound: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
        common_size: bool = False,
        ttm: bool = False,
        calendar_years: bool = False,
    ):
        """
        Get the income statements of the tickers: their revenue, expenses and profit.

        The income statement is a financial statement that shows a company's revenues and expenses over a specific
        period, and with that its net income.

        As the income statement covers a period, trailing results are available for it: a trailing result sums each
        item over the window.

        With currency conversion, the statement is converted to the currency of the historical data at the average
        exchange rate of each period, as IAS 21.39-40 does for income and expenses. EPS and EPS Diluted are converted
        as well; share counts and ratios are not.

        From Yahoo Finance, the Operating Income is the operating income as the company reports it (Yahoo Finance's
        Total Operating Income as Reported, which matches FinancialModelingPrep's) wherever Yahoo Finance has it, and
        Yahoo Finance's own operating income, which leaves out items it considers unusual such as restructuring, for
        the periods without it.

        The common-size income statement (vertical analysis) shows every line as a share of the revenue of the same
        period, such as the cost of goods sold and the net income per unit of revenue, so the cost structure and the
        margins can be compared across companies of different sizes and across periods. With a trailing window, the
        trailing lines are shares of the trailing revenue. Share counts, per-share figures and tax rates are left out
        of it, and a period without a positive revenue has no shares. Banks and insurers report their revenue in different
        ways (gross interest income and premiums, or net of the interest expense and claims), so their shares of revenue are
        only comparable with companies that report it the same way. The growth of a share is the growth of a ratio, so the
        common-size statement has no growth; the change in the shares, in percentage points, is their difference over
        time.

        The formula for the common-size income statement is as follows:

        - Common-Size Line = Line / Revenue

        The income statement covers a period, so its amounts are flows and a trailing window adds them across periods.
        Operating Income changes its basis at the boundary between the sources, so a jump at that boundary can reflect
        the source rather than the business.

        Also known as: profit and loss statement, P&L statement, statement of operations, common-size income
        statement, vertical analysis.

        For more information, see the following sources:

        - International Accounting Standards Board (2003). IAS 21 "The Effects of Changes in Foreign Exchange Rates",
          paragraphs 39-40. IFRS Foundation.
        - Fridson, M. and Alvarez, F. (2022). "Financial Statement Analysis: A Practitioner's Guide." Wiley, 5th
          edition.

        Data source:
        - FinancialModelingPrep, Income Statement (income-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/income-statement
        - Yahoo Finance, income statement (`Ticker.get_income_stmt`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_income_stmt.html
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            enforce_source (str | None, optional): Forces this specific call to use a given
                source. Options are: "FinancialModelingPrep" (Financial Modeling Prep),
                "YahooFinance" (Yahoo Finance). This takes precedence
                over the source set on the Toolkit itself, so one instance can pull historical
                data from Yahoo Finance while still using a FinancialModelingPrep
                key for the financial statements (or the other way around). Defaults to None,
                which falls back to the Toolkit's own enforce_source.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            growth (bool): Defines whether to return the growth of the data. Defaults to False.
            lag (int | list[int]): Defines the number of periods to lag the growth data by. Defaults to 1.
            trailing (int): Defines whether to select a trailing period.
            E.g. when selecting 4 with quarterly data, the TTM is calculated. The window counts calendar periods, so a
            period without a report makes it NaN. Defaults to None, which uses no trailing window.
            compound (bool): Defines whether the growth is the compound annual growth rate over the lag
            (e.g. lag=5, or lag=20 with quarterly data, for the five-year CAGR) instead of the total change.
            Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            common_size (bool): Defines whether to return the common-size income statement: every line as a decimal
            share of the revenue of the same period, or of the trailing revenue with a trailing window. Can not be
            combined with growth. Defaults to False.
            ttm (bool): Defines whether to return only the trailing twelve months (TTM), as one column: the latest four
            quarters each ticker has reported summed, without a gap, with the share counts and the tax rate at their
            latest value. Toolkits with annual data collect the quarterly statements for it. When the tickers' latest
            quarters differ, the quarter of each is reported. Can not be combined with growth, transform, calendar_years
            or trailing. Defaults to False.
            calendar_years (bool): Defines whether to build calendar years from the quarterly statements, so that
            companies whose fiscal years end in different months cover the same months. Each year is its four calendar
            quarters summed, with the share counts and the tax rate averaged over them. A quarter counts toward the
            calendar quarter that holds most of it, so a year can differ from the calendar by a month. A year without
            all of its quarters is left empty. Not available with Yahoo Finance or the FinancialModelingPrep Free plan,
            which only hold the latest few quarters; statements you supply yourself work with any plan. Can not be
            combined with trailing. Defaults to False.

        Returns:
            pd.DataFrame: A pandas DataFrame with the retrieved income statement data.

        Raises:
            InvalidArgumentError: If trailing is not a whole number of at least one period, or common_size and growth
                are combined.

        Notes:
            - A trailing result keeps the value of the latest period for the Weighted Average Shares, Weighted Average
              Shares Diluted and Tax Rate for Calcs rows instead of summing them.
            - On quarterly data a trailing window of four periods read at the fourth quarter of a year is that calendar
              year: January to December for a company whose quarters end in March, June, September and December, and
              within a month of it for the others.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NKE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_income_statement(show_columns=["Revenue", "Net Income"])
        ```

        Which returns:

        |            |      2021 |       2022 |       2023 |       2024 |       2025 |
        |:-----------|----------:|-----------:|-----------:|-----------:|-----------:|
        | Revenue    | 4.671e+10 | 5.1217e+10 | 5.1362e+10 | 4.6309e+10 | 4.6398e+10 |
        | Net Income | 6.046e+09 | 5.07e+09   | 5.7e+09    | 3.219e+09  | 3.108e+09  |
        """
        validate_window("trailing", trailing, 1)

        if common_size and growth:
            raise InvalidArgumentError(COMMON_SIZE_GROWTH_MESSAGE)

        if ttm and (growth or transform or calendar_years or trailing):
            raise InvalidArgumentError(TTM_MESSAGE)

        if calendar_years and trailing:
            raise InvalidArgumentError(CALENDAR_YEARS_TRAILING_MESSAGE)

        convert_currency = bool(
            self._convert_currency
            and (self._income_statement.empty or overwrite)
            and not self._custom_statements["income_statement"]
        )

        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        # A per-call enforce_source overrides the one the Toolkit was initialised with.
        source = enforce_source if enforce_source is not None else self._enforce_source

        if (
            not self._api_key
            and self._income_statement.empty
            and not self._custom_statements["income_statement"]
            and source == "FinancialModelingPrep"
        ):
            logger.error(
                "The requested data requires the api_key parameter to be set or the enforce_source "
                "parameter set to 'YahooFinance', consider obtaining a key with the following link: "
                "https://www.jeroenbouma.com/fmp"
                "\nThe free plan allows for 250 requests per day, a limit of 5 years and has no "
                "quarterly data. Consider upgrading your plan. You can get 15% off by using the "
                "above affiliate link which also supports the project."
            )
            return None

        if ttm:
            return self._get_ttm_statement(
                "get_income_statement", enforce_source, overwrite, rounding, common_size
            )

        if calendar_years:
            return self._get_calendar_year_statement(
                "get_income_statement",
                enforce_source,
                overwrite,
                rounding,
                common_size,
                growth,
                lag,
                compound,
                transform,
            )

        # Correct for the case where a Portfolio ticker exists
        ticker_list = [ticker for ticker in self._tickers if ticker != "Portfolio"]

        if (self._income_statement.empty or overwrite) and not self._custom_statements[
            "income_statement"
        ]:
            (
                self._income_statement,
                self._statistics_statement,
                self._invalid_tickers,
                _fy_adj,
            ) = collect_financial_statements(
                tickers=ticker_list,
                statement="income",
                api_key=self._api_key,
                quarter=self._quarterly,
                start_date=self._lookback_start_date,
                end_date=self._end_date,
                rounding=None,
                fmp_statement_format=self._fmp_income_statement_generic,
                fmp_statistics_format=self._fmp_statistics_statement_generic,
                yf_statistics_format=self._yf_statistics_statement_generic,
                yf_statement_format=self._yf_income_statement_generic,
                sleep_timer=self._sleep_timer,
                user_subscription=self._fmp_plan,
                enforce_source=source,
                cache=self._cache,
            )
            self._fiscal_year_adjustments.update(_fy_adj)

            # Without statements there is nothing to convert, and the exchange rates would
            # ask for the statistics, which come with the balance sheet, again and again.
            if convert_currency and not self._income_statement.empty:
                self.get_exchange_rates(
                    period="quarterly" if self._quarterly else "yearly",
                )
                if not self._statement_currencies.empty:
                    self._income_statement = currencies_model.convert_currencies(
                        financial_statement_data=self._income_statement,
                        financial_statement_currencies=self._statement_currencies,
                        exchange_rate_data=self._get_statement_exchange_rates(
                            self._income_statement, rate="average"
                        ),
                        items_not_to_adjust=[
                            "Gross Profit Ratio",
                            "EBITDA Ratio",
                            "Operating Income Ratio",
                            "Income Before Tax Ratio",
                            "Net Income Ratio",
                            "Tax Rate for Calcs",
                            "Weighted Average Shares",
                            "Weighted Average Shares Diluted",
                        ],
                        financial_statement_name="income statement",
                        unconverted=self._unconverted_tickers,
                    )

            self._income_statement = self._add_basket_total(
                self._remove_unfiled_periods(self._income_statement)
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        self._report_fiscal_year_ends()

        income_statement = self._income_statement

        if trailing:
            # Share counts and the tax rate are no amounts earned over the period, so a sum over
            # the window means nothing for them: they are kept at the value of the latest period.
            not_summed = income_statement.loc[
                income_statement.index.get_level_values(1).isin(
                    [
                        "Weighted Average Shares",
                        "Weighted Average Shares Diluted",
                        "Tax Rate for Calcs",
                    ]
                )
            ]

            # The rolling window is calculated for the rest of the income statement.
            income_statement = trailing_sum(self._income_statement, trailing)

            income_statement.loc[not_summed.index] = not_summed
            report_long_trailing(
                trailing, len(self._income_statement.columns), income_statement
            )

        if common_size and not income_statement.empty:
            revenue = income_statement.index.get_level_values(1) == "Revenue"
            income_statement = common_size_statement(
                income_statement,
                income_statement.loc[revenue].droplevel(1),
                not_amounts=INCOME_STATEMENT_NOT_AMOUNTS,
            )

        # The steps run before the growth, as in every other method.
        if transform:
            income_statement = transform_time_series(income_statement, transform)

        if growth:
            self._income_statement_growth = calculate_growth(
                income_statement,
                lag=lag,
                compound=compound,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            ).truncate(before=self._start_date, axis=1)

        income_statement = apply_rounding(
            income_statement, rounding if rounding is not None else self._rounding
        )

        income_statement = income_statement.truncate(before=self._start_date, axis=1)

        if len(self._tickers) == 1 and not self._income_statement.empty:
            result = (
                self._income_statement_growth.loc[self._tickers[0]]
                if growth
                else income_statement.loc[self._tickers[0]]
            )
            return result

        result = self._income_statement_growth if growth else income_statement
        return result

    def get_cash_flow_statement(
        self,
        enforce_source: str | None = None,
        overwrite: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        compound: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
        common_size: bool = False,
        ttm: bool = False,
        calendar_years: bool = False,
    ):
        """
        Get the cash flow statements of the tickers: their cash flows from operations, investing and financing.

        The cash flow statement is a financial statement that shows how changes in balance sheet accounts and income
        affect cash and cash equivalents, broken down into operating, investing and financing activities.

        As the cash flow statement covers a period, trailing results are available for it: a trailing result sums each
        cash flow over the window.

        With currency conversion, the cash flows are converted to the currency of the historical data at the average
        exchange rate of each period (IAS 7.25), Cash End of Period at the closing rate of the period and Cash
        Beginning of Period at the closing rate of the period before, so it equals the Cash End of Period before it.
        Net Change in Cash is the change in the converted cash and Forex Changes on Cash holds the effect of the
        exchange rate changes on the cash held (IAS 7.28).

        The common-size cash flow statement (vertical analysis) shows every line as a share of the revenue of the same
        period from the income statement, such as the operating cash flow and the capital expenditure per unit of
        revenue, so the cash flows can be compared across companies of different sizes and across periods and tie in with
        the common-size income statement; another convention takes each source or use of cash as a share of the total
        inflows or outflows. With a trailing window, the trailing lines are shares of the trailing revenue. A period
        without a positive revenue has no shares, and banks and insurers, which report their revenue in different ways,
        are only comparable with companies that report it the same way. The growth of a share is the growth of a ratio, so the common-size statement has no growth; the change
        in the shares, in percentage points, is their difference over time.

        The formula for the common-size cash flow statement is as follows:

        - Common-Size Line = Line / Revenue

        The cash flow statement covers a period, so its lines are flows and trailing results add them up. Forex Changes
        on Cash is the currency effect on the cash balance and not an operating result, so leave it out when judging the
        cash a business generates.

        Also known as: operating cash flow, investing activities, financing activities, common-size cash flow
        statement, vertical analysis.

        For more information, see the following sources:

        - International Accounting Standards Board. IAS 7 "Statement of Cash Flows", paragraphs 25-28. IFRS Foundation.
        - International Accounting Standards Board (2003). IAS 21 "The Effects of Changes in Foreign Exchange Rates",
          paragraphs 39-40. IFRS Foundation.
        - Fridson, M. and Alvarez, F. (2022). "Financial Statement Analysis: A Practitioner's Guide." Wiley, 5th
          edition.

        Data source:
        - FinancialModelingPrep, Cash Flow Statement (cash-flow-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/cashflow-statement
        - Yahoo Finance, cash flow statement (`Ticker.get_cashflow`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_cashflow.html
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            enforce_source (str | None, optional): Forces this specific call to use a given
                source. Options are: "FinancialModelingPrep" (Financial Modeling Prep),
                "YahooFinance" (Yahoo Finance). This takes precedence
                over the source set on the Toolkit itself, so one instance can pull historical
                data from Yahoo Finance while still using a FinancialModelingPrep
                key for the financial statements (or the other way around). Defaults to None,
                which falls back to the Toolkit's own enforce_source.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            growth (bool): Defines whether to return the growth of the data. Defaults to False.
            lag (int | list[int]): Defines the number of periods to lag the growth data by. Defaults to 1.
            trailing (int): Defines whether to select a trailing period.
            E.g. when selecting 4 with quarterly data, the TTM is calculated. The window counts calendar periods, so a
            period without a report makes it NaN. Defaults to None, which uses no trailing window.
            compound (bool): Defines whether the growth is the compound annual growth rate over the lag
            (e.g. lag=5, or lag=20 with quarterly data, for the five-year CAGR) instead of the total change.
            Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            common_size (bool): Defines whether to return the common-size cash flow statement: every line as a
            decimal share of the revenue of the same period from the income statement, or of the trailing revenue
            with a trailing window. Can not be combined with growth. Defaults to False.
            ttm (bool): Defines whether to return only the trailing twelve months (TTM), as one column: the latest four
            quarters each ticker has reported summed, without a gap, with the cash at the beginning of the first and the
            end of the last of them. Toolkits with annual data collect the quarterly statements for it. When the
            tickers' latest quarters differ, the quarter of each is reported. Can not be combined with growth,
            transform, calendar_years or trailing. Defaults to False.
            calendar_years (bool): Defines whether to build calendar years from the quarterly statements, so that
            companies whose fiscal years end in different months cover the same months. Each year is its four calendar
            quarters summed, with the cash at the beginning of the first and the end of the last of them. A quarter
            counts toward the calendar quarter that holds most of it, so a year can differ from the calendar by a month.
            A year without all of its quarters is left empty. Not available with Yahoo Finance or the
            FinancialModelingPrep Free plan, which only hold the latest few quarters; statements you supply yourself
            work with any plan. Can not be combined with trailing. Defaults to False.

        Returns:
            pd.DataFrame: A pandas DataFrame with the retrieved cash flow statement data.

        Raises:
            InvalidArgumentError: If trailing is not a whole number of at least one period, or common_size and growth
                are combined.

        Notes:
            - In a trailing result, Cash Beginning of Period is the cash at the beginning of the first period of the
              window and Cash End of Period the cash at the end of the last one.
            - On quarterly data a trailing window of four periods read at the fourth quarter of a year is that calendar
              year: January to December for a company whose quarters end in March, June, September and December, and
              within a month of it for the others.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CVX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_cash_flow_statement(
            show_columns=["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow", "Dividends Paid"]
        )
        ```

        Which returns:

        |                     |        2021 |        2022 |        2023 |        2024 |        2025 |
        |:--------------------|------------:|------------:|------------:|------------:|------------:|
        | Operating Cash Flow |  2.9187e+10 |  4.9602e+10 |  3.5609e+10 |  3.1492e+10 |  3.3939e+10 |
        | Capital Expenditure | -8.1e+09    | -1.1974e+10 | -1.5829e+10 | -1.6448e+10 | -1.7347e+10 |
        | Free Cash Flow      |  2.1087e+10 |  3.7628e+10 |  1.978e+10  |  1.5044e+10 |  1.6592e+10 |
        | Dividends Paid      | -1.0179e+10 | -1.0968e+10 | -1.1336e+10 | -1.18e+10   | -1.2751e+10 |
        """
        validate_window("trailing", trailing, 1)

        if common_size and growth:
            raise InvalidArgumentError(COMMON_SIZE_GROWTH_MESSAGE)

        if ttm and (growth or transform or calendar_years or trailing):
            raise InvalidArgumentError(TTM_MESSAGE)

        if calendar_years and trailing:
            raise InvalidArgumentError(CALENDAR_YEARS_TRAILING_MESSAGE)

        convert_currency = bool(
            self._convert_currency
            and (self._cash_flow_statement.empty or overwrite)
            and not self._custom_statements["cash_flow_statement"]
        )

        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        # A per-call enforce_source overrides the one the Toolkit was initialised with.
        source = enforce_source if enforce_source is not None else self._enforce_source

        if (
            not self._api_key
            and self._cash_flow_statement.empty
            and not self._custom_statements["cash_flow_statement"]
            and source == "FinancialModelingPrep"
        ):
            logger.error(
                "The requested data requires the api_key parameter to be set or the enforce_source "
                "parameter set to 'YahooFinance', consider obtaining a key with the following link: "
                "https://www.jeroenbouma.com/fmp"
                "\nThe free plan allows for 250 requests per day, a limit of 5 years and has no "
                "quarterly data. Consider upgrading your plan. You can get 15% off by using the "
                "above affiliate link which also supports the project."
            )
            return None

        if ttm:
            return self._get_ttm_statement(
                "get_cash_flow_statement",
                enforce_source,
                overwrite,
                rounding,
                common_size,
            )

        if calendar_years:
            return self._get_calendar_year_statement(
                "get_cash_flow_statement",
                enforce_source,
                overwrite,
                rounding,
                common_size,
                growth,
                lag,
                compound,
                transform,
            )

        # Correct for the case where a Portfolio ticker exists
        ticker_list = [ticker for ticker in self._tickers if ticker != "Portfolio"]

        if (
            self._cash_flow_statement.empty or overwrite
        ) and not self._custom_statements["cash_flow_statement"]:
            (
                self._cash_flow_statement,
                self._statistics_statement,
                self._invalid_tickers,
                _fy_adj,
            ) = collect_financial_statements(
                tickers=ticker_list,
                statement="cashflow",
                api_key=self._api_key,
                quarter=self._quarterly,
                start_date=self._lookback_start_date,
                end_date=self._end_date,
                rounding=None,
                fmp_statement_format=self._fmp_cash_flow_statement_generic,
                fmp_statistics_format=self._fmp_statistics_statement_generic,
                yf_statistics_format=self._yf_statistics_statement_generic,
                yf_statement_format=self._yf_cash_flow_statement_generic,
                sleep_timer=self._sleep_timer,
                user_subscription=self._fmp_plan,
                enforce_source=source,
                cache=self._cache,
            )
            self._fiscal_year_adjustments.update(_fy_adj)

            # Without statements there is nothing to convert, and the exchange rates would
            # ask for the statistics, which come with the balance sheet, again and again.
            if convert_currency and not self._cash_flow_statement.empty:
                self.get_exchange_rates(
                    period="quarterly" if self._quarterly else "yearly",
                )

                if not self._statement_currencies.empty:
                    # Cash flows at the average rate of the fiscal period (IAS 7.25), the cash held
                    # at the closing rates: the cash at the end at the rate on the period end, the
                    # cash at the beginning at the rate on the previous period end, so Cash
                    # Beginning of Period equals the Cash End of Period of the period before it.
                    # The difference is reported in Forex Changes on Cash (IAS 7.28). The first
                    # period's opening rate lies before the exchange rate data when the data starts
                    # at that period, which leaves its Cash Beginning of Period NaN.
                    self._cash_flow_statement = currencies_model.convert_currencies(
                        financial_statement_data=self._cash_flow_statement,
                        financial_statement_currencies=self._statement_currencies,
                        exchange_rate_data=self._get_statement_exchange_rates(
                            self._cash_flow_statement, rate="average"
                        ),
                        financial_statement_name="cash flow statement",
                        unconverted=self._unconverted_tickers,
                        item_exchange_rate_data={
                            "Cash End of Period": self._get_statement_exchange_rates(
                                self._cash_flow_statement, rate="closing"
                            ),
                            "Cash Beginning of Period": self._get_statement_exchange_rates(
                                self._cash_flow_statement, rate="opening"
                            ),
                        },
                    )

            self._cash_flow_statement = self._add_basket_total(
                self._remove_unfiled_periods(self._cash_flow_statement)
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        self._report_fiscal_year_ends()

        cash_flow_statement = self._cash_flow_statement

        if trailing:
            cash_flow_statement = trailing_cash_flow(
                self._cash_flow_statement, trailing
            )
            report_long_trailing(
                trailing, len(self._cash_flow_statement.columns), cash_flow_statement
            )

        if common_size and not cash_flow_statement.empty:
            # The revenue comes from the income statement, summed over the same trailing window.
            if self._income_statement.empty:
                self.get_income_statement(enforce_source=enforce_source)

            revenue = pd.DataFrame(columns=cash_flow_statement.columns, dtype=float)
            if self._income_statement.empty:
                logger.warning(
                    "The common-size cash flow statement needs the revenue of the income statement, which "
                    "could not be retrieved, so it is left empty."
                )
            else:
                revenue = trailing_sum(
                    self._income_statement.loc[
                        self._income_statement.index.get_level_values(1) == "Revenue"
                    ],
                    trailing,
                ).droplevel(1)

            cash_flow_statement = common_size_statement(cash_flow_statement, revenue)

        # The steps run before the growth, as in every other method.
        if transform:
            cash_flow_statement = transform_time_series(cash_flow_statement, transform)

        if growth:
            self._cash_flow_statement_growth = calculate_growth(
                cash_flow_statement,
                lag=lag,
                compound=compound,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            ).truncate(before=self._start_date, axis=1)

        cash_flow_statement = apply_rounding(
            cash_flow_statement, rounding if rounding is not None else self._rounding
        )

        cash_flow_statement = cash_flow_statement.truncate(
            before=self._start_date, axis=1
        )

        if len(self._tickers) == 1 and not self._cash_flow_statement.empty:
            result = (
                self._cash_flow_statement_growth.loc[self._tickers[0]]
                if growth
                else cash_flow_statement.loc[self._tickers[0]]
            )
            return result

        result = self._cash_flow_statement_growth if growth else cash_flow_statement
        return result

    @transform_result
    def get_statistics_statement(
        self,
        enforce_source: str | None = None,
        overwrite: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the filing details of each financial statement period: the reported currency, the CIK, the filing and
        acceptance dates, the fiscal period and the links to the filing.

        The filing details of a financial statement say what was filed and when, as every financial statement comes from
        a filing: the reported currency, the company's CIK, the filing and acceptance dates, the fiscal period and the
        links to the filing. With currency conversion, the Toolkit uses the reported currency to convert the financial
        statements to the currency of the historical data.

        The filing details are metadata for each period rather than financial results: they say which filing a figure
        comes from, when it was filed and the currency it was reported in. The filing date is the date a point-in-time
        analysis uses, so a figure filed later was not known earlier. Before comparing amounts across companies, check
        the reported currency, since the statements are converted from it.

        Also known as: filing details, reporting metadata, reported currency.

        Data source:
        - FinancialModelingPrep, Balance Sheet Statement (balance-sheet-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/balance-sheet-statement
        - FinancialModelingPrep, Income Statement (income-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/income-statement
        - FinancialModelingPrep, Cash Flow Statement (cash-flow-statement):
          https://site.financialmodelingprep.com/developer/docs/stable/cashflow-statement
        - Yahoo Finance, balance sheet (`Ticker.get_balance_sheet`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_balance_sheet.html
        - Yahoo Finance, income statement (`Ticker.get_income_stmt`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_income_stmt.html
        - Yahoo Finance, cash flow statement (`Ticker.get_cashflow`):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_cashflow.html

        Args:
            enforce_source (str | None, optional): Forces this specific call to use a given
                source. Options are: "FinancialModelingPrep" (Financial Modeling Prep),
                "YahooFinance" (Yahoo Finance). This takes precedence
                over the source set on the Toolkit itself, so one instance can pull historical
                data from Yahoo Finance while still using a FinancialModelingPrep
                key for the financial statements (or the other way around). Defaults to None,
                which falls back to the Toolkit's own enforce_source.
            overwrite (bool): Defines whether to overwrite the existing data. Defaults to False.
            rounding (int): Defines the number of decimal places to round the data to. Defaults to None, which uses the
                rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A pandas DataFrame with the retrieved statistics statement data.

        Notes:
            - The balance sheet statement is obtained at the same time, as it is the same API call. This reduces the
              number of API calls to FinancialModelingPrep.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_statistics_statement(show_columns=["Accepted Date"]).T
        ```

        Which returns:

        | date   | KO                  | PEP                 |
        |:-------|:--------------------|:--------------------|
        | 2021   | 2022-02-22 15:45:48 | 2022-02-09 18:03:39 |
        | 2022   | 2023-02-21 16:03:20 | 2023-02-08 18:06:37 |
        | 2023   | 2024-02-20 13:21:24 | 2024-02-08 17:58:51 |
        | 2024   | 2025-02-20 15:17:12 | 2025-02-03 18:22:47 |
        | 2025   | 2026-02-20 09:46:32 | 2026-02-02 18:07:04 |
        """
        # With a supplied balance sheet, the statistics are those of the supplied statements
        # (the Period End Date of date labelled columns), never a download that would
        # replace the balance sheet with it.
        if self._custom_statements["balance_sheet_statement"]:
            if len(self._tickers) == 1 and not self._statistics_statement.empty:
                return self._statistics_statement.loc[self._tickers[0]]

            return self._statistics_statement

        if not self._api_key and self._statistics_statement.empty:
            logger.error(
                "The requested data requires the api_key parameter to be set, consider "
                "obtaining a key with the following link: https://www.jeroenbouma.com/fmp"
                "\nThe free plan allows for 250 requests per day, a limit of 5 years and has no "
                "quarterly data. Consider upgrading your plan. You can get 15% off by using the "
                "above affiliate link which also supports the project."
            )
            return None

        if enforce_source is not None and enforce_source not in [
            "FinancialModelingPrep",
            "YahooFinance",
        ]:
            raise InvalidArgumentError(
                "The enforce_source parameter must be either 'FinancialModelingPrep' or 'YahooFinance'."
            )

        if overwrite or self._balance_sheet_statement.empty:
            # The statistics come with the balance sheet, which its own getter converts and
            # filters (point_in_time), so the two are never retrieved apart.
            self.get_balance_sheet_statement(
                enforce_source=enforce_source,
                overwrite=overwrite,
                rounding=rounding,
            )

        if self._remove_invalid_tickers:
            self._tickers = [
                ticker
                for ticker in self._tickers
                if ticker not in self._invalid_tickers
            ]

        statistics_statement = self._remove_unfiled_periods(self._statistics_statement)

        # Retrieved from the lookback start for the trailing and growth figures, but shown
        # from the start date like the statements themselves.
        if not statistics_statement.empty:
            statistics_statement = statistics_statement.truncate(
                before=self._start_date, axis=1
            )

        if len(self._tickers) == 1 and not statistics_statement.empty:
            return statistics_statement.loc[self._tickers[0]]

        return statistics_statement

    def get_normalization_files(
        self, path: str = "", show_columns: str | list[str] | None = None
    ):
        """
        Copy the normalization files, which map the financial statement fields of the data source, to a folder.

        The normalization files map the financial statement fields of the data source to the line items of the Finance
        Toolkit. A copy of them is the starting point for supplying your own datasets, as the
        [external datasets guide](https://www.jeroenbouma.com/projects/financetoolkit/docs/external-datasets)
        explains.

        By default the files are copied to the 'Downloads' folder. They are also available without a Toolkit instance,
        with `from financetoolkit import get_normalization_files`.

        Args:
            path (str, optional): The folder to save the files to. Defaults to "", which
                saves them to the 'Downloads' folder of your home directory.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            None: The four csv files (balance, income, cash and statistics) are saved to
            the chosen folder.
        """
        _get_normalization_files(path)

    def _get_module_statement(self, statement: str, module: str) -> pd.DataFrame:
        """
        Returns a financial statement for the Ratios or Models module, retrieving it when a
        calculation first needs it. When the statement cannot be retrieved, the other
        statements are retrieved as well to tell whether any data is available at all.

        Args:
            statement (str): "balance_sheet_statement", "income_statement" or
                "cash_flow_statement".
            module (str): "Ratios" or "Models", the module the statement is for.

        Returns:
            pd.DataFrame: The statement, which is empty when only it could not be retrieved.

        Raises:
            ValueError: When an API key is required but missing, or when none of the
                statements can be retrieved.
        """
        if getattr(self, f"_{statement}").empty:
            if self._point_in_time_excluded and all(
                ticker in self._point_in_time_excluded
                for ticker in self._tickers
                if ticker not in ("Portfolio", "Total")
            ):
                raise ValueError(
                    f"With point_in_time, {', '.join(self._point_in_time_excluded)} have no filing dates "
                    f"from FinancialModelingPrep and are left out, so the {module} class has no financial "
                    "statements to calculate this from."
                )
            if not self._api_key and self._enforce_source == "FinancialModelingPrep":
                raise ValueError(
                    "The ratios class requires an API key from FinancialModelPrep if you wish to enforce the usage. "
                    "of Financial Modeling Prep. Get an API key here: https://www.jeroenbouma.com/fmp"
                )

            logger.info("Obtaining financial statements")
            getattr(self, f"get_{statement}")()
        else:
            self._report_fiscal_year_ends()

        if getattr(self, f"_{statement}").empty:
            statements = [
                "balance_sheet_statement",
                "income_statement",
                "cash_flow_statement",
            ]
            for other in statements:
                if other != statement and getattr(self, f"_{other}").empty:
                    getattr(self, f"get_{other}")()

            if all(getattr(self, f"_{other}").empty for other in statements):
                if any(self._custom_statements.values()):
                    raise ValueError(
                        f"The supplied financial statements hold no data for {', '.join(self._tickers)} "
                        f"between {self._start_date} and {self._end_date}, so the {module} class "
                        "cannot calculate this."
                    )
                raise ValueError(
                    f"The datasets could not be populated and therefore the {module} class cannot "
                    "calculate this. This is usually because no tickers are equities, you have "
                    "reached the API limit or entered an invalid API key."
                )

        # The Ratios and Models read the diluted share count wherever they need shares, so
        # a provider that reports only the basic count gets it there; the statement itself
        # is shown as reported.
        if statement == "income_statement":
            return fill_diluted_shares(self._income_statement)

        return getattr(self, f"_{statement}")

    def _get_statement_tickers(self, module: str) -> list[str]:
        """
        Returns the tickers with financial statements, which leaves out those without (such as
        ETFs). The statements hold the same tickers, so the first one already retrieved names
        them; otherwise the balance sheet statement is retrieved.

        Args:
            module (str): "Ratios" or "Models", the module the tickers are for.

        Returns:
            list[str]: The tickers of the financial statements.
        """
        retrieved = [
            statement
            for statement in (
                self._balance_sheet_statement,
                self._income_statement,
                self._cash_flow_statement,
            )
            if not statement.empty
        ]
        statement = (
            retrieved[0]
            if retrieved
            else self._get_module_statement("balance_sheet_statement", module)
        )

        return statement.index.get_level_values(0).unique().tolist()

    def _get_module_historical_data(
        self, period: str, report: bool = True
    ) -> pd.DataFrame:
        """
        Returns the historical data of a period for the modules, retrieved when a calculation
        first asks for that period. The daily data is downloaded once and the weekly, monthly,
        quarterly and yearly data is converted from it; the intraday data is only downloaded
        when the Toolkit has an `intraday_period`. Every period covers the start to the end date
        of the Toolkit, as the historical data returns it, also when the historical data was
        supplied over a longer range.

        Args:
            period (str): "intraday", "daily", "weekly", "monthly", "quarterly", "yearly" or
                "all" (the whole date range as one period).
            report (bool, optional): Whether to log a period without data or with a day or two
                of daily prices. A module reports it when it loads the period for a
                calculation; a lookup of the tickers does not, so a calculation reports it
                once. Defaults to True.

        Returns:
            pd.DataFrame: The historical data of the period, empty for intraday data without an
            intraday_period.

        Raises:
            InvalidArgumentError: For any other period, naming the periods.
        """
        if period == "intraday":
            if self._intraday_period:
                self.get_intraday_data(period=self._intraday_period)
            return self._intraday_historical_data

        # The whole date range as one period (period="all" of the modules), converted from the
        # daily data of the range, which reports what it lacks.
        if period == WHOLE_RANGE_PERIOD:
            daily_historical_data = self._get_module_historical_data("daily", report)
            if daily_historical_data.empty:
                return daily_historical_data
            return _convert_daily_to_other_period(
                period=period,
                daily_historical_data=daily_historical_data,
                rounding=None,
                return_column=(
                    self._daily_historical_data_params[1]
                    if self._daily_historical_data_params
                    else "Adj Close"
                ),
            )

        # A period outside these is a mistake in the call, not missing data, so it raises.
        check_period(period, ("daily", "weekly", "monthly", "quarterly", "yearly"))

        self.get_historical_data(period=period)

        historical_data = getattr(self, f"_{period}_historical_data")

        # Supplied daily data is stored over its full range; the rows outside the dates would
        # otherwise enter whole-sample measures (such as a maximum drawdown with
        # within_period=False). Data in range is returned as the same frame.
        if period == "daily" and not historical_data.empty:
            within = historical_data.loc[self._start_date : self._end_date]
            if len(within) != len(historical_data):
                historical_data = within

        # An empty period, or a day or two of daily prices, otherwise surfaces as an empty or all-NaN result of every calculation on it without a reason. It is logged on every calculation that loads the period, never once per Toolkit, as the MCP server keeps a Toolkit for many requests.  # noqa: E501
        if not report:
            return historical_data

        observations = len(historical_data.dropna(how="all"))
        if historical_data.empty:
            logger.warning(
                "There is no %s historical data between %s and %s. Please check the start and end "
                "date of the Toolkit against the dates the tickers have prices for.",
                period,
                self._start_date,
                self._end_date,
            )
        elif period == "daily" and observations < MINIMUM_DAILY_OBSERVATIONS:
            logger.warning(
                "There are only %s daily observations between %s and %s, fewer than the %s that "
                "give two returns, so the measures of returns and most technical indicators are "
                "NaN. Please choose an earlier start date or a later end date.",
                observations,
                self._start_date,
                self._end_date,
                MINIMUM_DAILY_OBSERVATIONS,
            )

        return historical_data

    def _get_close_in_eps_currency(self, closes: pd.DataFrame) -> pd.DataFrame:
        """
        Returns the traded close of each ticker in the currency and unit FinancialModelingPrep
        publishes its EPS in, so an EPS can be divided by it. The EPS of a listing in US dollars
        is in dollars (that of a depositary receipt, such as TM or TSM, per receipt), and that of
        any other listing in the currency the company reports in: AZN.L and SHEL.L in dollars and
        BARC.L in pounds, while the prices of the three are in pence. The close is converted with
        the exchange rates and minor units (GBp, ZAc, ILA) that convert the financial statements
        to the currency of the prices, at the rate of each day. A
        company that changed the currency it reports in has each day converted from the
        currency of the period an announcement on that day reports on: the latest quarter ended
        by then or, with yearly statements, the year in which the quarter before the day ended.
        Without the currency a company reports in, its EPS is taken to be in the major unit of
        the prices.

        Args:
            closes (pd.DataFrame): The daily close per ticker (columns), in the currency of the
                Toolkit or, without one, as listed.

        Returns:
            pd.DataFrame: The close per ticker in the currency and unit of its EPS.
        """
        listed = self._get_listing_currencies(as_listed=True)
        tickers = [ticker for ticker in closes.columns if ticker in self._tickers]
        in_dollars = [
            ticker
            for ticker in tickers
            if currencies_model.get_major_currency(str(listed.get(ticker))) == "USD"
        ]
        others = [ticker for ticker in tickers if ticker not in in_dollars]
        closes = closes.copy()

        if in_dollars and self._currency:
            closes[in_dollars] = (
                self._get_listed_historical_data("daily")["Close"]
                .reindex(columns=in_dollars)
                .reindex(closes.index)
            )

        if not others:
            return closes

        self.get_exchange_rates()
        rates = (
            self._daily_exchange_rate_data["Adj Close"]
            if not self._daily_exchange_rate_data.empty
            else pd.DataFrame()
        )

        period_pairs = self._statement_currencies.attrs.get("pairs")
        period_end_dates = (
            self._get_period_end_dates(self._statistics_statement)
            if isinstance(period_pairs, pd.DataFrame)
            else pd.DataFrame()
        )

        for ticker in others:
            pair = self._statement_currencies.get(ticker)
            day_pairs = pd.Series(pair, index=closes.index, dtype=object)

            if ticker in period_end_dates.index:
                # A company that changes its reporting currency publishes the EPS of each period in the currency of that period, so with quarters each day takes the pair of the latest quarter ended by then, the one an announcement reports on. The days before the first period end take the pair of the first period.  # noqa: E501
                ends = period_end_dates.loc[ticker]
                pairs = currencies_model.get_period_currencies(
                    self._statement_currencies, ticker, period_end_dates.columns
                )
                known = ends.notna().to_numpy() & pairs.notna().to_numpy()
                by_end = (
                    pd.Series(
                        pairs[known].to_numpy(),
                        index=pd.PeriodIndex(ends[known], freq="D"),
                        dtype=object,
                    )
                    .sort_index()
                    .groupby(level=0)
                    .last()
                )
                changed = not by_end.empty and (by_end != by_end.iloc[0]).any()
                if changed and self._quarterly:
                    day_pairs = (
                        by_end.reindex(by_end.index.union(closes.index))
                        .ffill()
                        .bfill()
                        .reindex(closes.index)
                    )
                elif changed:
                    # A year also holds the interim announcements made during it, so a day takes the year in which the quarter before it ended (the first year end on or after the day a quarter earlier): the results of the fourth quarter, announced in February, stay with the year before.  # noqa: E501
                    quarter_before = closes.index - QUARTER_DAYS
                    day_pairs = pd.Series(
                        by_end.reindex(by_end.index.union(quarter_before))
                        .bfill()
                        .ffill()
                        .reindex(quarter_before)
                        .to_numpy(),
                        index=closes.index,
                        dtype=object,
                    )

            rate = pd.Series(float("nan"), index=closes.index)
            converted = False
            for day_pair in day_pairs.dropna().unique():
                if isinstance(day_pair, str) and day_pair in rates.columns:
                    converted = True
                    rate = rate.where(
                        day_pairs != day_pair,
                        rates[day_pair]
                        .reindex(rates.index.union(closes.index))
                        .ffill()
                        .reindex(closes.index)
                        * currencies_model.get_minor_unit_factor(
                            day_pair[:3], day_pair[3:6]
                        ),
                    )
            if not converted:
                rate = currencies_model.MINOR_CURRENCY_UNITS.get(
                    str(self._currency or listed.get(ticker)), ("", 1)
                )[1]
            closes[ticker] = closes[ticker] / rate

        return closes

    def _get_listed_historical_data(self, period: str) -> pd.DataFrame:
        """
        Returns the daily or yearly historical data in each ticker's listing currency, also when
        the Toolkit has a currency. The Options module calculates on these prices, so its strikes,
        option prices and Greeks are those of the contracts its option chains list.

        Args:
            period (str): "daily" or "yearly".

        Returns:
            pd.DataFrame: The historical data of the period as listed, from the start to the end
            date of the Toolkit.
        """
        if not self._currency:
            return self._get_module_historical_data(period)

        self._get_module_historical_data("daily")
        listed = self._listed_daily_historical_data

        if listed.empty or period == "daily":
            return listed.loc[self._start_date : self._end_date]

        return _convert_daily_to_other_period(
            period=period,
            daily_historical_data=listed,
            start=self._start_date,
            end=self._end_date,
            rounding=None,
            return_column=(self._daily_historical_data_params or (None, "Adj Close"))[
                1
            ],
        ).loc[self._start_date : self._end_date]

    def _get_currency_returns(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """
        Returns what the currency contribution of the Performance module splits, for a
        Toolkit with a currency: the daily returns in the currency each ticker is listed in
        and in the currency of the Toolkit, read together so that both are of the same
        prices, and the tickers listed in the currency of the Toolkit itself or a unit of
        it (pence for pounds), whose exchange rate is fixed. A ticker without a known
        currency (an index such as ^STOXX50E) or that is a rate (a currency pair) is not
        converted, so its return is in neither list; a logged warning names it and says
        which of the two it is.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame, list[str]]: The daily returns as listed, the
                daily returns in the currency of the Toolkit and the tickers listed in it.
        """
        returns = self._get_module_historical_data("daily")["Return"]
        listed_returns = self._get_listed_historical_data("daily")["Return"]
        currencies = self._get_price_currencies(list(returns.columns))
        unknown = {
            ticker: str(self._benchmark_ticker if ticker == "Benchmark" else ticker)
            for ticker in returns.columns
            if ticker not in currencies
        }
        # Left as they are on purpose (see _get_price_currencies), which is no missing data.
        rates = [
            symbol
            for symbol in unknown.values()
            if symbol in TREASURY_YIELD_TICKERS
            or currencies_model.is_currency_pair(symbol)
        ]

        # Worded as the warnings on unconverted prices, which the MCP server shows.
        for symbols, one, several in (
            (
                rates,
                "is a rate rather than a price in a currency",
                "are rates rather than prices in a currency",
            ),
            (
                [symbol for symbol in unknown.values() if symbol not in rates],
                "has no known currency",
                "have no known currency",
            ),
        ):
            if symbols:
                single = len(symbols) == 1
                logger.warning(
                    "%s %s, so %s not converted to %s and %s no currency contribution.",
                    ", ".join(symbols),
                    one if single else several,
                    "its returns are" if single else "their returns are",
                    self._currency,
                    "it has" if single else "they have",
                )

        return (
            listed_returns.drop(columns=list(unknown), errors="ignore"),
            returns.drop(columns=list(unknown)),
            [
                ticker
                for ticker, currency in currencies.items()
                # In pence (GBp) is in pounds, as cents (ZAc) are in rand: the exchange
                # rate between a currency and a unit of it is fixed.
                if currencies_model.get_major_currency(str(currency)).upper()
                == str(self._currency).upper()
            ],
        )

    def _get_price_currencies(self, tickers: list[str]) -> dict[str, str]:
        """
        Returns the currency the prices of each ticker of the historical data are listed in,
        the Benchmark included. It is the currency of the historical statistics, and for a
        currency or crypto pair without one (FinancialModelingPrep has no profile for BTCUSD)
        the one its symbol ends in. A ticker without a currency is left out, and so are a
        Treasury yield and a currency pair (EURUSD), which are rates rather than prices. The
        currencies are retrieved once per set of tickers.

        Args:
            tickers (list[str]): The tickers of the historical data.

        Returns:
            dict[str, str]: The currency per ticker, e.g. {"VOD.L": "GBp", "Benchmark": "USD"}.
        """
        if self._price_currencies is not None and set(tickers) <= set(
            self._price_currencies["tickers"]
        ):
            return {
                ticker: currency
                for ticker, currency in self._price_currencies["currencies"].items()
                if ticker in tickers
            }

        symbols = {
            ticker: self._benchmark_ticker if ticker == "Benchmark" else ticker
            for ticker in tickers
        }
        known = self._known_price_currencies
        if not set(symbols.values()) <= set(known):
            listed = self._get_listing_currencies(as_listed=True).to_dict()
            if self._benchmark_ticker and "Benchmark" in tickers:
                listed["Benchmark"] = (
                    self._other_toolkit(
                        [self._benchmark_ticker], self._start_date, self._end_date
                    )
                    ._get_listing_currencies()
                    .get(self._benchmark_ticker)
                )
            for ticker, symbol in symbols.items():
                listing = listed.get(ticker)
                if not isinstance(listing, str) or not listing:
                    listing = currencies_model.get_quote_currency(symbol)
                # A currency found earlier stays: a lookup that fails once (a rate limit)
                # does not leave one scenario of a stress test unconverted.
                if listing and symbol not in known:
                    known[symbol] = listing

        # A currency pair is an exchange rate, which stays as it is quoted: converted like a
        # share quoted in its second currency, EURUSD in euros would be 1.0 on every day.
        currencies = {
            ticker: known[symbol]
            for ticker, symbol in symbols.items()
            if symbol in known
            and symbol not in TREASURY_YIELD_TICKERS
            and not currencies_model.is_currency_pair(symbol)
        }

        self._price_currencies = {"tickers": list(tickers), "currencies": currencies}

        return currencies

    def _get_exchange_rates(
        self, currencies: dict[str, str], currency: str | None = None
    ) -> pd.DataFrame:
        """
        Returns the daily exchange rates that convert these currencies to the currency of the
        Toolkit, or to another currency. They start ten days before the prices the technical
        indicators look back on (`PRICE_LOOKBACK_DAYS` before the start date), so the first days
        have the last rate before them, and run up to today, so a quote or profile takes the
        latest rate. The rates up to the end date and those of the last month are asked apart,
        as one request from long ago up to today would have more rows than FinancialModelingPrep
        returns. They are retrieved once and again only for a rate that is not among them.

        Args:
            currencies (dict[str, str]): The currency per ticker, e.g. {"VOD.L": "GBp"}.
            currency (str | None, optional): The currency to convert to. Defaults to None,
                which uses the currency of the Toolkit.

        Returns:
            pd.DataFrame: A column per rate needed (e.g. EURUSD=X), empty for a rate that
                is not found.
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.portfolio import portfolio_model  # noqa: PLC0415

        rate_tickers = portfolio_model.get_exchange_rate_tickers(
            currencies, currency or self._currency
        )
        if set(rate_tickers) <= set(self._price_exchange_rates.columns):
            return self._price_exchange_rates[rate_tickers]

        exchange_rates = pd.DataFrame(columns=rate_tickers, dtype=float)
        today = datetime.now().strftime("%Y-%m-%d")
        # The rates of the prices are asked up to the end date and the latest rates apart: a
        # request from long ago up to today has more rows than FinancialModelingPrep returns,
        # which leaves only Yahoo Finance's shorter history (EURUSD from December 2003).
        ranges = [
            (
                (
                    datetime.strptime(self._start_date, "%Y-%m-%d")
                    - timedelta(days=PRICE_LOOKBACK_DAYS + 10)
                ).strftime("%Y-%m-%d"),
                self._end_date,
            )
        ]
        if self._end_date < today:
            ranges.append(
                (
                    max(
                        self._end_date,
                        (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
                    ),
                    today,
                )
            )
        for start, end in ranges if rate_tickers else []:
            rates = self._other_toolkit(rate_tickers, start, end).get_historical_data(
                period="daily"
            )
            if rates.empty:
                continue
            # One rate comes back without the ticker level.
            rates = (
                rates[["Adj Close"]].set_axis(rate_tickers, axis=1)
                if len(rate_tickers) == 1
                else rates["Adj Close"].reindex(columns=rate_tickers)
            )
            exchange_rates = (
                rates if exchange_rates.empty else exchange_rates.combine_first(rates)
            )

        # Only the rates found are kept, so a rate that was not is retrieved again.
        self._price_exchange_rates = exchange_rates.dropna(axis=1, how="all")

        return exchange_rates

    def _convert_to_currency(
        self,
        daily_historical_data: pd.DataFrame,
        start: str | None,
        return_column: str,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Converts daily historical data from the currency each ticker and the Benchmark is
        listed in to the currency of the Toolkit at the exchange rate of each day (see
        `historical_model.convert_historical_data_currency`), as it is retrieved.

        A ticker without a known currency (an index such as ^STOXX50E) is not converted, and
        prices without an exchange rate (from before it starts, or of a rate there is none
        of) are left out; the warnings say both.

        Args:
            daily_historical_data (pd.DataFrame): The daily historical data as listed, with
                (column, ticker) columns.
            start (str | None): The date the Cumulative Return starts from, None for the first
                date of the data.
            return_column (str): The column the Return is calculated from.

        Returns:
            tuple[pd.DataFrame, list[str]]: The daily historical data in the currency and the
                warnings about the tickers left unconverted or without prices.
        """
        tickers = daily_historical_data.columns.get_level_values(1).unique().tolist()
        currencies = self._get_price_currencies(tickers)
        exchange_rates = self._get_exchange_rates(currencies)
        converted = _convert_historical_data_currency(
            daily_historical_data=daily_historical_data,
            currencies=currencies,
            currency=self._currency,
            exchange_rates=exchange_rates,
            start=start,
            end=self._end_date,
            return_column=return_column,
        )

        listed = daily_historical_data[return_column].notna()
        unconverted = listed & converted[return_column].isna()
        warnings = []

        unknown = [
            self._benchmark_ticker if ticker == "Benchmark" else ticker
            for ticker in tickers
            if ticker not in currencies
            and (self._benchmark_ticker if ticker == "Benchmark" else ticker)
            not in TREASURY_YIELD_TICKERS
            and not currencies_model.is_currency_pair(
                self._benchmark_ticker if ticker == "Benchmark" else ticker
            )
            and listed[ticker].any()
        ]
        if unknown:
            warnings.append(
                f"No currency found for {', '.join(unknown)}: the currency of their prices "
                f"is unknown, so they are not converted to {self._currency}."
            )

        # An exchange rate there is none of leaves a ticker without prices, and one that
        # starts after the prices leaves them without a value up to a date of its own.
        without = [
            ticker
            for ticker in tickers
            if listed[ticker].any() and unconverted[ticker][listed[ticker]].all()
        ]
        if without:
            warnings.append(
                f"No exchange rate to {self._currency} is available for "
                + ", ".join(
                    f"{self._benchmark_ticker if ticker == 'Benchmark' else ticker} "
                    f"({currencies.get(ticker)})"
                    for ticker in without
                )
                + f", so they have no prices in {self._currency}."
            )
        late = unconverted.drop(columns=without)
        last_unconverted = late[::-1].idxmax()[late.any()]
        for date in sorted(set(last_unconverted)):
            names = ", ".join(
                self._benchmark_ticker if ticker == "Benchmark" else ticker
                for ticker in last_unconverted.index[last_unconverted == date]
            )
            warnings.append(
                f"No exchange rate to {self._currency} is available up to {date} for "
                f"{names}, so their prices up to that date are left out and their returns "
                "start after it."
            )

        return converted, warnings

    def _get_currency_prices(self) -> pd.DataFrame:
        """
        Returns the daily Adj Close in the currency of the Toolkit for a valuation at a date,
        as the start and the end of a stress scenario are: every date has the last price of
        each converted ticker at the exchange rate of that date, also a date the ticker did
        not trade and a date only the exchange rates have. A ticker that needs no exchange
        rate (and a yield) keeps its own dates.

        The historical data keeps the rate of the last trading day
        on a date a ticker did not trade, as its returns are those between trading days;
        valued at such a date, a holding has moved with the rate.

        Returns:
            pd.DataFrame: The Adj Close per date (rows) and ticker (columns), without rows
                when there are no prices.

        Raises:
            ValueError: When none of the tickers has an exchange rate, naming the rates.
        """
        # Imported when first used, so the Finance Toolkit loads only what is needed.
        from financetoolkit.portfolio import portfolio_model  # noqa: PLC0415

        self.get_historical_data(period="daily")
        listed = self._listed_daily_historical_data

        if listed.empty:
            return pd.DataFrame(columns=self._tickers)

        prices = listed["Adj Close"].loc[self._start_date : self._end_date]
        currencies = self._get_price_currencies(prices.columns.tolist())
        exchange_rates = self._get_exchange_rates(currencies)
        dated = exchange_rates.loc[: self._end_date].dropna(how="all").index
        if len(dated) and len(prices):
            prices = prices.reindex(prices.index.union(dated[dated >= prices.index[0]]))
        # Only a price that is converted is carried to the dates after it, where its value
        # moves with the rate; carried as well, a yield would count twice in an average.
        rated = [
            ticker
            for ticker in prices.columns
            if portfolio_model.get_exchange_rate_ticker(
                self._currency, currencies.get(ticker) or self._currency
            )
        ]
        prices[rated] = prices[rated].ffill()

        converted = _convert_prices_currency(
            prices, currencies, self._currency, exchange_rates
        )

        if prices.notna().to_numpy().any() and not converted.notna().to_numpy().any():
            raise ValueError(
                f"No exchange rate to {self._currency} is available between "
                f"{self._start_date} and {self._end_date} for {', '.join(prices.columns)} "
                f"({', '.join(exchange_rates.columns)}), so there are no prices in "
                f"{self._currency}."
            )

        return converted

    def _get_market_caps(self) -> tuple[pd.Series, str] | None:
        """
        Returns today's market capitalization of every ticker from the profiles, in one
        currency, so they can be added up: the currency of the Toolkit, which the profiles
        are already in, or otherwise USD, at the latest exchange rate when the tickers are
        listed in more than one currency (a market cap is in the major unit, pounds for a
        London listing).

        Returns:
            tuple[pd.Series, str] | None: The market cap per ticker and its currency, None
                without profiles.
        """
        profile = self.get_profile()
        if (
            profile is None
            or profile.empty
            or "Market Capitalization" not in profile.index
        ):
            return None
        market_caps = profile.loc[["Market Capitalization"]]
        listed = (
            {
                currencies_model.get_major_currency(currency)
                for currency in profile.loc["Currency"]
                if isinstance(currency, str) and currency
            }
            if "Currency" in profile.index
            else set()
        )
        if self._currency or len(listed) <= 1:
            currency = self._currency or (listed.pop() if listed else "")
        else:
            currency = "USD"
            market_caps = self._convert_at_latest_rate(
                market_caps, [], ("Market Capitalization",), currency
            )
        return (
            pd.to_numeric(market_caps.loc["Market Capitalization"], errors="coerce"),
            currency,
        )

    def _convert_at_latest_rate(
        self,
        data: pd.DataFrame,
        price_rows: list[str],
        major_rows: tuple[str, ...] = (),
        currency: str | None = None,
    ) -> pd.DataFrame:
        """
        Converts the amounts of a company profile, quote or price target, which are those of
        today, from the currency each ticker is listed in to the currency of the Toolkit (or
        another currency) at the latest exchange rate.

        Args:
            data (pd.DataFrame): The data, with the tickers as columns.
            price_rows (list[str]): The rows quoted as the prices are, in pence for a London
                listing.
            major_rows (tuple[str, ...], optional): The rows in the major unit of the listing
                currency, pounds for a London listing, such as the market cap. Defaults to ().
            currency (str | None, optional): The currency to convert to. Defaults to None,
                which uses the currency of the Toolkit.

        Returns:
            pd.DataFrame: The data with these rows in the currency and a "Currency" row
                naming it; the data as it is without a currency.
        """
        currency = currency or self._currency
        if not currency or data is None or data.empty:
            return data

        tickers = data.columns.tolist()
        currencies = self._get_price_currencies(tickers)
        exchange_rates = self._get_exchange_rates(currencies, currency)
        today = pd.PeriodIndex([datetime.now().strftime("%Y-%m-%d")], freq="D")
        factors = _convert_prices_currency(
            pd.DataFrame(1.0, index=today, columns=tickers),
            currencies,
            currency,
            exchange_rates,
        ).iloc[0]
        major_factors = _convert_prices_currency(
            pd.DataFrame(1.0, index=today, columns=tickers),
            {
                ticker: currencies_model.get_major_currency(listing)
                for ticker, listing in currencies.items()
            },
            currency,
            exchange_rates,
        ).iloc[0]

        converted = data.copy()
        for rows, factor in ((price_rows, factors), (list(major_rows), major_factors)):
            for row in [row for row in rows if row in converted.index]:
                converted.loc[row] = (
                    pd.to_numeric(converted.loc[row], errors="coerce") * factor
                ).to_numpy()

        # A profile's 52-week range is a text such as "164.08-260.10".
        if "Range" in converted.index:
            for ticker in tickers:
                bounds = str(converted.loc["Range", ticker]).split("-")
                with contextlib.suppress(ValueError):
                    converted.loc["Range", ticker] = "-".join(
                        str(round(float(bound) * factors[ticker], 4))
                        for bound in bounds
                    )

        # A currency pair keeps the currency it is quoted in, as its rate is not converted.
        if "Currency" in converted.index:
            converted.loc[
                "Currency",
                [
                    ticker
                    for ticker in tickers
                    if not currencies_model.is_currency_pair(ticker)
                ],
            ] = currency

        return converted

    def _point_in_time_analyst_estimates(self, estimates: pd.DataFrame) -> pd.DataFrame:
        """
        Keeps the analyst estimates that were known on the end date when `point_in_time` is set.

        FinancialModelingPrep has no history of the estimates: it gives today's consensus for
        every fiscal year, including the years already reported. They are therefore only known
        when the end date lies within `ANALYST_ESTIMATES_POINT_IN_TIME_DAYS` of today, and then
        only for the fiscal periods after each ticker's last period filed by the end date: an
        estimate for a period already filed is the one the analysts hold today, not the one
        they held before the filing. A ticker without filed periods (see "Point in time" on the
        Toolkit) keeps no estimates. With an earlier end date nothing is known, which is
        logged once.

        Args:
            estimates (pd.DataFrame): The analyst estimates, with (ticker, item) as index and
                the periods as columns.

        Returns:
            pd.DataFrame: The estimates known on the end date; empty when none were.
        """
        if not self._point_in_time or estimates.empty:
            return estimates

        end_date = pd.Timestamp(self._end_date)
        earliest_end_date = pd.Timestamp.today().normalize() - pd.Timedelta(
            days=ANALYST_ESTIMATES_POINT_IN_TIME_DAYS
        )

        if end_date < earliest_end_date:
            if not self._analyst_estimates_point_in_time_logged:
                self._analyst_estimates_point_in_time_logged = True
                logger.warning(
                    "With point_in_time, analyst estimates are left out for an end date before %s: "
                    "FinancialModelingPrep only has today's estimates, not those known on %s, so "
                    "everything calculated from them is empty.",
                    earliest_end_date.strftime("%Y-%m-%d"),
                    end_date.strftime("%Y-%m-%d"),
                )
            return pd.DataFrame()

        if self._balance_sheet_statement.empty:
            self.get_balance_sheet_statement()

        availability = self._get_availability_dates()

        if availability.empty:
            return pd.DataFrame()

        filed = (availability <= end_date).fillna(False).astype(bool)
        last_filed = filed.apply(
            lambda row: row[row].index.max() if row.any() else None, axis=1
        ).dropna()

        periods = pd.PeriodIndex(
            estimates.columns.astype(str), freq=availability.columns.freq
        )
        known = pd.DataFrame(
            [
                (
                    periods > last_filed[ticker]
                    if ticker in last_filed.index
                    else [False] * len(periods)
                )
                for ticker in estimates.index.get_level_values(0)
            ],
            index=estimates.index,
            columns=estimates.columns,
        )

        estimates = estimates.where(known).loc[known.any(axis=1), known.any(axis=0)]

        return estimates if not estimates.empty else pd.DataFrame()

    def _convert_analyst_estimates(self, estimates: pd.DataFrame) -> pd.DataFrame:
        """
        Converts the analyst estimates from the currency each company reports in to the
        currency of the Toolkit, or without one to the currency of its prices when the
        financial statements are converted (`convert_currency`), at the exchange rate of the
        end date, the rate of the last price of the historical data. A forward P/E then
        divides a price by earnings in the same currency, also for a company listed in
        another currency than it reports in. The numbers of analysts stay as they are.

        Args:
            estimates (pd.DataFrame): The analyst estimates, with (ticker, item) as index and
                the periods as columns.

        Returns:
            pd.DataFrame: The estimates in the currency of the Toolkit or of the prices; the
                estimates as they are without a conversion or without the currencies the
                companies report in.
        """
        if not (self._currency or self._convert_currency) or estimates.empty:
            return estimates

        self.get_exchange_rates()
        if self._statement_currencies.empty or self._daily_exchange_rate_data.empty:
            return estimates

        latest = (
            self._daily_exchange_rate_data["Adj Close"]
            .loc[: self._end_date]
            .ffill()
            .iloc[-1]
        )

        return currencies_model.convert_currencies(
            financial_statement_data=estimates,
            financial_statement_currencies=self._statement_currencies,
            exchange_rate_data=pd.DataFrame(
                [latest.to_numpy()] * len(estimates.columns),
                index=estimates.columns,
                columns=latest.index,
            ),
            items_not_to_adjust=[
                item
                for item in estimates.index.get_level_values(1).unique()
                if str(item).startswith("Number of Analysts")
            ],
            financial_statement_name="analyst estimates",
        )

    def _get_lookback_historical_data(self, period: str) -> pd.DataFrame:
        """
        Returns the historical data of a period for the Technicals module and the daily
        ratios: the prices of the other modules preceded by the `PRICE_LOOKBACK_DAYS` before the
        start date. An indicator smoothed with Wilder's method or an exponential moving
        average (RSI, ATR, ADX, MACD and others) depends on every earlier price and a moving
        average needs its window of prices before it exists, so an indicator calculated from
        the start date alone would differ, for months, from the same indicator on the same day
        with an earlier start date; the daily dividend yield likewise sums the dividends of the
        year before each day. The values are calculated from these earlier prices and returned
        from the start date. Pre-supplied daily data is used from its first row to the end
        date, so that its rows before the start date serve as these earlier prices; the other
        periods of pre-supplied data and intraday data are used as the other modules get them.

        Args:
            period (str): "intraday", "daily", "weekly", "monthly", "quarterly" or "yearly".

        Returns:
            pd.DataFrame: The historical data of the period, from before the start date.

        Raises:
            InvalidArgumentError: For any other period, naming the periods.
        """
        if period == "intraday" or not self._historical.empty:
            if period == "daily" and not self._historical.empty:
                # Loaded as the other modules load it, which reports a range without prices.
                self._get_module_historical_data("daily")
                return self._daily_historical_data.loc[: self._end_date]
            return self._get_module_historical_data(period)

        # A period outside these is a mistake in the call, not missing data, so it raises.
        check_period(period, ("daily", "weekly", "monthly", "quarterly", "yearly"))

        daily_historical_data = self._get_module_historical_data("daily")
        settings = self._daily_historical_data_params

        if daily_historical_data.empty or settings is None:
            return daily_historical_data

        enforce_source, return_column, include_dividends, fill_nan = settings
        params = (settings, self._start_date, self._end_date)

        if self._lookback_historical_data_params != params:
            warmup_start = (
                datetime.strptime(self._start_date, "%Y-%m-%d")
                - timedelta(days=PRICE_LOOKBACK_DAYS)
            ).strftime("%Y-%m-%d")

            # With the cache, only the prices before the start date are downloaded.
            warmup_historical_data, _ = _get_historical_data(
                tickers=(
                    self._tickers + [self._benchmark_ticker]
                    if self._benchmark_ticker
                    else self._tickers
                ),
                api_key=self._api_key,
                enforce_source=enforce_source,
                start=warmup_start,
                end=self._end_date,
                interval="1d",
                return_column=return_column,
                include_dividends=include_dividends,
                fill_nan=fill_nan,
                rounding=None,
                sleep_timer=self._sleep_timer,
                show_ticker_separation=True,
                show_errors=False,
                user_subscription=self._fmp_plan,
                cache=self._cache,
            )

            # The same tickers as the other modules, in the same currency; without earlier
            # prices, their prices.
            if warmup_historical_data.empty:
                warmup_historical_data = daily_historical_data
            else:
                warmup_historical_data = (
                    warmup_historical_data.rename(
                        columns={self._benchmark_ticker: "Benchmark"}, level=1
                    )
                    .rename_axis("Date")
                    .reindex(columns=daily_historical_data.columns)
                )
                # Its warnings are those of the daily data, which every request logs.
                if self._currency:
                    warmup_historical_data, _ = self._convert_to_currency(
                        warmup_historical_data, None, return_column
                    )

            self._lookback_historical_data = {"daily": warmup_historical_data}
            self._lookback_historical_data_params = params

        if period not in self._lookback_historical_data:
            self._lookback_historical_data[period] = _convert_daily_to_other_period(
                period=period,
                daily_historical_data=self._lookback_historical_data["daily"],
                end=self._end_date,
                rounding=None,
                return_column=return_column,
            )

        return self._lookback_historical_data[period]

    def _get_module_risk_free_rate(self, period: str) -> pd.DataFrame:
        """
        Returns the risk free rate of a period for the modules, retrieved with the historical
        data of that period when a calculation first asks for it.

        Args:
            period (str): "daily", "weekly", "monthly", "quarterly", "yearly" or "all" (the
                whole date range as one period).

        Returns:
            pd.DataFrame: The risk free rate of the period.

        Raises:
            InvalidArgumentError: For any other period, naming the periods.
        """
        # The whole date range as one period, the average of the daily rate over the range.
        if period == WHOLE_RANGE_PERIOD:
            daily_rate = self._get_module_risk_free_rate("daily").loc[
                self._start_date : self._end_date
            ]
            return daily_rate.groupby(
                get_period_labels(daily_rate.index, period)
            ).mean()

        # A period outside these is a mistake in the call, not missing data, so it raises.
        check_period(period, ("daily", "weekly", "monthly", "quarterly", "yearly"))

        self.get_historical_data(period=period)

        return getattr(self, f"_{period}_risk_free_rate")

    def _get_historical_tickers(self, include_benchmark: bool) -> list[str]:
        """
        Returns the tickers of the daily historical data, retrieving it when needed, followed
        by the Portfolio when the Toolkit holds one. The Toolkit of a Portfolio has the
        Portfolio's own return series in its historical data, where it is listed once.

        Args:
            include_benchmark (bool): Whether to keep the Benchmark.

        Returns:
            list[str]: The tickers of the historical data.
        """
        tickers = (
            self._get_module_historical_data("daily", report=False)
            .columns.get_level_values(1)
            .unique()
            .tolist()
        )

        if not include_benchmark and "Benchmark" in tickers:
            tickers.remove("Benchmark")

        if "Portfolio" in self._tickers and "Portfolio" not in tickers:
            tickers.append("Portfolio")

        return tickers

    def _get_period_end_dates(
        self, statement: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """
        Returns the last day of the fiscal period behind every statement column per ticker.

        Statement columns are calendar periods (see "Fiscal periods and calendar periods" on
        the Toolkit), while the fiscal period they hold ends on its own date, e.g. 30 June for
        Microsoft's yearly statements and the end of January for NVIDIA's. These dates are
        what the daily ratios apply the figures from, the day whose close the price-based period
        ratios take, and what the closing and average exchange rates of the statements are taken
        over. They come from the Period End Date statistic
        (FinancialModelingPrep) and otherwise from the latest date the period can end on given
        its label and _fiscal_year_adjustments (see `helpers.determine_period_end_dates`).

        Args:
            statement (pd.DataFrame | None, optional): The statement whose periods and tickers
                to use. Defaults to None, which uses the balance sheet statement.

        Returns:
            pd.DataFrame: The period end dates with the tickers as index and the periods as
            columns.
        """
        statement = self._balance_sheet_statement if statement is None else statement

        if statement.empty:
            return pd.DataFrame()

        return determine_period_end_dates(
            periods=pd.PeriodIndex(statement.columns),
            tickers=statement.index.get_level_values(0).unique().tolist(),
            quarter=self._quarterly,
            statistics_statement=self._statistics_statement,
            fiscal_year_adjustments=self._fiscal_year_adjustments,
        )

    def _get_availability_dates(
        self, statement: pd.DataFrame | None = None, filing_deadline: bool = False
    ) -> pd.DataFrame:
        """
        Returns the first day the figures of every statement column were public per ticker:
        the filing day FinancialModelingPrep reports, NaT for a period without one (see
        `helpers.determine_availability_dates` and "Point in time" on the Toolkit). The Total of a
        basket is public once every ticker in it has filed, the latest of their days.

        The factor backtests take these days whether or not `point_in_time` is set, with
        `filing_deadline`: a period without a filing date (Yahoo Finance data, supplied statements
        and companies that do not file with the SEC) then counts from its period end plus the
        latest common deadline for filing it, four months after a fiscal year and three after a
        quarter, so that none of their returns uses figures that were not public yet.

        Args:
            statement (pd.DataFrame | None, optional): The statement whose periods and tickers
                to use. Defaults to None, which uses the balance sheet statement.
            filing_deadline (bool, optional): Whether a period without a filing date counts from
                its filing deadline. Defaults to False, which leaves it NaT.

        Returns:
            pd.DataFrame: The availability dates with the tickers as index and the periods as
            columns.
        """
        period_end_dates = self._get_period_end_dates(statement)

        if period_end_dates.empty:
            return period_end_dates

        availability = determine_availability_dates(
            period_end_dates=period_end_dates,
            statistics_statement=self._statistics_statement,
            deadline_months=(
                (
                    QUARTERLY_FILING_DEADLINE_MONTHS
                    if self._quarterly
                    else ANNUAL_FILING_DEADLINE_MONTHS
                )
                if filing_deadline
                else None
            ),
        )

        if "Total" in availability.index and len(availability.index) > 1:
            availability.loc["Total"] = availability.drop(index="Total").max(
                skipna=False
            )

        return availability

    def _get_daily_start_dates(
        self, statement: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """
        Returns the day from which daily ratios apply each period's figures: the filing day
        with `point_in_time` and otherwise the period end.

        Args:
            statement (pd.DataFrame | None, optional): The statement whose periods and tickers
                to use. Defaults to None, which uses the balance sheet statement.

        Returns:
            pd.DataFrame: The dates with the tickers as index and the periods as columns.
        """
        if self._point_in_time:
            return self._get_availability_dates(statement)

        return self._get_period_end_dates(statement)

    def _get_yahoo_balance_sheet_statement(self) -> pd.DataFrame:
        """
        Collects the balance sheet of Yahoo Finance for the items that Financial Modeling Prep
        statements do not report, such as the accumulated depreciation and the gross property,
        plant and equipment. It goes through the same normalization, cache, currency conversion
        and point-in-time filter as the balance sheet itself, so its rows and periods line up
        with it. Supplied statements and `enforce_source`="FinancialModelingPrep" keep it empty.

        Returns:
            pd.DataFrame: The Yahoo Finance balance sheet, with the tickers and items as index
                and the periods as columns, or an empty DataFrame.
        """
        if self._yahoo_balance_sheet_statement is not None:
            return self._yahoo_balance_sheet_statement

        self._yahoo_balance_sheet_statement = pd.DataFrame()
        if (
            self._custom_statements["balance_sheet_statement"]
            or self._enforce_source == "FinancialModelingPrep"
        ):
            return self._yahoo_balance_sheet_statement

        statement, _, _, _ = collect_financial_statements(
            tickers=[ticker for ticker in self._tickers if ticker != "Portfolio"],
            statement="balance",
            api_key="",
            quarter=self._quarterly,
            start_date=self._lookback_start_date,
            end_date=self._end_date,
            rounding=None,
            yf_statistics_format=self._yf_statistics_statement_generic,
            yf_statement_format=self._yf_balance_sheet_statement_generic,
            sleep_timer=self._sleep_timer,
            enforce_source="YahooFinance",
            cache=self._cache,
        )
        if statement.empty:
            return self._yahoo_balance_sheet_statement

        if self._convert_currency and not self._statement_currencies.empty:
            # At the closing rate, as the balance sheet itself (IAS 21.39).
            statement = currencies_model.convert_currencies(
                financial_statement_data=statement,
                financial_statement_currencies=self._statement_currencies,
                exchange_rate_data=self._get_statement_exchange_rates(
                    statement, rate="closing"
                ),
                items_not_to_adjust=[
                    "Share Issued",
                    "Ordinary Shares Number",
                    "Treasury Shares Number",
                ],
                financial_statement_name="balance sheet statement",
                unconverted=self._unconverted_tickers,
            )

        self._yahoo_balance_sheet_statement = self._remove_unfiled_periods(statement)

        return self._yahoo_balance_sheet_statement

    def _remove_unfiled_periods(self, statement: pd.DataFrame) -> pd.DataFrame:
        """
        Removes the figures that were not yet public on the end date when `point_in_time` is set:
        each ticker's periods filed after the end date, or without a filing date, become NaN,
        periods no ticker had filed are left out, and tickers without a filing date for any
        period are left out entirely (logged once per ticker).

        Args:
            statement (pd.DataFrame): A statement with a (ticker, item) index and the periods
                as columns.

        Returns:
            pd.DataFrame: The statement as it was public on the end date.
        """
        if not self._point_in_time or statement.empty:
            return statement

        availability = self._get_availability_dates(statement)
        without_dates = availability.index[availability.isna().all(axis=1)].tolist()

        if without_dates:
            not_logged = [
                ticker
                for ticker in without_dates
                if ticker not in self._point_in_time_excluded
            ]
            if not_logged:
                self._point_in_time_excluded.extend(not_logged)
                logger.warning(
                    "Point in time needs the filing dates FinancialModelingPrep reports, so %s "
                    "%s left out of the financial statements and everything calculated from "
                    "them: their statements have no Accepted Date or Filing Date after the "
                    "period end (Yahoo Finance and supplied statements report none, and for "
                    "companies that do not file with the SEC FinancialModelingPrep gives the "
                    "period end).",
                    ", ".join(not_logged),
                    "is" if len(not_logged) == 1 else "are",
                )

            statement = statement.drop(index=without_dates, level=0)
            availability = availability.drop(index=without_dates)

            if statement.empty:
                return statement

        end_date = pd.Timestamp(self._end_date)
        filed = (availability <= end_date).reindex(
            index=statement.index.get_level_values(0), columns=statement.columns
        )
        filed = filed.fillna(False).astype(bool)
        filed.index = statement.index

        return statement.where(filed).loc[:, filed.any(axis=0)]

    def _get_exchange_rate_start_date(
        self, statement: pd.DataFrame | None = None
    ) -> str:
        """
        Returns the date the exchange rates of the statements start: the lookback start date, or
        the start of the earliest fiscal period of the statements when that is earlier. A fiscal
        year labelled with the lookback year can end months before the lookback start date (Apple's
        ends in September), and its average rate covers the whole fiscal year.

        Args:
            statement (pd.DataFrame | None, optional): The statement whose periods to cover.
                Defaults to None, which uses the balance sheet statement.

        Returns:
            str: The start date as YYYY-MM-DD.
        """
        period_end_dates = self._get_period_end_dates(statement)

        if period_end_dates.empty:
            return self._lookback_start_date

        earliest_end = pd.to_datetime(period_end_dates.stack()).min()

        if pd.isna(earliest_end):
            return self._lookback_start_date

        # A fiscal period is a quarter or a year; a few days more cover a 53-week year.
        earliest_start = earliest_end - pd.Timedelta(
            days=100 if self._quarterly else 380
        )

        return min(self._lookback_start_date, earliest_start.strftime("%Y-%m-%d"))

    def _get_statement_exchange_rates(
        self, statement: pd.DataFrame, rate: str
    ) -> pd.DataFrame:
        """
        Returns the exchange rate of each statement period per ticker, taken from the
        unrounded daily exchange rates over the ticker's fiscal periods.

        IAS 21.39-40 translates the balance sheet at the closing rate, the rate on the last
        day of the fiscal period, and income and expenses at the rates on the dates of the
        transactions, for which the average rate of the fiscal period is the usual
        approximation; IAS 7.25 does the same for cash flows. The opening rate, the closing
        rate of the previous period, translates the cash at the beginning of the period.

        Args:
            statement (pd.DataFrame): The statement to translate, which sets the periods and
                tickers.
            rate (str): "closing", "average" or "opening".

        Returns:
            pd.DataFrame: The rate per period (index) and ticker (columns).
        """
        # The rates can be retrieved before the statements are, from the lookback start date;
        # a fiscal period that starts before it has them retrieved from its start.
        start_date = self._get_exchange_rate_start_date(statement)
        if start_date < self._exchange_rate_start_date:
            self._exchange_rate_start_date = start_date
            self.get_exchange_rates(overwrite=True)

        # Not rounded: a rate such as JPYUSD needs more decimals than the Toolkit's rounding.
        daily_rates = self._daily_exchange_rate_data["Adj Close"]
        if rate == "average" and "Return" in self._daily_exchange_rate_data:
            # A date another pair has and this one not is filled with the pair's last rate and
            # no return (see fill_non_trading_days). The average takes each pair's own rates
            # only, so it does not depend on the other pairs of the request.
            filled = (
                self._daily_exchange_rate_data["Return"].isna()
                & daily_rates.notna()
                & daily_rates.shift(1).notna()
            )
            daily_rates = daily_rates.mask(filled)

        return currencies_model.get_statement_exchange_rates(
            daily_exchange_rates=daily_rates,
            period_end_dates=self._get_period_end_dates(statement),
            statement_currencies=self._statement_currencies,
            quarter=self._quarterly,
            rate=rate,
            # A ticker reported the periods it has figures for; in a table with other tickers
            # it also has columns for theirs.
            reported_periods=statement.notna().groupby(level=0).any(),
        )

    def _average_risk_free_rate(
        self,
        period: str,
        treasury_data: pd.DataFrame,
        risk_free_rate: str,
    ) -> pd.DataFrame:
        """
        Builds the risk free rate of each week, month, quarter or year from the average of
        the daily Treasury yields within it.

        The yield is kept annualized (the Performance, Risk and Models modules convert it to
        the period frequency), but the yield of a period is the average of its daily yields
        rather than the yield on its last day. The converted rate then approximates the
        return a holder of the Treasury earned over the period, and does not depend on where
        the yield happened to close at the end of the period, which a return measured over
        that period could not have known at its start either. The Return, Cumulative Return
        and Volume columns are kept from the period treasury data.

        Args:
            period (str): The period (weekly, monthly, quarterly or yearly).
            treasury_data (pd.DataFrame): The treasury data converted to the period, with the
                metric as the first column level and the maturity as the second.
            risk_free_rate (str): The maturity used as the risk free rate, e.g. "10 Year".

        Returns:
            pd.DataFrame: The risk free rate per period, with the metric as the columns,
            unrounded.
        """
        period_rate = treasury_data.xs(risk_free_rate, level=1, axis=1).copy()
        yield_columns = [
            column
            for column in ["Open", "High", "Low", "Close", "Adj Close"]
            if column in period_rate.columns
        ]

        average_yield = _calculate_period_average(
            period=period,
            daily_data=self._daily_treasury_data.xs(risk_free_rate, level=1, axis=1),
            columns=yield_columns,
            observed_days=self._rate_quote_days,
        )

        period_rate[yield_columns] = average_yield.reindex(period_rate.index)[
            yield_columns
        ]

        return period_rate

    def _get_euro_risk_free_rate(self) -> pd.DataFrame:
        """
        Builds the daily risk free rate from the euro area AAA government curve of the ECB, at
        the maturity of the Toolkit's `risk_free_rate`, in the shape of the Treasury rate: the
        rate in the price columns, a decimal.

        The ECB's spot rates are continuously compounded. They are converted to semi-annual
        compounding, $$y = 2 * (exp(r / 2) - 1)$$, the convention of the Treasury yields, so every
        module reads the rate the same way whichever one is chosen (the option models convert
        it back to the continuous rate exactly). The rate is carried forward over the trading
        days of the historical data the euro bond market was closed. The dates before its first
        quote (6 September 2004) take that first quote in the calculations, as for the Treasury
        yields, with a warning that counts them.

        Returns:
            pd.DataFrame: The rate in the Open, High, Low, Close and Adj Close columns, indexed
            by day, unrounded; empty when the ECB has no rate in the date range.
        """
        # Imported when first used, as the economics sources are.
        from financetoolkit.economics.sources import ecb_model  # noqa: PLC0415

        maturity = EURO_RISK_FREE_RATES[self._risk_free_rate]
        start_date = self._start_date or "2004-09-06"
        end_date = self._end_date or datetime.today().strftime("%Y-%m-%d")

        # From before the range, so its first days take the last quote before it.
        curve = ecb_model.get_yield_curve(
            (pd.Timestamp(start_date) - pd.Timedelta(days=RATE_LOOKBACK_DAYS)).strftime(
                "%Y-%m-%d"
            ),
            end_date,
            aaa_only=True,
        )
        continuous_rate = (
            curve[maturity].dropna()
            if not curve.empty and maturity in curve.columns
            else pd.Series(dtype=float)
        )

        if continuous_rate.empty:
            logger.warning(
                "The ECB has no %s spot rate of the euro area AAA curve between %s and %s (the "
                "curve starts on 6 September 2004), so the calculations that use the risk free "
                "rate are empty.",
                maturity,
                start_date,
                end_date,
            )
            return pd.DataFrame()

        semi_annual_rate = 2 * np.expm1(continuous_rate / 2)
        rate = pd.DataFrame({column: semi_annual_rate for column in RATE_COLUMNS})

        self._rate_quote_days = rate.index

        # Carried over the trading days the euro bond market was closed, as the Treasury yields
        # are (see _align_treasury_data_to_trading_days).
        trading_days = self._daily_historical_data.index
        trading_days = trading_days[
            (trading_days >= rate.index.min()) & (trading_days <= rate.index.max())
        ]
        rate = rate.reindex(rate.index.union(trading_days)).ffill()
        rate.index.name = "Date"

        return self._carry_in_last_quote(rate)

    def _warn_before_first_rate(self, rate: pd.DataFrame, name: str) -> None:
        """
        Warns when the risk free rate starts after the first trading day of the historical
        data, counting the trading days before its first quote. The calculations give those
        days the first quote (see `align_annualized_rate` in the risk helpers), so the warning
        says which part of the results rests on a rate from a later date. The rate starts with
        the last quote before the range (`_carry_in_last_quote`), so only a rate whose history
        starts later warns, such as the euro area curve before 6 September 2004.

        The warning qualifies the answers of the MCP server, which names it beside the results.

        Args:
            rate (pd.DataFrame): The daily risk free rate, with the rate in the Adj Close column.
            name (str): The rate as the warning names it, e.g. "10 Year Treasury yield".
        """
        if rate.empty or self._daily_historical_data.empty:
            return

        first_quote = rate["Adj Close"].first_valid_index()
        if first_quote is None:
            return

        trading_days = self._daily_historical_data.index
        if self._start_date:
            trading_days = trading_days[
                trading_days >= pd.Period(self._start_date, freq="D")
            ]
        days_before = int((trading_days < first_quote).sum())

        if days_before:
            logger.warning(
                "The %s starts on %s, so the %d trading days before it take its first rate.",
                name,
                first_quote,
                days_before,
                extra=logger_model.QUALIFIES_ANSWER,
            )

    def _carry_in_last_quote(self, rate: pd.DataFrame) -> pd.DataFrame:
        """
        Starts the daily risk free rate on the start date of the Toolkit with the last quote
        before it, when the start date has no quote of its own (a weekend, a holiday of the
        bond market). The rate on the first days of the range is then the one that held on
        them, whatever date the range starts on, as on every later day without a quote.

        Args:
            rate (pd.DataFrame): The daily risk free rate, looked up from up to
                `RATE_LOOKBACK_DAYS` before the start date.

        Returns:
            pd.DataFrame: The rate from the start date on. Return and Cumulative Return stay
            empty on the carried day, as no return was realized on it.
        """
        if rate.empty or not self._start_date:
            return rate

        start = pd.Period(self._start_date, freq="D")
        earlier = rate.loc[rate.index < start].ffill()
        rate = rate.loc[rate.index >= start]

        if earlier.empty or start in rate.index:
            return rate

        carried = earlier.iloc[[-1]].set_axis(
            pd.PeriodIndex([start], freq="D", name=rate.index.name)
        )
        carried[
            [column for column in ("Return", "Cumulative Return") if column in carried]
        ] = np.nan

        return pd.concat([carried, rate])

    def _get_treasury_quotes_before_start(
        self,
        maturity: str,
        treasury_names: dict[str, str],
        divide_ohlc_by: int | float | None,
    ) -> pd.DataFrame:
        """
        The Treasury yield of the Toolkit's risk free rate over the `RATE_LOOKBACK_DAYS` before
        its start date, whose last quote the first days of the range take
        (`_carry_in_last_quote`).

        Args:
            maturity (str): The maturity, such as "10 Year".
            treasury_names (dict[str, str]): The maturity of each Treasury ticker.
            divide_ohlc_by (int | float | None): As for the Treasury data, 100 for decimals.

        Returns:
            pd.DataFrame: The yields before the start date, empty without a start date.
        """
        if not self._start_date:
            return pd.DataFrame()

        ticker = next(
            ticker for ticker, name in treasury_names.items() if name == maturity
        )
        start = pd.Timestamp(self._start_date)
        earlier, _ = _get_historical_data(
            tickers=[ticker],
            api_key=self._api_key,
            enforce_source=self._enforce_source,
            start=(start - pd.Timedelta(days=RATE_LOOKBACK_DAYS)).strftime("%Y-%m-%d"),
            end=(start - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            divide_ohlc_by=divide_ohlc_by,
            rounding=None,
            show_errors=False,
            sleep_timer=self._sleep_timer,
            log_message="Obtaining treasury data",
            user_subscription=self._fmp_plan,
            cache=self._cache,
        )

        return earlier.xs(ticker, level=1, axis=1) if not earlier.empty else earlier

    def _align_treasury_data_to_trading_days(
        self, treasury_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Fills the treasury series on equity trading days the bond market was closed for.

        The bond market observes holidays the equity market does not, Columbus Day and
        Veterans Day among them, so a Treasury yield series has gaps on days that do
        have a stock return. Every one of those gaps produces a NaN excess return that
        is then dropped from the within-period Sharpe, Sortino, Kappa and Appraisal
        ratios and from the market timing regressions, silently shortening the sample.

        The last published yield is carried forward across such a gap, which is the
        correct reading of an instrument that simply did not trade that day. Only the
        yields are carried forward: the Return and Cumulative Return columns stay NaN on
        an inserted day, since no return was actually realized on it. Gaps before the
        first or after the last published yield are left alone.

        Args:
            treasury_data (pd.DataFrame): the daily treasury data, with the metric as
                the first column level and the maturity as the second.

        Returns:
            pd.DataFrame: the treasury data reindexed onto the trading days of the
            historical data and forward filled across bond market holidays.
        """
        if treasury_data.empty or self._daily_historical_data.empty:
            return treasury_data

        if self._risk_free_rate not in EURO_RISK_FREE_RATES:
            self._rate_quote_days = treasury_data.index

        trading_days = self._daily_historical_data.index
        trading_days = trading_days[
            (trading_days >= treasury_data.index.min())
            & (trading_days <= treasury_data.index.max())
        ]

        treasury_data = treasury_data.reindex(treasury_data.index.union(trading_days))

        carried_forward = [
            column
            for column in treasury_data.columns
            if column[0] not in ("Return", "Cumulative Return")
        ]
        treasury_data[carried_forward] = treasury_data[carried_forward].ffill()

        return treasury_data

    @staticmethod
    def _country_names_to_codes(profile: pd.DataFrame) -> pd.DataFrame:
        """
        The countries of a profile from Yahoo Finance as the ISO codes the other source gives, which the
        country equity risk premiums are looked up by.

        Args:
            profile (pd.DataFrame): The profile with a Country row.

        Returns:
            pd.DataFrame: The profile with the country names that have a code replaced by it.
        """
        from financetoolkit.economics.helpers import COUNTRY_CODES  # noqa: PLC0415

        codes = {name.upper(): code for code, name in COUNTRY_CODES.items()}
        profile = profile.copy()
        profile.loc["Country"] = [
            codes.get(str(country).upper(), country)
            for country in profile.loc["Country"]
        ]

        return profile

    def _complete_with_yahoo_finance(
        self,
        dataset: str,
        frame: pd.DataFrame,
        invalid_tickers: list[str],
        fields: tuple[tuple[str, tuple[str, ...]], ...],
        held_errors: list,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Add the tickers the main source holds nothing for (a key without a plan for them, a daily
        limit that is reached, no key at all) from Yahoo Finance, so a quote or profile does not stop
        where the statements and the prices carry on.

        Args:
            dataset (str): The name of the dataset for the warning, such as "quote".
            frame (pd.DataFrame): The rows with the tickers that were found as columns.
            invalid_tickers (list[str]): The tickers the main source reported without data.
            fields (tuple): The rows to take from Yahoo Finance, see `yfinance_model.QUOTE_FIELDS`.
            held_errors (list): Why the main source has no data, reported for the tickers that
                remain without any (see `error_model.hold_errors`).

        Returns:
            tuple[pd.DataFrame, list[str]]: The rows with the tickers Yahoo Finance gave added, and the
            tickers that remain without data.
        """
        missing = [
            ticker
            for ticker in self._tickers
            if frame.empty or ticker not in frame.columns
        ]

        # A Toolkit that is set to Financial Modeling Prep is not switched to Yahoo Finance.
        if not missing or self._enforce_source == "FinancialModelingPrep":
            report_held_errors(held_errors, missing)

            if missing and not self._api_key:
                logger.error(
                    "The requested data requires the api_key parameter to be set, consider "
                    "obtaining a key with the following link: https://www.jeroenbouma.com/fmp"
                )
            elif missing:
                logger.warning(
                    "No %s data is available for %s.", dataset, ", ".join(missing)
                )

            return frame, invalid_tickers if self._api_key else []

        extra, without_data = yfinance_model.get_company_rows(missing, fields)
        unreachable = [
            ticker
            for ticker in missing
            if ticker not in without_data and ticker not in extra.columns
        ]
        report_held_errors(held_errors, without_data + unreachable)

        if without_data:
            logger.warning(
                "No %s data is available for %s.", dataset, ", ".join(without_data)
            )

        if unreachable:
            logger.warning(
                "Yahoo Finance could not be reached for the %s of %s.",
                dataset,
                ", ".join(unreachable),
            )

        if extra.empty:
            return frame, without_data

        if "Country" in extra.index:
            extra = self._country_names_to_codes(extra)

        combined = extra if frame.empty else pd.concat([frame, extra], axis=1)
        combined = combined[
            [ticker for ticker in self._tickers if ticker in combined.columns]
        ]

        return combined, without_data

    def _complete_events_with_yahoo_finance(
        self,
        dataset: str,
        frame: pd.DataFrame,
        invalid_tickers: list[str],
        retrieve: Callable[[str], pd.DataFrame | None],
        held_errors: list,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Add the dividends or splits the main source does not give (a key without a plan for the
        ticker, a daily limit that is reached, no key at all) from Yahoo Finance, as the prices
        are. The Free plan returns the latest five of a ticker, so those before them are added.

        Args:
            dataset (str): The name of the dataset for the warning, such as "stock splits".
            frame (pd.DataFrame): The events that were found, by ticker and date.
            invalid_tickers (list[str]): The tickers the main source reported without data.
            retrieve (Callable): Gives every event of a ticker, None when it cannot be reached.
            held_errors (list): Why the main source has no data, reported for the tickers Yahoo
                Finance could not be reached for either (see `error_model.hold_errors`).

        Returns:
            tuple[pd.DataFrame, list[str]]: The events with those of Yahoo Finance added, and
            the tickers without data. A ticker without an event in the dates is a valid one.
        """
        found = (
            {}
            if frame.empty
            else {
                ticker: frame.loc[ticker]
                for ticker in frame.index.get_level_values(0).unique()
            }
        )

        # A Toolkit that is set to Financial Modeling Prep is not switched to Yahoo Finance.
        if self._enforce_source == "FinancialModelingPrep":
            report_held_errors(held_errors, self._tickers)

            if not self._api_key:
                self._missing_api_key_message()

            return frame, invalid_tickers

        on_free_plan = self._fmp_plan == "Free"
        to_retrieve = self._unanswered_events.pop(dataset, None) or [
            ticker for ticker in self._tickers if on_free_plan or ticker not in found
        ]
        retrieved = dict(
            run_in_parallel(
                lambda ticker: (ticker, retrieve(ticker)),
                [(ticker,) for ticker in to_retrieve],
            )
        )
        unreachable = [
            ticker for ticker in to_retrieve if retrieved.get(ticker) is None
        ]

        for ticker in to_retrieve:
            events = retrieved.get(ticker)

            if events is None or events.empty:
                continue

            events = events.truncate(before=self._start_date, after=self._end_date)

            if ticker in found:
                events = events[events.index < found[ticker].index.min()]

            if not events.empty:
                found[ticker] = (
                    pd.concat([events, found[ticker]]) if ticker in found else events
                )

        without_data = [
            ticker
            for ticker in to_retrieve
            if ticker not in found and ticker not in unreachable
        ]

        if without_data:
            logger.warning(
                "No %s data is available for %s.", dataset, ", ".join(without_data)
            )

        if unreachable:
            self._unanswered_events[dataset] = unreachable
            logger.warning(
                "Yahoo Finance gave no answer for the %s of %s%s.",
                dataset,
                ", ".join(unreachable),
                (
                    ", of which the Free plan of Financial Modeling Prep gives the latest five "
                    "at most"
                    if on_free_plan and self._api_key
                    else ""
                ),
                extra=logger_model.QUALIFIES_ANSWER,
            )
            report_held_errors(
                held_errors, [ticker for ticker in unreachable if ticker not in found]
            )

        return (
            (
                pd.concat(
                    {
                        ticker: found[ticker]
                        for ticker in self._tickers
                        if ticker in found
                    }
                )
                if found
                else pd.DataFrame()
            ),
            [
                ticker
                for ticker in invalid_tickers
                if ticker in without_data and not on_free_plan
            ],
        )

    def _collect_per_ticker(
        self,
        dataset: str,
        tickers: list[str],
        ticker_axis: str,
        collector: Callable[[list[str]], Any],
        parameters: dict | None = None,
        report_missing: bool = True,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Retrieve a per-ticker dataset, requesting only the tickers not already cached.

        The company endpoints return one frame covering every requested ticker, which
        historically meant that adding a single ticker re-requested all of them. The
        frame is therefore split per ticker on the way into the cache and reassembled
        on the way out, so a later call only pays for what it does not already have.

        Args:
            dataset (str): The dataset name to cache under, e.g. "profile".
            tickers (list[str]): The tickers being requested.
            ticker_axis (str): Whether the ticker sits on the column or the index axis
                of the returned frame, see the constants in ticker_model.
            collector (Callable[[list[str]], Any]): Called with the tickers that are not
                cached. May return a frame, or a (frame, invalid_tickers) tuple.
            parameters (dict | None): Parameters that change the returned data, such as
                the period or date range the endpoint was queried for.
            report_missing (bool): Whether a ticker without data is said in a warning.
                Defaults to True.

        Returns:
            tuple[pd.DataFrame, list[str]]: The combined frame and the tickers the
                source reported as invalid during this call.
        """
        return ticker_model.collect_per_ticker(
            cache=self._cache,
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset=dataset,
            tickers=tickers,
            ticker_axis=ticker_axis,
            collector=collector,
            parameters=parameters,
            report_missing=report_missing,
        )

    def get_cache_contents(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Show what the cache currently holds, grouped by source and dataset.

        The cache stores data per source, per dataset and per entity (a ticker, a country, a series identifier), which
        makes it possible to remove part of it rather than all of it. Its contents are the counterpart to `clear_cache`:
        they show what is there, so that removing something is an informed decision.

        The cache is inspected even when this Toolkit was created without cached data, so a cache filled by an earlier
        session can always be reviewed.

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per source and dataset combination, with the number
                of entities, the number of stored entries and when they were written.
                An empty DataFrame when the cache holds nothing.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.get_historical_data()

        toolkit.get_cache_contents()
        ```

        Which returns:

        |    | source                | dataset                             |   entities |   entries | oldest_write        | newest_write        |
        |---:|:----------------------|:------------------------------------|-----------:|----------:|:--------------------|:--------------------|
        | 25 | FinancialModelingPrep | earnings_calendar                   |          4 |         4 | 2026-10-24 18:40:06 | 2026-10-24 18:40:06 |
        | 26 | FinancialModelingPrep | earnings_call_transcripts           |          2 |         2 | 2026-10-24 18:41:46 | 2026-10-24 18:41:46 |
        | 27 | FinancialModelingPrep | earnings_call_transcripts_selection |          2 |         2 | 2026-10-24 18:41:46 | 2026-10-24 18:41:46 |
        | 28 | FinancialModelingPrep | employee_count                      |          2 |         2 | 2026-10-24 18:41:06 | 2026-10-24 18:41:06 |
        | 29 | FinancialModelingPrep | esg_scores                          |          3 |         3 | 2026-10-24 18:40:40 | 2026-10-24 18:40:40 |
        """
        contents = cache_controller.get_cache(
            location=self._cache_location, enabled=True
        ).get_contents()

        if not contents:
            return pd.DataFrame()

        return pd.DataFrame(
            [
                {
                    "source": entry["source"],
                    "dataset": entry["dataset"],
                    "entities": len(entry["entities"]),
                    "entries": entry["entries"],
                    "oldest_write": cache_controller.format_timestamp(
                        entry["oldest_write"]
                    ),
                    "newest_write": cache_controller.format_timestamp(
                        entry["newest_write"]
                    ),
                }
                for entry in contents
            ]
        )

    def clear_cache(
        self,
        source: str | None = None,
        dataset: str | None = None,
        ticker: str | None = None,
        confirm: bool = False,
    ) -> int:
        """
        Remove cached data, either all of it or only the part you specify.

        The Finance Toolkit never clears the cache on its own. A cache can represent
        a large amount of downloaded data and a meaningful part of an API quota, so
        discarding it is always an explicit action. Even a change in the cache's own
        internal structure only produces a warning pointing at this method rather
        than removing anything.

        Because the cache is stored per source, per dataset and per entity, removal
        can be narrowed instead of wholesale. Clearing a single stale ticker, or
        everything retrieved from one provider, leaves the rest of the cache intact.

        Args:
            source (str | None): Only remove data from this source, for example
                "FinancialModelingPrep", "YahooFinance", "OECD", "FRED" or
                "GlobalMacroDatabase". These match the names used by enforce_source.
                Defaults to None, which matches every source.
            dataset (str | None): Only remove this dataset within the source, for
                example "historical", "intraday" or "statements". Defaults to None,
                which matches every dataset.
            ticker (str | None): Only remove this entity, for example "AAPL" or a
                country code for macroeconomic data. Defaults to None, which matches
                every entity.
            confirm (bool): Required to be True when no source, dataset or ticker is
                given, since that removes the entire cache. Defaults to False.

        Raises:
            ValueError: If the whole cache would be removed without confirm being set.

        Returns:
            int: The number of stored entries that were removed.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "MSFT"], api_key="FINANCIAL_MODELING_PREP_KEY")

        # Remove only the price history of a single ticker
        toolkit.clear_cache(source="YahooFinance", dataset="historical", ticker="AAPL")

        # Remove everything retrieved from the OECD
        toolkit.clear_cache(source="OECD")

        # Remove the entire cache
        toolkit.clear_cache(confirm=True)
        ```
        """
        is_full_clear = source is None and dataset is None and ticker is None

        if is_full_clear and not confirm:
            raise InvalidArgumentError(
                "This would remove the entire cache. Narrow it down with the source, "
                "dataset or ticker parameter, or pass confirm=True to remove "
                "everything. Use get_cache_contents() to see what is currently stored."
            )

        cache = cache_controller.get_cache(location=self._cache_location, enabled=True)
        removed = cache.remove(source=source, dataset=dataset, entity=ticker)

        logger.info(
            "Removed %d cached entries from %s.",
            removed,
            cache.location,
        )

        return removed
