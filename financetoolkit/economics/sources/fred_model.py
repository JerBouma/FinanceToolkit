"""FRED Model"""

__docformat__ = "google"

import pandas as pd

from financetoolkit import helpers
from financetoolkit.cache import policy_model
from financetoolkit.fixedincome.sources.fred_model import (
    fetch_single_series,
    get_fred_data,
)
from financetoolkit.utilities.sources_model import record_source

FRED_SERIES_COLUMN = "United States"


def _get_fred_series(
    series_id: str, start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Fetch a single FRED series and label its column "United States", matching the
    country-name column convention used by the rest of the Economics module (whose
    other data comes from the OECD and Global Macro Database, both multi-country).
    Shared by every US-specific indicator function in this module.

    Args:
        series_id (str): The FRED series identifier (e.g. "PAYEMS").
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame indexed by date.
    """
    data = fetch_single_series(series_id, start_date, end_date, api_key)

    if not data.empty:
        data.columns = [FRED_SERIES_COLUMN]

    return data


# FRED's copies of the BLS price indices, not seasonally adjusted: the Producer Price
# Index for final demand (from November 2009), the export and import price indices of
# all commodities (from 1983 and 1982) and the CPI-U and its components (from 1913 to 1957).
PRICE_INDEX_SERIES = {
    "consumer_all": "CPIAUCNS",
    "producer": "PPIFID",
    "export": "IQ",
    "import": "IR",
    "consumer_core": "CPILFENS",
    "consumer_energy": "CPIENGNS",
    "consumer_food": "CPIUFDNS",
    "consumer_goods": "CUUR0000SAC",
    "consumer_services": "CUUR0000SAS",
    "consumer_shelter": "CUUR0000SAH1",
    "consumer_adjusted_all": "CPIAUCSL",
    "consumer_adjusted_core": "CPILFESL",
}


def get_price_index(
    measure: str, start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the full history of a US price index from FRED, which republishes the BLS series: the producer, export or
    import price index, the CPI or a component of it.

    The series are the Producer Price Index for final demand (PPIFID), the export or import price index of all
    commodities (IQ and IR), or the Consumer Price Index (CPIAUCNS for all items, CPILFENS for the core index,
    CPIENGNS, CPIUFDNS, CUUR0000SAC, CUUR0000SAS and CUUR0000SAH1), not seasonally adjusted, or the seasonally
    adjusted CPI of all items (CPIAUCSL) and less food and energy (CPILFESL).

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        measure (str): The price index. Options are: "producer" (producer price index), "export" (export price index),
            "import" (import price index), "consumer_all" (consumer prices of all items),
            "consumer_core" (consumer prices less food and energy), "consumer_energy"
            (energy), "consumer_food" (food), "consumer_goods" (goods), "consumer_services" (services),
            "consumer_shelter" (shelter), "consumer_adjusted_all" (seasonally adjusted consumer prices of all
            items), "consumer_adjusted_core" (seasonally adjusted consumer prices less food and energy).
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single "United States" column indexed by month.
    """
    data = _get_fred_series(PRICE_INDEX_SERIES[measure], start_date, end_date, api_key)

    if not data.empty:
        # FRED dates a month on its first day; the other sources index it by month.
        data.index = data.index.asfreq("M")
        data.index.name = None

    return data


# The Federal Reserve Bank of Cleveland's median and 16% trimmed-mean CPI as indices
# (December 1982 = 100, seasonally adjusted), as FRED republishes them ("Copyrighted:
# Citation Required": shown with attribution to the Cleveland Fed and FRED,
# https://fred.stlouisfed.org/legal/).
UNDERLYING_INFLATION_SERIES = {
    "MEDCPIM094SFRBCLE": "Median CPI",
    "TRMMEANCPIM094SFRBCLE": "16% Trimmed-Mean CPI",
}

# The Cleveland Fed's model of expected inflation, one FRED series per horizon of 1 to 30
# years (in the public domain on FRED).
EXPECTED_INFLATION_SERIES = "EXPINF{years}YR"
EXPECTED_INFLATION_HORIZONS = range(1, 31)
# The horizons retrieved unless others are asked for.
EXPECTED_INFLATION_YEARS = (1, 2, 5, 10, 20, 30)


def _get_cleveland_fed_series(
    series: dict[str, str], start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve Cleveland Fed series from FRED, named by their column, indexed by month and
    with the Cleveland Fed named among the sources beside FRED.

    Args:
        series (dict[str, str]): The column name per FRED series identifier.
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The series that came back, in the order given, indexed by month.
    """
    record_source(policy_model.CLEVELAND_FED)

    data = get_fred_data(list(series), start_date, end_date, api_key)

    if data.empty:
        return data

    data = data.rename(columns=series)[
        [name for series_id, name in series.items() if series_id in data.columns]
    ]
    # FRED dates a month on its first day.
    data.index = pd.PeriodIndex(data.index.to_timestamp(), freq="M")
    data.index.name = None

    # A month FRED does not publish stays empty, so the months after it keep their place.
    return helpers.trim_empty_ends(data)


def get_underlying_inflation_index(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the Cleveland Fed's median CPI and 16% trimmed-mean CPI from FRED as price indices, monthly from
    December 1982.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The indices (December 1982 = 100, seasonally adjusted), indexed by month with a column
        "Median CPI" and "16% Trimmed-Mean CPI".
    """
    return _get_cleveland_fed_series(
        UNDERLYING_INFLATION_SERIES, start_date, end_date, api_key
    )


def get_expected_inflation(
    maturity_years: list[int], start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the expected inflation of the Cleveland Fed's model from FRED, monthly from 1982, for horizons of 1 to 30
    years.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        maturity_years (list[int]): The horizons in years, from 1 to 30.
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The average yearly inflation expected over each horizon as a decimal, indexed by month with a
        column per horizon ("1Y" to "30Y").
    """
    data = _get_cleveland_fed_series(
        {
            EXPECTED_INFLATION_SERIES.format(years=years): f"{years}Y"
            for years in maturity_years
        },
        start_date,
        end_date,
        api_key,
    )

    return data / 100


def get_nonfarm_payrolls(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieve total nonfarm payroll employment from FRED (series PAYEMS): the number of US jobs outside farming.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of the monthly level of
            nonfarm payroll employment, in thousands of persons, seasonally adjusted.
    """
    return _get_fred_series("PAYEMS", start_date, end_date, api_key)


# FRED's copies of the BLS household survey (Current Population Survey) levels, in
# thousands of persons aged 16 and over, seasonally adjusted, monthly from 1948.
HOUSEHOLD_SURVEY_SERIES = {
    "CLF16OV": "Labour Force",
    "CE16OV": "Employed",
    "UNEMPLOY": "Unemployed",
    "LNS15000000": "Not in Labour Force",
}


def get_household_survey(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieve the levels of the US household survey (Current Population Survey) from FRED: the labour force, the
    employed, the unemployed and the people outside the labour force, monthly from 1948.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The levels in thousands of persons, seasonally adjusted, a column per
        level ("Labour Force", "Employed", "Unemployed", "Not in Labour Force"), indexed by month.
    """
    data = get_fred_data(list(HOUSEHOLD_SURVEY_SERIES), start_date, end_date, api_key)

    if data.empty:
        return data

    data = data.rename(columns=HOUSEHOLD_SURVEY_SERIES)[
        [
            name
            for series_id, name in HOUSEHOLD_SURVEY_SERIES.items()
            if series_id in data.columns
        ]
    ]
    # FRED dates a month on its first day; the BLS indexes it by month.
    data.index = pd.PeriodIndex(data.index.to_timestamp(), freq="M")
    data.index.name = None

    # A month FRED does not publish stays empty, so the months after it keep their place.
    return helpers.trim_empty_ends(data)


def get_job_openings_rate(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieves the job openings rate of total nonfarm from FRED (series JTSJOR), which republishes the BLS Job Openings
    and Labor Turnover Survey, seasonally adjusted, from December 2000.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The job openings rate as a decimal (0.045 for 4.5%), a single
        "United States" column indexed by month.
    """
    data = _get_fred_series("JTSJOR", start_date, end_date, api_key)

    if not data.empty:
        # FRED dates a month on its first day; the other sources index it by month.
        data.index = data.index.asfreq("M")
        data.index.name = None

    # FRED publishes the rate in percent.
    return data / 100


def get_average_hourly_earnings(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the average hourly earnings of all employees on private nonfarm payrolls from FRED (series
    CES0500000003), which republishes the BLS Current Employment Statistics, in dollars and seasonally adjusted, from
    March 2006.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single "United States" column indexed by month.
    """
    data = _get_fred_series("CES0500000003", start_date, end_date, api_key)

    if not data.empty:
        # FRED dates a month on its first day; the other sources index it by month.
        data.index = data.index.asfreq("M")
        data.index.name = None

    return data


def get_natural_rate_of_unemployment(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the Congressional Budget Office's noncyclical rate of unemployment from FRED (series NROU): the
    unemployment rate that arises from all sources except fluctuations in aggregate demand, quarterly from 1949 with
    the CBO's projections ten years ahead.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The rate as a decimal (0.044 for 4.4%), a single "United States" column indexed by quarter.
    """
    data = _get_fred_series("NROU", start_date, end_date, api_key)

    if not data.empty:
        # FRED dates a quarter on its first day.
        data.index = data.index.asfreq("Q")
        data.index.name = None

    # FRED publishes the rate in percent.
    return data / 100


def get_initial_jobless_claims(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the initial claims for unemployment insurance from FRED (series ICSA): how many people newly file for
    unemployment benefits.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of initial jobless
            claims, as a count of claims, weekly (week ending Saturday) and seasonally
            adjusted.
    """
    return _get_fred_series("ICSA", start_date, end_date, api_key)


def get_continuing_jobless_claims(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the continued claims (insured unemployment) from FRED (series CCSA): how many people keep receiving
    unemployment benefits.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of continued jobless
            claims, as a count of claims, weekly (the Saturday ending the week of
            unemployment) and seasonally adjusted.
    """
    return _get_fred_series("CCSA", start_date, end_date, api_key)


def get_insured_unemployment_rate(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the insured unemployment rate from FRED (series IURSA): the continued claims as a share of covered
    employment.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of the insured
            unemployment rate as a decimal (0.012 for 1.2%), weekly (the Saturday ending
            the week of unemployment) and seasonally adjusted.
    """
    # FRED publishes the rate in percent.
    return _get_fred_series("IURSA", start_date, end_date, api_key) / 100


def get_retail_sales(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieve the advance retail sales of retail trade and food services from FRED (series RSAFS): what US consumers
    spend in shops and restaurants.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of monthly total retail
            trade and food services sales, in millions of dollars, seasonally adjusted.
    """
    return _get_fred_series("RSAFS", start_date, end_date, api_key)


def get_industrial_production_index(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the Industrial Production Index from FRED (series INDPRO): the real output of US manufacturing, mining
    and utilities.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of the monthly
            Industrial Production Index (2022 = 100), seasonally adjusted.
    """
    return _get_fred_series("INDPRO", start_date, end_date, api_key)


def get_housing_starts(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieve the housing starts (total new privately-owned housing units) from FRED (series HOUST): how many new US
    homes are started.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of monthly new housing
            starts, in thousands of units, at a seasonally adjusted annual rate -- so the
            value is the annualised pace implied by that month, not the count of units
            started in it.
    """
    return _get_fred_series("HOUST", start_date, end_date, api_key)


def get_real_personal_income(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the real personal income excluding current transfer receipts from FRED (series W875RX1): the income US
    households earn, adjusted for inflation.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of monthly real personal
            income excluding current transfer receipts, in billions of chained 2017
            dollars, at a seasonally adjusted annual rate.
    """
    return _get_fred_series("W875RX1", start_date, end_date, api_key)


def get_mortgage_rate_30_year(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the 30-year fixed rate mortgage average from FRED (series MORTGAGE30US, Freddie Mac's Primary Mortgage
    Market Survey): what new US home buyers pay.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of the 30-year fixed
            mortgage rate as a decimal fraction per annum (0.065 for 6.5%), weekly (week
            ending Thursday) and not seasonally adjusted.

    Notes:
        FRED publishes this series in percentage points (6.5 for 6.5%); it is divided by
        100 here so that every rate the Finance Toolkit returns is a decimal fraction.
    """
    mortgage_rate_30_year = _get_fred_series(
        "MORTGAGE30US", start_date, end_date, api_key
    )

    # FRED quotes the rate in percentage points, so divide by 100 for the decimal.
    return mortgage_rate_30_year / 100


def get_recession_indicator(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the NBER-based US recession indicator from FRED (series USREC): 1 in the months of a recession and 0
    otherwise.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame, monthly and not
            seasonally adjusted, 1 during NBER-dated recession months and 0 otherwise.
            FRED's midpoint convention means the series switches to 1 in the month
            *following* the business cycle peak and back to 0 in the month following
            the trough, so the peak month itself is still marked as an expansion.
    """
    return _get_fred_series("USREC", start_date, end_date, api_key)


def get_commercial_real_estate_prices(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the commercial real estate price index of the United States from FRED (series COMREPUSQ159N, from the
    IMF's Financial Soundness Indicators).

    This tracks commercial (office, retail, industrial, apartment) property prices,
    as distinct from residential house prices (see `get_house_prices`). It is a
    transaction-based index rather than the appraisal-smoothed methodology used by
    institutional benchmarks like the NCREIF Property Index, so it will show more
    volatility and less autocorrelation than an appraisal-based series would.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: A single-column ("United States") DataFrame of quarterly commercial
            real estate prices expressed as a year-over-year percent change, as a decimal
            fraction (0.05 for 5%), not seasonally adjusted. FRED publishes this series
            only as that percent change, not as an index level.

    Notes:
        FRED publishes this series in percentage points (5.0 for 5%); it is divided by
        100 here so that every rate the Finance Toolkit returns is a decimal fraction.
    """
    commercial_real_estate_prices = _get_fred_series(
        "COMREPUSQ159N", start_date, end_date, api_key
    )

    # FRED quotes this series in percentage points, so divide by 100 for the decimal.
    return commercial_real_estate_prices / 100


REAL_YIELD_SERIES: dict[str, str] = {
    "DFII5": "5 Year",
    "DFII7": "7 Year",
    "DFII10": "10 Year",
    "DFII20": "20 Year",
    "DFII30": "30 Year",
}


def get_term_spread_yields(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the monthly average 10-year Treasury constant maturity yield (series GS10) and 3-month Treasury bill
    secondary market rate (series TB3MS) from FRED: the two rates of the New York Fed's term spread.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The "10-Year Yield" (a bond-equivalent yield) and the "3-Month Discount Rate" (a discount
        yield) as decimals, indexed by month. Empty when either series cannot be retrieved.
    """
    yields = {}
    for series_id, name in (
        ("GS10", "10-Year Yield"),
        ("TB3MS", "3-Month Discount Rate"),
    ):
        series = fetch_single_series(series_id, start_date, end_date, api_key)

        if series.empty:
            return pd.DataFrame()

        yields[name] = series[series_id]

    data = pd.DataFrame(yields)
    # FRED dates a month on its first day.
    data.index = data.index.asfreq("M")

    # FRED quotes the rates in percentage points, so divide by 100 for the decimal.
    return data.dropna(how="all") / 100


# The Chicago Fed's indices as FRED republishes them. The Chicago Fed allows reproducing its
# own files only "not for the purpose of private and/or commercial gain"
# (https://www.chicagofed.org/utilities/legal-notices); FRED lists these series as
# "Copyrighted: Citation Required", which may be used and shown with attribution to the
# Chicago Fed and FRED (https://fred.stlouisfed.org/legal/), so they are read from FRED.
FINANCIAL_CONDITIONS_SERIES = {
    "NFCI": "NFCI",
    "ANFCI": "ANFCI",
    "NFCIRISK": "Risk",
    "NFCICREDIT": "Credit",
    "NFCILEVERAGE": "Leverage",
    "NFCINONFINLEVERAGE": "Nonfinancial Leverage",
}
NATIONAL_ACTIVITY_SERIES = {
    "CFNAI": "CFNAI",
    "CFNAIMA3": "CFNAI-MA3",
    "CFNAIDIFF": "Diffusion Index",
}


def _get_chicago_fed_series(
    series: dict[str, str],
    start_date: str,
    end_date: str,
    api_key: str,
    monthly: bool = False,
) -> pd.DataFrame:
    """
    Retrieve Chicago Fed series from FRED, named by their column and with the Chicago Fed
    named among the sources beside FRED.

    Args:
        series (dict[str, str]): The column name per FRED series identifier.
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The series that came back, in the order given, indexed by the day FRED
        dates each observation.
    """
    record_source(policy_model.CHICAGO_FED)

    data = get_fred_data(list(series), start_date, end_date, api_key)

    if data.empty:
        return data

    data = data.rename(columns=series)[
        [name for series_id, name in series.items() if series_id in data.columns]
    ]
    data.index.name = None

    # A monthly series keeps the months FRED skipped as empty rows, so the next month stays where it is.
    return helpers.trim_empty_ends(data) if monthly else data.dropna(how="all")


def get_financial_conditions_index(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the Chicago Fed National Financial Conditions Index (NFCI), its adjusted version (ANFCI) and the risk,
    credit, leverage and nonfinancial leverage subindexes from FRED, weekly from 1971.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The indices in standard deviations from their average (positive is
        tighter than average), indexed by the Friday each week ends.
    """
    return _get_chicago_fed_series(
        FINANCIAL_CONDITIONS_SERIES, start_date, end_date, api_key
    )


def get_national_activity_index(
    start_date: str, end_date: str, api_key: str
) -> pd.DataFrame:
    """
    Retrieve the Chicago Fed National Activity Index (CFNAI), its three-month moving average and its diffusion index
    from FRED, monthly from 1967.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The indices in standard deviations from trend growth (zero is growth
        at trend), indexed by month.
    """
    data = _get_chicago_fed_series(
        NATIONAL_ACTIVITY_SERIES, start_date, end_date, api_key, monthly=True
    )

    if not data.empty:
        # FRED dates a month on its first day.
        data.index = data.index.asfreq("M")

    return data


# The Atlanta Fed's GDPNow nowcast as FRED republishes it ("Copyrighted: Citation
# Required": shown with attribution to the Atlanta Fed and FRED,
# https://fred.stlouisfed.org/legal/). The Atlanta Fed's own file is for personal and
# educational use only (https://www.atlantafed.org/research-and-data/data/gdpnow), so
# it is read from FRED.
GDPNOW_SERIES = "GDPNOW"


def get_gdpnow(start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """
    Retrieve the Atlanta Fed's GDPNow nowcast of US real GDP growth from FRED, the latest estimate for every quarter
    from 2011, including the quarter that is still running.

    Requires a free FRED API key. Register at https://fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        api_key (str): FRED API key.

    Returns:
        pd.DataFrame: The nowcast of the seasonally adjusted annualized growth rate of real
        GDP as a decimal, indexed by quarter with a single "United States" column.
    """
    record_source(policy_model.ATLANTA_FED)

    data = _get_fred_series(GDPNOW_SERIES, start_date, end_date, api_key)

    if data.empty:
        return data

    # FRED dates a quarter on its first day and quotes the rate in percent.
    data.index = pd.PeriodIndex(data.index.to_timestamp(), freq="Q")
    data.index.name = None

    return data.dropna() / 100
