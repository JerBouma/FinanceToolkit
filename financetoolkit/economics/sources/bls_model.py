"""U.S. Bureau of Labor Statistics (BLS) Model"""

__docformat__ = "google"

import json
from datetime import datetime

import pandas as pd
import requests

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request

BASE_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"

# The keyless version of the API returns at most three years per request and accepts 25
# requests a day per IP address. It is therefore only asked for the latest releases,
# once a day, and never for a full history.
RECENT_YEARS = 3

SERIES = {
    # Unemployment rate, 16 years and over, seasonally adjusted (Current Population Survey).
    "unemployment_rate": "LNS14000000",
    # The household survey levels in thousands of persons, 16 years and over, seasonally
    # adjusted (Current Population Survey): the labour force, the employed, the unemployed
    # and the people outside the labour force.
    "labour_force": "LNS11000000",
    "employed": "LNS12000000",
    "unemployed": "LNS13000000",
    "not_in_labour_force": "LNS15000000",
    # Total nonfarm employment in thousands, seasonally adjusted (Current Employment
    # Statistics), the source of FRED's PAYEMS series.
    "nonfarm_payrolls": "CES0000000001",
    # Producer Price Index for final demand, not seasonally adjusted, November 2009 = 100:
    # the headline PPI.
    "producer_price_index": "WPUFD4",
    # Export and import price indices of all commodities, not seasonally adjusted,
    # 2000 = 100 (International Price Program).
    "export_price_index": "EIUIQ",
    "import_price_index": "EIUIR",
    # The job openings rate of total nonfarm, seasonally adjusted (Job Openings and Labor
    # Turnover Survey), the source of FRED's JTSJOR series.
    "job_openings_rate": "JTS000000000000000JOR",
    # Average hourly earnings of all employees on private nonfarm payrolls in dollars,
    # seasonally adjusted (Current Employment Statistics), the source of FRED's CES0500000003.
    "average_hourly_earnings": "CES0500000003",
}

# The Consumer Price Index for All Urban Consumers (CPI-U), U.S. city average, not
# seasonally adjusted, 1982-84 = 100: all items, the core index (all items less food and
# energy) and the main components.
CONSUMER_PRICE_SERIES = {
    "all": "CUUR0000SA0",
    "core": "CUUR0000SA0L1E",
    "energy": "CUUR0000SA0E",
    "food": "CUUR0000SAF1",
    "goods": "CUUR0000SAC",
    "services": "CUUR0000SAS",
    "shelter": "CUUR0000SAH1",
}

# The seasonally adjusted CPI-U of all items and less food and energy, the series of the
# monthly changes the BLS reports.
SEASONALLY_ADJUSTED_CONSUMER_PRICE_SERIES = {
    "all": "CUSR0000SA0",
    "core": "CUSR0000SA0L1E",
}

COUNTRY = "United States"


class BLSRequestRefusedError(requests.exceptions.RequestException):
    """The BLS refused the request, e.g. because the daily request limit was reached."""


def collect_recent_bls_series(
    series_id: str,
    description: str,
    fallback: str | None = None,
    columns: dict[str, str] | None = None,
    dataset: str = "series",
) -> pd.DataFrame:
    """
    Retrieves the monthly observations of one or more BLS series for the current and the
    two previous years, in a single request that is cached (for a day by default).

    Args:
        series_id (str): The BLS series identifier, e.g. "LNS14000000".
        description (str): What is retrieved, used in the log and error messages.
        fallback (str | None): What is used instead when the BLS cannot be reached, logged
            as information rather than as an error. Defaults to None.
        columns (dict[str, str] | None): The column name per series identifier, to retrieve
            several series in the same request. Defaults to None, which retrieves
            series_id alone as a "United States" column.
        dataset (str): The cache dataset, which sets how long the answer is kept.
            Defaults to "series".

    Returns:
        pd.DataFrame: One column per series (a single "United States" column by default),
        indexed by month.

    Raises:
        ValueError: When the response has no observations in the expected format.
    """
    columns = columns or {series_id: COUNTRY}

    def fetch() -> pd.DataFrame:
        current_year = datetime.now().year
        response = get_request(
            BASE_URL,
            timeout=60,
            extra_headers={**TOOLKIT_HEADERS, "Content-Type": "application/json"},
            data=json.dumps(
                {
                    "seriesid": list(columns),
                    "startyear": str(current_year - RECENT_YEARS + 1),
                    "endyear": str(current_year),
                }
            ),
        ).json()

        if not isinstance(response, dict):
            raise ValueError(
                "The BLS API answered in an unexpected format (a JSON "
                f"{type(response).__name__} instead of an object), which means it changed."
            )

        # A refused request, such as one over the daily limit, is answered with status 200.
        if response.get("status") != "REQUEST_SUCCEEDED":
            raise BLSRequestRefusedError(
                "The BLS refused the request, which the keyless API does after 25 requests a "
                f"day per IP address: {' '.join(response.get('message', []))}"
            )

        series_values = {}

        try:
            for series in response["Results"]["series"]:
                observations = pd.DataFrame(series["data"])
                observations = observations[
                    observations["period"].str.match(r"^M(0[1-9]|1[0-2])$")
                ]
                index = pd.PeriodIndex(
                    (
                        observations["year"] + "-" + observations["period"].str[1:]
                    ).to_numpy(),
                    freq="M",
                )
                series_values[columns[series["seriesID"]]] = pd.Series(
                    pd.to_numeric(observations["value"], errors="coerce").to_numpy(),
                    index=index,
                )
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(
                f"The BLS response for the {description} has no observations in the expected "
                "format, which means the API changed."
            ) from error

        if not series_values:
            raise ValueError(f"The BLS response for the {description} has no series.")

        return pd.DataFrame(series_values).sort_index()

    return collect_cached_data(
        source=policy_model.BUREAU_OF_LABOR_STATISTICS,
        dataset=dataset,
        entity=f"{','.join(columns)}/recent",
        fetch=fetch,
        description=description,
        fallback=fallback,
    )


def get_unemployment_rate() -> pd.DataFrame:
    """
    Retrieves the latest months of the US unemployment rate, seasonally adjusted (series
    LNS14000000), the headline figure of the monthly Employment Situation report.

    Returns:
        pd.DataFrame: The unemployment rate as a decimal fraction of the labour force
        (0.042 for 4.2%), indexed by month, for the current and the two previous years.
    """
    # The BLS publishes the rate in percent of the labour force.
    return (
        collect_recent_bls_series(
            SERIES["unemployment_rate"],
            "US unemployment rate",
            fallback="the US series is the OECD's, without the months the BLS publishes first",
        )
        / 100
    )


def get_household_survey() -> pd.DataFrame:
    """
    Retrieves the latest months of the US household survey (Current Population Survey) levels: the labour force,
    the employed, the unemployed and the people outside the labour force, in thousands of persons and seasonally
    adjusted, in one request.

    The BLS API returns about the last three years, so the full history, from
    1948, requires a FRED API key.

    Returns:
        pd.DataFrame: A column per level ("Labour Force", "Employed", "Unemployed",
        "Not in Labour Force"), indexed by month.
    """
    columns = {
        SERIES["labour_force"]: "Labour Force",
        SERIES["employed"]: "Employed",
        SERIES["unemployed"]: "Unemployed",
        SERIES["not_in_labour_force"]: "Not in Labour Force",
    }
    survey = collect_recent_bls_series(
        SERIES["labour_force"], "US household survey", columns=columns
    )

    # A refused or failed request has been logged and leaves an empty frame.
    if survey.empty:
        return survey

    return survey[[name for name in columns.values() if name in survey.columns]]


def get_nonfarm_payrolls() -> pd.DataFrame:
    """
    Retrieves the latest months of total nonfarm payroll employment, in thousands of persons and seasonally adjusted
    (series CES0000000001), the headline figure of the monthly Employment Situation report.

    The BLS API returns about the last three years, so the full history, from
    1939, requires a FRED API key.

    Returns:
        pd.DataFrame: A single "United States" column indexed by month.
    """
    payrolls = collect_recent_bls_series(
        SERIES["nonfarm_payrolls"], "nonfarm payrolls"
    ).copy()

    # A refused request (e.g. over the daily limit of the keyless API) or an unreachable
    # BLS has already been logged with the BLS message, and leaves an empty frame without
    # a monthly index to redate.
    if payrolls.empty:
        return payrolls

    # Dated on the first day of each month, as FRED dates the series.
    payrolls.index = payrolls.index.asfreq("D", how="start")
    payrolls.index.name = "Date"

    return payrolls


def get_job_openings_rate() -> pd.DataFrame:
    """
    Retrieve the latest months of the US job openings rate from the Job Openings and Labor Turnover Survey (JOLTS):
    the job openings as a share of employment plus job openings.

    The rate covers total nonfarm, seasonally adjusted (series JTS000000000000000JOR), with the job openings on the
    last business day of the month.

    The BLS API returns about the last three years, so the full history, from December
    2000, requires a FRED API key.

    Returns:
        pd.DataFrame: The job openings rate as a decimal (0.045 for 4.5%), a single
        "United States" column indexed by month.
    """
    # The BLS publishes the rate in percent.
    return (
        collect_recent_bls_series(SERIES["job_openings_rate"], "US job openings rate")
        / 100
    )


def get_average_hourly_earnings() -> pd.DataFrame:
    """
    Retrieve the latest months of the average hourly earnings of all employees on private nonfarm payrolls, in
    dollars and seasonally adjusted (series CES0500000003), from the monthly Employment Situation report.

    The BLS API returns about the last three years, so the full history, from March
    2006, requires a FRED API key.

    Returns:
        pd.DataFrame: A single "United States" column indexed by month.
    """
    return collect_recent_bls_series(
        SERIES["average_hourly_earnings"], "US average hourly earnings"
    )


def get_price_index(measure: str) -> pd.DataFrame:
    """
    Retrieves the latest months of a US price index, not seasonally adjusted: the Producer Price Index for final
    demand (series WPUFD4), or the export or import price index of all commodities (series EIUIQ and EIUIR).

    The BLS API returns about the last three years, so the full history requires
    a FRED API key.

    Args:
        measure (str): The price index. Options are: "producer" (producer price index), "export" (export price index),
            "import" (import price index).

    Returns:
        pd.DataFrame: A single "United States" column indexed by month.
    """
    return collect_recent_bls_series(
        SERIES[f"{measure}_price_index"], f"US {measure} price index"
    )


def get_consumer_price_index() -> pd.DataFrame:
    """
    Retrieve the latest months of the US Consumer Price Index for All Urban Consumers (CPI-U): all items, the core
    index and the main components, 1982-84 = 100.

    The index is not seasonally adjusted; the components are the core index (all items less food and energy), energy,
    food, goods (commodities), services and shelter, retrieved in a single request. The BLS publishes a month at 8:30
    ET on its release day, before any other source.

    The BLS API returns about the last three years, so the full history requires
    a FRED API key.

    Returns:
        pd.DataFrame: One column per measure ("all", "core", "energy", "food", "goods",
        "services" and "shelter"), indexed by month.
    """
    return collect_recent_bls_series(
        CONSUMER_PRICE_SERIES["all"],
        "US consumer price index",
        fallback="the US series ends with the months the other sources have",
        columns={series: measure for measure, series in CONSUMER_PRICE_SERIES.items()},
        dataset="consumer_prices",
    )


def get_seasonally_adjusted_consumer_price_index() -> pd.DataFrame:
    """
    Retrieve the latest months of the seasonally adjusted US Consumer Price Index for All Urban Consumers (CPI-U) of
    all items and less food and energy, 1982-84 = 100 (series CUSR0000SA0 and CUSR0000SA0L1E).

    The BLS API returns about the last three years, so the full history requires
    a FRED API key.

    Returns:
        pd.DataFrame: An "all" and a "core" column, indexed by month.
    """
    return collect_recent_bls_series(
        SEASONALLY_ADJUSTED_CONSUMER_PRICE_SERIES["all"],
        "US seasonally adjusted consumer price index",
        columns={
            series: measure
            for measure, series in SEASONALLY_ADJUSTED_CONSUMER_PRICE_SERIES.items()
        },
        dataset="consumer_prices",
    )
