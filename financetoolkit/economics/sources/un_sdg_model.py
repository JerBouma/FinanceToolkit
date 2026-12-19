"""United Nations Sustainable Development Goals Model"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import (
    collect_cached_data,
    normalize_requested_countries,
)
from financetoolkit.utilities.error_model import check_option
from financetoolkit.utilities.requests_model import get_request

# The Global SDG Indicators Database of the United Nations Statistics Division, which
# answers every country and region of a series in one request.
SERIES_URL = (
    "https://unstats.un.org/sdgapi/v1/sdg/Series/Data?seriesCode={series}"
    "&pageSize=20000&page={page}{areas}"
)
# The countries and regions of the database, as a tree in which every country is a leaf.
AREAS_URL = "https://unstats.un.org/sdgapi/v1/sdg/GeoArea/Tree"

# The database names countries as the United Nations does. The names that differ from the
# ones used across the Economics module, which follows the World Bank and the OECD.
UN_TO_COUNTRY_NAMES = {
    "United Republic of Tanzania": "Tanzania",
    "Congo": "Republic of the Congo",
    "Eswatini": "Swaziland",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Ivory Coast",
    "State of Palestine": "Palestine",
    "Syrian Arab Republic": "Syria",
    "Türkiye": "Turkey",
    "Iran (Islamic Republic of)": "Iran",
    "China, Hong Kong Special Administrative Region": "Hong Kong",
    "China, Macao Special Administrative Region": "Macau",
    "Democratic People's Republic of Korea": "North Korea",
    "Republic of Korea": "South Korea",
    "Brunei Darussalam": "Brunei",
    "Lao People's Democratic Republic": "Laos",
    "Viet Nam": "Vietnam",
    "Bahamas (The)": "Bahamas",
    "Saint Vincent and the Grenadines": "St-Vincent",
    "Sint Maarten (Dutch part)": "Sint Maarten",
    "United States Virgin Islands": "US Virgin Islands",
    "Saint Martin (French Part)": "Saint Martin",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Micronesia (Federated States of)": "Micronesia",
    "Naoero": "Nauru",
    "Czechia": "Czech Republic",
    "Republic of Moldova": "Moldova",
    "Russian Federation": "Russia",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "North Macedonia": "Macedonia",
    "Netherlands (Kingdom of the)": "Netherlands",
    "United States of America": "United States",
}

# The areas of the database that are not countries of their own: parts of a country and
# states that no longer exist, which a column per country would double count.
NOT_COUNTRIES = (
    "[former]",
    "(Mainland)",
    "(Zanzibar)",
    "(Central Iraq)",
    "(Kurdistan Region)",
    "(England and Wales)",
    "(Northern Ireland)",
    "(Scotland)",
    "Other non-specified areas",
    "Areas not elsewhere specified",
)

# The geographic area code of the world as a whole.
WORLD_CODE = "1"


def read_countries(tree: object) -> pd.DataFrame:
    """
    Reads the countries out of the area tree of the database, in which every country is a leaf.

    Args:
        tree (object): The decoded area tree.

    Returns:
        pd.DataFrame: The name of each country (as the Finance Toolkit names it) per geographic
        area code, with the world as "World".

    Raises:
        ValueError: When the answer is not a tree or holds no country.
    """
    if not isinstance(tree, list):
        raise ValueError(
            f"The United Nations list of areas is not a tree: {str(tree)[:200]}"
        )

    names: dict[str, str] = {}
    areas = list(tree)

    while areas:
        area = areas.pop()

        if area.get("type") == "Country" and not any(
            marker in area["geoAreaName"] for marker in NOT_COUNTRIES
        ):
            names[str(area["geoAreaCode"])] = UN_TO_COUNTRY_NAMES.get(
                area["geoAreaName"], area["geoAreaName"]
            )

        areas.extend(area.get("children") or [])

    if not names:
        raise ValueError("The United Nations list of countries is empty.")

    names[WORLD_CODE] = "World"

    return pd.DataFrame({"Country": list(names.values())}, index=list(names))


def get_country_names() -> pd.Series:
    """
    Retrieves the countries and territories of the database, named as elsewhere in the Finance Toolkit,
    which leaves out the regions and groups of countries (such as Sub-Saharan Africa) it also holds.

    Returns:
        pd.Series: The name of each country per geographic area code (as text), with the world as "World".
    """
    countries = collect_cached_data(
        source=policy_model.UNITED_NATIONS,
        dataset="areas",
        entity="countries",
        fetch=lambda: read_countries(get_request(AREAS_URL, timeout=120).json()),
        description="United Nations countries",
    )

    return countries["Country"] if not countries.empty else pd.Series(dtype=str)


def request_records(series: str, areas: str, description: str) -> list[dict]:
    """
    Requests every page of the records of a series.

    Args:
        series (str): The series code.
        areas (str): The area codes to request, as "&areaCode=528&areaCode=276", or empty for every area.
        description (str): What is retrieved, used in the error messages.

    Returns:
        list[dict]: The records.

    Raises:
        ValueError: When an answer is not a page of records.
    """
    records: list[dict] = []
    page, pages = 1, 1

    while page <= pages:
        answer = get_request(
            SERIES_URL.format(series=series, page=page, areas=areas), timeout=170
        ).json()

        if not isinstance(answer, dict) or "data" not in answer:
            raise ValueError(
                f"The United Nations answer for the {description} is not a page of "
                f"records: {str(answer)[:200]}"
            )

        pages = int(answer.get("totalPages", 1))
        records.extend(answer["data"])
        page += 1

    return records


def parse_records(
    records: list[dict],
    names: pd.Series,
    dimensions: dict[str, str],
    description: str,
) -> pd.DataFrame:
    """
    Turns the records of a series into a year by country table, for the breakdown pinned by the
    dimensions and the countries (and the world) in the names.

    Args:
        records (list[dict]): The records.
        names (pd.Series): The name of each country per geographic area code.
        dimensions (dict[str, str]): The value each breakdown is pinned to.
        description (str): What is retrieved, used in the error messages.

    Returns:
        pd.DataFrame: The values as published, indexed by year with a column per country.

    Raises:
        ValueError: When a record misses a field or a country has more than one value in a year.
    """
    kept = [
        record
        for record in records
        if str(record.get("geoAreaCode")) in names.index
        and all(
            (record.get("dimensions") or {}).get(name) == value
            for name, value in dimensions.items()
        )
    ]

    if not kept:
        return pd.DataFrame()

    try:
        observations = pd.DataFrame(
            {
                "country": [names[str(record["geoAreaCode"])] for record in kept],
                "year": [int(float(record["timePeriodStart"])) for record in kept],
                "value": [record["value"] for record in kept],
            }
        )
    except KeyError as error:
        raise ValueError(
            f"The United Nations records of the {description} miss the field {error}, "
            "which means the API changed."
        ) from error

    # Some values are bounds such as "<0.1", which are no figure.
    observations["value"] = pd.to_numeric(observations["value"], errors="coerce")
    observations = observations.dropna(subset=["value"])

    if observations.duplicated(["country", "year"]).any():
        raise ValueError(
            f"The United Nations series of the {description} holds more than one value "
            "per country and year, so a breakdown is not pinned."
        )

    data = observations.pivot(index="year", columns="country", values="value")
    data.index = pd.PeriodIndex(data.index.astype(str), freq="Y")
    data.index.name = None
    data.columns.name = None

    return data.sort_index().astype(float)


def get_series(
    series: str,
    description: str,
    dimensions: dict[str, str] | None = None,
    countries: list[str] | str | None = None,
) -> pd.DataFrame:
    """
    Retrieves a yearly series of the Global SDG Indicators Database for the countries asked for, or every
    country and the world.

    A series is published per breakdown (by sex, by area, by age and so on); the breakdown that is
    wanted is pinned with the dimensions, since two values of one country and year would otherwise
    land in one column. The database answers a request for all countries slowly (up to a minute for
    the longest series) and a request for a few countries within seconds, so the countries asked for
    are requested by themselves and each combination is cached.

    Args:
        series (str): The series code, e.g. "SH_DYN_MORT" for the under-five mortality rate.
        description (str): What is retrieved, used in the log and error messages.
        dimensions (dict[str, str] | None): The value to pin each breakdown to, e.g. {"Sex": "BOTHSEX"}.
            Defaults to None, for a series without a breakdown.
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The values as published, indexed by year with a column per country (and "World").

    Raises:
        ValueError: When the answer is not in the expected format or holds more than one value
            per country and year.
    """
    dimensions = dimensions or {}
    names = get_country_names()

    if names.empty:
        return pd.DataFrame()

    requested = normalize_requested_countries(countries, names.values)
    codes = (
        sorted(code for code, name in names.items() if name in requested)
        if requested is not None
        else []
    )

    # None of the countries asked for is in the database.
    if requested is not None and not codes:
        return pd.DataFrame()

    areas = "".join(f"&areaCode={code}" for code in codes)

    return collect_cached_data(
        source=policy_model.UNITED_NATIONS,
        dataset="series",
        entity=f"{series}?{sorted(dimensions.items())}&{codes}",
        fetch=lambda: parse_records(
            request_records(series, areas, description), names, dimensions, description
        ),
        description=description,
    )


def get_under_five_mortality_rate(
    countries: list[str] | str | None = None,
) -> pd.DataFrame:
    """
    Retrieve the yearly under-five mortality rate (SDG indicator 3.2.1): the probability of a child dying
    before the age of five, for both sexes.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The deaths per 1,000 live births, indexed by year with a column per country.
    """
    return get_series(
        "SH_DYN_MORT",
        "under-five mortality rate",
        {"Sex": "BOTHSEX"},
        countries,
    )


def get_maternal_mortality_ratio(
    countries: list[str] | str | None = None,
) -> pd.DataFrame:
    """
    Retrieve the yearly maternal mortality ratio (SDG indicator 3.1.1): the maternal deaths per 100,000 live births.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The deaths per 100,000 live births, indexed by year with a column per country.
    """
    return get_series("SH_STA_MORT", "maternal mortality ratio", None, countries)


def get_women_in_parliament(
    countries: list[str] | str | None = None,
) -> pd.DataFrame:
    """
    Retrieve the yearly proportion of seats held by women in national parliaments (SDG indicator 5.5.1),
    on 1 February of the year.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The share of the seats as a decimal (0.32 for 32%), indexed by year with a column
        per country.
    """
    return get_series("SG_GEN_PARL", "women in parliament", None, countries) / 100


def get_internet_usage(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly proportion of individuals using the Internet (SDG indicator 17.8.1), both sexes.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The share of the population as a decimal (0.9 for 90%), indexed by year with a
        column per country.
    """
    return (
        get_series(
            "IT_USE_ii99",
            "internet usage",
            {"Sex": "BOTHSEX"},
            countries,
        )
        / 100
    )


def get_homicide_rate(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly number of victims of intentional homicide per population (SDG indicator 16.1.1),
    both sexes.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The victims per 100,000 people, indexed by year with a column per country.
    """
    return get_series(
        "VC_IHR_PSRC",
        "homicide rate",
        {"Sex": "BOTHSEX"},
        countries,
    )


# The education levels of the completion rate (SDG indicator 4.1.2), by the code of the database.
EDUCATION_LEVELS = {
    "primary": "PRIMAR",
    "lower_secondary": "LOWSEC",
    "upper_secondary": "UPPSEC",
}


def get_education_completion_rate(
    countries: list[str] | str | None = None, level: str = "upper_secondary"
) -> pd.DataFrame:
    """
    Retrieve the yearly completion rate of an education level (SDG indicator 4.1.2): the share of the
    children three to five years older than the intended age of entry into the last grade of the level
    who completed it, for both sexes, all areas and all wealth quintiles together.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.
        level (str): The education level. Options are: "primary", "lower_secondary", "upper_secondary".
            Defaults to "upper_secondary".

    Returns:
        pd.DataFrame: The completion rate as a decimal (0.85 for 85%), indexed by year with a column per
        country.
    """
    check_option("level", level, EDUCATION_LEVELS)

    return (
        get_series(
            "SE_TOT_CPLR",
            f"{level.replace('_', ' ')} education completion rate",
            {
                "Sex": "BOTHSEX",
                "Location": "ALLAREA",
                "Quantile": "_T",
                "Education level": EDUCATION_LEVELS[level],
            },
            countries,
        )
        / 100
    )


def get_electricity_access(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly proportion of the population with access to electricity (SDG indicator 7.1.1),
    urban and rural areas together.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The share of the population as a decimal (0.95 for 95%), indexed by year with a
        column per country.
    """
    return (
        get_series(
            "EG_ACS_ELEC",
            "access to electricity",
            {"Location": "ALLAREA"},
            countries,
        )
        / 100
    )


def get_safe_drinking_water(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly proportion of the population using safely managed drinking water services (SDG
    indicator 6.1.1), urban and rural areas together.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The share of the population as a decimal (0.9 for 90%), indexed by year with a
        column per country.
    """
    return (
        get_series(
            "SH_H2O_SAFE",
            "safely managed drinking water",
            {"Location": "ALLAREA"},
            countries,
        )
        / 100
    )


def get_air_pollution(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly annual mean level of fine particulate matter (PM2.5), weighted by population (SDG
    indicator 11.6.2), over all areas of a country.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The micrograms per cubic metre, indexed by year with a column per country.
    """
    return get_series(
        "EN_ATM_PM25",
        "air pollution",
        {"Location": "ALLAREA"},
        countries,
    )


def get_water_stress(countries: list[str] | str | None = None) -> pd.DataFrame:
    """
    Retrieve the yearly level of water stress (SDG indicator 6.4.2): the freshwater withdrawal of all
    sectors as a proportion of the available freshwater resources.

    Args:
        countries (list[str] | str | None): The countries to retrieve. Defaults to None, which retrieves
            every country.

    Returns:
        pd.DataFrame: The withdrawal over the resources as a decimal (0.3 for 30%), indexed by year with a
        column per country.
    """
    return (
        get_series(
            "ER_H2O_STRESS",
            "water stress",
            {"Activity": "TOTAL"},
            countries,
        )
        / 100
    )
