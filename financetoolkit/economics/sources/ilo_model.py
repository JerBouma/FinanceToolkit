"""International Labour Organization (ILOSTAT) Model"""

__docformat__ = "google"

import io

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.economics.sources import world_bank_model
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request
from financetoolkit.utilities.sources_model import collect_sources

# The ILOSTAT data API, which answers an indicator for every reference area as CSV. The ILO
# publishes its datasets under the Creative Commons Attribution 4.0 licence (CC BY 4.0,
# https://www.ilo.org/rights-and-permissions), which allows reuse for any purpose with credit
# to the ILO: "Source: ILOSTAT, International Labour Organization, https://ilostat.ilo.org".
INDICATOR_URL = "https://rplumber.ilo.org/data/indicator/?id={indicator}&format=.csv"

# The labour income share as a percent of GDP, from the ILO modelled estimates (yearly).
LABOUR_INCOME_SHARE = "LAP_2GDP_NOC_RT_A"


def get_indicator(indicator: str, description: str) -> pd.DataFrame:
    """
    Retrieves a yearly ILOSTAT indicator for every country, such as the labour income share (`LAP_2GDP_NOC_RT_A`).

    The countries are named as the World Bank's list of economies names them (see `world_bank_model.get_economy_names`),
    which names a country as elsewhere in the Finance Toolkit; the ILO's regional and income group aggregates have no
    country code and are left out.

    Args:
        indicator (str): The ILOSTAT indicator, with its frequency (e.g. "LAP_2GDP_NOC_RT_A").
        description (str): What is retrieved, used in the log and error messages.

    Returns:
        pd.DataFrame: The values as published, indexed by year with a column per country.

    Raises:
        ValueError: When the answer misses the expected columns.
    """

    def fetch() -> pd.DataFrame:
        text = get_request(
            INDICATOR_URL.format(indicator=indicator),
            timeout=120,
            extra_headers=TOOLKIT_HEADERS,
        ).content.decode("utf-8-sig")

        if not text.strip():
            return pd.DataFrame()

        data = pd.read_csv(io.StringIO(text), dtype={"time": str})
        require_columns(data, {"ref_area", "time", "obs_value"}, description)

        # One value per country and year; a country reported from two sources keeps the first.
        data = data.dropna(subset=["obs_value"]).drop_duplicates(["ref_area", "time"])
        values = data.pivot(index="time", columns="ref_area", values="obs_value")
        values.index = pd.PeriodIndex(values.index, freq="Y")
        values.index.name = None
        values.columns.name = None

        return values.sort_index().astype(float)

    data = collect_cached_data(
        source=policy_model.INTERNATIONAL_LABOUR_ORGANIZATION,
        dataset="indicator",
        entity=indicator,
        fetch=fetch,
        description=description,
    )

    if data.empty:
        return data

    # Only used to name the countries, so the World Bank is not named as a source of the data.
    with collect_sources():
        economies = world_bank_model.get_economy_names()

    if economies.empty:
        return pd.DataFrame()

    names = economies["Country"]
    data = data[[code for code in data.columns if code in names.index]]

    return data.rename(columns=names.to_dict())


def get_labour_income_share() -> pd.DataFrame:
    """
    Retrieves the labour income share of the ILO modelled estimates: the total labour income (the compensation of
    employees and the part of the mixed income of the self-employed that is labour income) as a share of GDP, yearly
    from 2004 for around 190 countries.

    Returns:
        pd.DataFrame: The share as a decimal (0.56 for 56%), indexed by year with a column per country.
    """
    # The ILO publishes the share in percent.
    return get_indicator(LABOUR_INCOME_SHARE, "labour income share") / 100
