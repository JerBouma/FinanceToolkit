"""Economic Policy Uncertainty and Geopolitical Risk Model"""

__docformat__ = "google"

import re

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.excel_model import read_excel
from financetoolkit.utilities.requests_model import get_request

# The Economic Policy Uncertainty indices of Baker, Bloom and Davis and the national
# indices built the same way, licensed under CC BY 4.0 (https://www.policyuncertainty.com/).
# The all-country file holds the monthly index of 21 countries and the global index, the
# US file the US news-based index, which it extends a few months beyond the all-country file.
EPU_ALL_COUNTRIES_URL = "https://www.policyuncertainty.com/media/All_Country_Data.xlsx"
EPU_UNITED_STATES_URL = (
    "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx"
)

# The names that differ from the ones used elsewhere in the Finance Toolkit. GEPU_current
# is the global index weighted by GDP at market exchange rates; the PPP-weighted version
# (GEPU_ppp) and the two Chinese indices the hybrid "China" index is spliced from are left out.
EPU_NAMES = {
    "GEPU_current": "World",
    "Korea": "South Korea",
    "UK": "United Kingdom",
    "US": "United States",
}
EPU_EXCLUDED = {"GEPU_ppp", "SCMP China", "Mainland China"}

# The Geopolitical Risk index of Caldara and Iacoviello, "open access under the Creative
# Commons BY license" with the paper and the website as the source
# (https://www.matteoiacoviello.com/gpr.htm). The monthly file holds the recent index (from
# 1985, ten newspapers) and the historical one (from 1900, three newspapers), each with its
# threats and acts, and the share of articles per country.
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"

GPR_INDEX_COLUMNS = {
    False: {"GPR": "World", "GPRT": "World Threats", "GPRA": "World Acts"},
    True: {"GPRH": "World", "GPRHT": "World Threats", "GPRHA": "World Acts"},
}
GPR_SHARE_COLUMNS = {False: ("SHARE_GPR", "GPRC_"), True: ("SHARE_GPRH", "GPRHC_")}

# The country a share column covers, from the label the file gives it in its last columns.
GPR_COUNTRY_LABEL = re.compile(r"Percent of articles \((.+)\)\s*$")


def _monthly_index(years: pd.Series, months: pd.Series) -> pd.PeriodIndex:
    """
    Builds a monthly index from the year and month columns of a policy uncertainty file.

    Args:
        years (pd.Series): The years.
        months (pd.Series): The months, 1 to 12.

    Returns:
        pd.PeriodIndex: The months.
    """
    return pd.PeriodIndex.from_fields(
        year=years.astype(int).to_numpy(), month=months.astype(int).to_numpy(), freq="M"
    )


def _read_policy_uncertainty_file(url: str, description: str) -> pd.DataFrame:
    """
    Reads a monthly policy uncertainty workbook: a Year and a Month column, a column per
    index, and notes and citations below the data.

    Args:
        url (str): The workbook.
        description (str): What it holds, used in the error messages.

    Returns:
        pd.DataFrame: The indices, indexed by month.
    """
    data = read_excel(get_request(url, timeout=60).content, description=description)
    data.columns = [str(column).strip() for column in data.columns]
    require_columns(data, {"Year", "Month"}, description)

    # The notes and citations below the data have no month.
    years = pd.to_numeric(data["Year"], errors="coerce")
    months = pd.to_numeric(data["Month"], errors="coerce")
    rows = years.notna() & months.between(1, 12)

    values = data.loc[rows].drop(columns=["Year", "Month"])
    values = values.apply(pd.to_numeric, errors="coerce")
    values.index = _monthly_index(years[rows], months[rows])

    return values.sort_index()


def get_economic_policy_uncertainty() -> pd.DataFrame:
    """
    Retrieves the monthly Economic Policy Uncertainty index of 21 countries and the world, the share of newspaper
    articles about policy-related economic uncertainty, scaled to an average of 100.

    The United States is the news-based index of the US file, which runs a few months
    ahead of the all-country file and holds the latest revision of its recent months.

    Returns:
        pd.DataFrame: The index levels, indexed by month with a column per country and a
        "World" column.

    Raises:
        ValueError: When a file misses the year, month or US index column.
    """
    description = "Economic Policy Uncertainty indices"

    def fetch() -> pd.DataFrame:
        countries = _read_policy_uncertainty_file(EPU_ALL_COUNTRIES_URL, description)
        countries = countries.drop(
            columns=[column for column in countries.columns if column in EPU_EXCLUDED]
        ).rename(columns=EPU_NAMES)

        united_states = _read_policy_uncertainty_file(
            EPU_UNITED_STATES_URL, "US Economic Policy Uncertainty index"
        )
        require_columns(
            united_states,
            {"News_Based_Policy_Uncert_Index"},
            "US Economic Policy Uncertainty index",
        )

        countries = countries.reindex(countries.index.union(united_states.index))
        countries["United States"] = united_states["News_Based_Policy_Uncert_Index"]
        countries.index.name = None

        return countries.dropna(how="all")

    return collect_cached_data(
        source=policy_model.ECONOMIC_POLICY_UNCERTAINTY,
        dataset="index",
        entity="all_countries",
        fetch=fetch,
        description=description,
    )


def get_geopolitical_risk(historical: bool = False) -> pd.DataFrame:
    """
    Retrieves the monthly Geopolitical Risk index of Caldara and Iacoviello, its threats and acts, and the share of
    newspaper articles about geopolitical risk per country.

    Args:
        historical (bool): Whether to retrieve the historical index (three newspapers, from
            1900) rather than the recent one (ten newspapers, from 1985). Defaults to False.

    Returns:
        pd.DataFrame: Two column levels, "Index" (the world index, threats and acts, with
        an average of 100 over 1985 to 2019 for the recent and 1900 to 2019 for the
        historical index) and "Share" (the share of articles about geopolitical risk, in
        the world and per country, as decimals), indexed by month.

    Raises:
        ValueError: When the file misses the month or the index columns.
    """
    description = "Geopolitical Risk index"

    def fetch() -> pd.DataFrame:
        data = read_excel(
            get_request(GPR_URL, timeout=120).content, description=description
        )
        index_columns = GPR_INDEX_COLUMNS[historical]
        world_share, country_prefix = GPR_SHARE_COLUMNS[historical]
        require_columns(
            data,
            {"month", "var_name", "var_label", world_share, *index_columns},
            description,
        )

        # The country of every share column, from the labels in the last two columns.
        labels = data[["var_name", "var_label"]].dropna()
        countries = {
            name: match.group(1)
            for name, label in zip(labels["var_name"], labels["var_label"], strict=True)
            if str(name).startswith(country_prefix)
            and (match := GPR_COUNTRY_LABEL.search(str(label)))
        }

        months = pd.to_datetime(data["month"], errors="coerce")
        rows = months.notna()
        months = pd.PeriodIndex(months[rows].to_numpy(), freq="M")

        index = data.loc[rows, list(index_columns)].rename(columns=index_columns)
        # The shares are published in percent.
        shares = (
            data.loc[rows, [world_share, *countries]].rename(
                columns={world_share: "World", **countries}
            )
            / 100
        )

        frame = pd.concat({"Index": index, "Share": shares}, axis=1)
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame.index = months

        return frame.dropna(how="all").sort_index()

    return collect_cached_data(
        source=policy_model.GEOPOLITICAL_RISK,
        dataset="index",
        entity="historical" if historical else "recent",
        fetch=fetch,
        description=description,
    )
