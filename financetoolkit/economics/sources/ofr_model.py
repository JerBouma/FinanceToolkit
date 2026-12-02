"""Office of Financial Research (OFR) Model"""

__docformat__ = "google"

import io

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.requests_model import get_request

# The OFR publishes the full daily history of its Financial Stress Index as one file,
# refreshed every business day. It is a work of the US government (public domain); the OFR
# asks to cite it as "Office of Financial Research, OFR Financial Stress Index":
# https://www.financialresearch.gov/financial-stress-index/
URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"

# The index and the contributions it is the sum of, by category and by region.
COLUMNS = {
    "OFR FSI": "Financial Stress Index",
    "Credit": "Credit",
    "Equity valuation": "Equity Valuation",
    "Safe assets": "Safe Assets",
    "Funding": "Funding",
    "Volatility": "Volatility",
    "United States": "United States",
    "Other advanced economies": "Other Advanced Economies",
    "Emerging markets": "Emerging Markets",
}


def get_financial_stress_index() -> pd.DataFrame:
    """
    Retrieves the daily OFR Financial Stress Index from 2000 with the contribution of each of its five categories
    (credit, equity valuation, safe assets, funding, volatility) and three regions.

    Returns:
        pd.DataFrame: The index and its contributions as published, indexed by day with a
        column each.

    Raises:
        ValueError: When the file misses the date or any of the columns.
    """
    description = "OFR Financial Stress Index"

    def fetch() -> pd.DataFrame:
        data = pd.read_csv(io.StringIO(get_request(URL, timeout=60).text))
        data.columns = [str(column).strip() for column in data.columns]
        require_columns(data, {"Date", *COLUMNS}, description)

        values = data[list(COLUMNS)].apply(pd.to_numeric, errors="coerce")
        values.index = pd.PeriodIndex(
            pd.to_datetime(data["Date"], format="%Y-%m-%d"), freq="D"
        )
        values.index.name = None

        return values.rename(columns=COLUMNS).dropna(how="all").sort_index()

    return collect_cached_data(
        source=policy_model.OFFICE_OF_FINANCIAL_RESEARCH,
        dataset="financial_stress_index",
        entity="fsi",
        fetch=fetch,
        description=description,
    )
