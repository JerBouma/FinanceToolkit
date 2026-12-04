"""FED Model"""

__docformat__ = "google"

import io
from datetime import date

import pandas as pd
import requests

from financetoolkit.cache import policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.economics.helpers import collect_cached_data
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.requests_model import get_request

logger = logger_model.get_logger()

BASE_URL = "https://markets.newyorkfed.org/read"
EXTENSIONS_1 = "?startDt=2000-12-01&eventCodes="
CODES = {
    "EFFR": "500",
    "OBFR": "505",
    "TGCR": "510",
    "BGCR": "515",
    "SOFR": "520",
    "SOFRAI": "525",
}

EXTENSIONS_2 = "&productCode=50&sort=postDt:-1,eventCode:1&format=csv"

COLUMN_NAMES = {
    "Rate (%)": "Rate",
    "1st Percentile (%)": "1st Percentile",
    "25th Percentile (%)": "25th Percentile",
    "75th Percentile (%)": "75th Percentile",
    "99th Percentile (%)": "99th Percentile",
    "Target Rate From (%)": "Target Rate From",
    "Target Rate To (%)": "Target Rate To",
}


def collect_fed_data(fed_code: str) -> pd.DataFrame:
    """
    Collect the data from the Federal Reserve Bank of New York.

    The endpoint returns the full history of a rate in one response and takes no
    date range, so there is nothing to request incrementally. The response is cached
    whole instead, keyed on the rate being asked for.

    Args:
        fed_code (str): The code for the data to be collected.

    Returns:
       pd.DataFrame: A DataFrame containing the data from the Federal
       Reserve Bank of New York, empty (with an error logged) when it cannot be reached.
    """
    cache = get_active_cache()

    if cache is not None:
        cached_data = cache.get(
            source=policy_model.FEDERAL_RESERVE, dataset="rate", entity=fed_code
        )

        if cached_data is not None:
            return cached_data

    url = f"{BASE_URL}{EXTENSIONS_1}{fed_code}{EXTENSIONS_2}"
    try:
        response = get_request(url)
    except requests.exceptions.RequestException as error:
        logger.error(
            "Could not reach the Federal Reserve Bank of New York for the %s rate (%s). No "
            "data is returned for it.",
            fed_code,
            error,
        )
        return pd.DataFrame()
    fed_data = pd.read_csv(io.StringIO(response.text))

    fed_data = fed_data.set_index("Effective Date")

    fed_data.index = pd.PeriodIndex(data=fed_data.index, freq="D")

    fed_data = fed_data.sort_index()

    fed_data = fed_data[
        [
            "Rate (%)",
            "1st Percentile (%)",
            "25th Percentile (%)",
            "75th Percentile (%)",
            "99th Percentile (%)",
            "Volume ($Billions)",
            "Target Rate From (%)",
            "Target Rate To (%)",
        ]
    ]

    fed_data = fed_data.rename(columns=COLUMN_NAMES)

    if cache is not None and not fed_data.empty:
        cache.set(
            source=policy_model.FEDERAL_RESERVE,
            dataset="rate",
            entity=fed_code,
            data=fed_data,
        )

    return fed_data


def get_effective_federal_funds_rate() -> pd.DataFrame:
    """
    Get the Effective Federal Funds Rate from the Federal Reserve Bank of New York over
    time. The Effective Federal Funds Rate is the rate at which banks can
    borrow money from each other for the duration of one day.

    Returns:
       pd.DataFrame: A DataFrame containing the Effective Federal Funds Rate over time.
    """
    fed_code = CODES["EFFR"]

    effective_federal_funds_rate = collect_fed_data(fed_code)

    # The New York Fed publishes every rate column in percent, so they are divided by 100 into decimals. The volume column is a dollar amount and is left alone.  # noqa: E501
    effective_federal_funds_rate.loc[
        :, effective_federal_funds_rate.columns != "Volume ($Billions)"
    ] = (
        effective_federal_funds_rate.loc[
            :, effective_federal_funds_rate.columns != "Volume ($Billions)"
        ]
        / 100
    )

    return effective_federal_funds_rate


def get_overnight_banking_funding_rate() -> pd.DataFrame:
    """
    Get the overnight banking funding rate from the Federal Reserve Bank of New York over
    time. The overnight banking funding rate is the rate at which depository institutions
    can borrow money that are required to meet overnight balances.

    Returns:
       pd.DataFrame: A DataFrame containing the overnight banking funding rate over time.
    """
    fed_code = CODES["OBFR"]

    overnight_banking_funding_rate = collect_fed_data(fed_code)

    # The New York Fed publishes every rate column in percent, so they are divided by 100 into decimals. The volume column is a dollar amount and is left alone.  # noqa: E501
    overnight_banking_funding_rate.loc[
        :, overnight_banking_funding_rate.columns != "Volume ($Billions)"
    ] = (
        overnight_banking_funding_rate.loc[
            :, overnight_banking_funding_rate.columns != "Volume ($Billions)"
        ]
        / 100
    )

    return overnight_banking_funding_rate


def get_tri_party_general_collateral_rate() -> pd.DataFrame:
    """
    Get the tri-party general collateral rate from the Federal Reserve Bank of New York over
    time. The tri-party general collateral rate covers specific-counterparty tri-party
    general collateral repo transactions.

    Returns:
       pd.DataFrame: A DataFrame containing the tri-party general collateral rate over time.
    """
    fed_code = CODES["TGCR"]

    tri_party_general_collateral_rate = collect_fed_data(fed_code)

    # The New York Fed publishes every rate column in percent, so they are divided by 100 into decimals. The volume column is a dollar amount and is left alone.  # noqa: E501
    tri_party_general_collateral_rate.loc[
        :, tri_party_general_collateral_rate.columns != "Volume ($Billions)"
    ] = (
        tri_party_general_collateral_rate.loc[
            :, tri_party_general_collateral_rate.columns != "Volume ($Billions)"
        ]
        / 100
    )

    return tri_party_general_collateral_rate


def get_broad_general_collateral_rate() -> pd.DataFrame:
    """
    Get the Broad General Collateral Rate from the Federal Reserve Bank of New York over
    time. The Broad General Collateral Rate is a measure of rates on
    overnight Treasury general collateral repo transactions.

    Returns:
       pd.DataFrame: A DataFrame containing the Broad General Collateral Rate over time.
    """
    fed_code = CODES["BGCR"]

    broad_general_collateral_rate = collect_fed_data(fed_code)

    # The New York Fed publishes every rate column in percent, so they are divided by 100 into decimals. The volume column is a dollar amount and is left alone.  # noqa: E501
    broad_general_collateral_rate.loc[
        :, broad_general_collateral_rate.columns != "Volume ($Billions)"
    ] = (
        broad_general_collateral_rate.loc[
            :, broad_general_collateral_rate.columns != "Volume ($Billions)"
        ]
        / 100
    )

    return broad_general_collateral_rate


def get_secured_overnight_financing_rate() -> pd.DataFrame:
    """
    Get the Secured Overnight Financing Rate (SOFR) from the Federal Reserve Bank of
    New York over time. The Secured Overnight Financing Rate is broad measure of
    the cost of borrowing cash overnight collateralized by Treasury securities.

    Returns:
       pd.DataFrame: A DataFrame containing the Secured Overnight Financing Rate over time.
    """
    fed_code = CODES["SOFR"]

    secured_overnight_financing_rate = collect_fed_data(fed_code)

    # The New York Fed publishes every rate column in percent, so they are divided by 100 into decimals. The volume column is a dollar amount and is left alone.  # noqa: E501
    secured_overnight_financing_rate.loc[
        :, secured_overnight_financing_rate.columns != "Volume ($Billions)"
    ] = (
        secured_overnight_financing_rate.loc[
            :, secured_overnight_financing_rate.columns != "Volume ($Billions)"
        ]
        / 100
    )

    return secured_overnight_financing_rate


def get_overnight_rate() -> pd.DataFrame:
    """
    Get the Secured Overnight Financing Rate (SOFR), the overnight rate of the United
    States, as a "United States" column next to the overnight rates of other countries.

    Returns:
        pd.DataFrame: The daily rate as a decimal in the column "United States".
    """
    # The New York Fed publishes the full history of SOFR in one file.
    rate = get_secured_overnight_financing_rate()
    return (
        rate[["Rate"]].rename(columns={"Rate": "United States"})
        if not rate.empty
        else rate
    )


# The results of the New York Fed's repo and reverse repo operations, from 2013, under the
# New York Fed's terms of use (use, copy and distribute with attribution):
# https://www.newyorkfed.org/privacy/termsofuse
REPO_OPERATIONS_URL = "https://markets.newyorkfed.org/api/rp/results/search.json"
REVERSE_REPO_FIRST_DATE = "2013-01-01"


def get_overnight_reverse_repo() -> pd.DataFrame:
    """
    Retrieves the daily results of the Federal Reserve's overnight reverse repurchase agreement (ON RRP) facility from
    2013: the amount money market funds, banks, government-sponsored enterprises and primary dealers placed with the
    Fed overnight against Treasury collateral, the rate it paid and how many counterparties took part.

    Term operations are left out. A day with more than one overnight operation (a small value exercise beside the
    daily operation) adds their amounts and takes the rate and counterparties of the largest.

    Returns:
        pd.DataFrame: The amount accepted in millions of US dollars, the award rate as a
        decimal and the number of accepted counterparties, indexed by day.

    Raises:
        ValueError: When the response has no operations in the expected format.
    """
    description = "overnight reverse repo operations"

    def fetch() -> pd.DataFrame:
        response = get_request(
            f"{REPO_OPERATIONS_URL}?startDate={REVERSE_REPO_FIRST_DATE}"
            f"&endDate={date.today().isoformat()}&operationTypes=reverserepo",
            timeout=120,
        ).json()
        operations = (
            response.get("repo", {}).get("operations")
            if isinstance(response, dict)
            else None
        )

        if operations is None:
            raise ValueError(
                f"The New York Fed response for the {description} has no operations, "
                "which means the markets API changed."
            )

        records = [
            {
                "Date": operation.get("operationDate"),
                # Published in dollars.
                "Amount": pd.to_numeric(
                    operation.get("totalAmtAccepted"), errors="coerce"
                )
                / 1e6,
                "Award Rate": pd.to_numeric(
                    (operation.get("details") or [{}])[0].get("percentAwardRate"),
                    errors="coerce",
                )
                / 100,
                "Counterparties": pd.to_numeric(
                    operation.get("acceptedCpty"), errors="coerce"
                ),
            }
            for operation in operations
            if operation.get("term") == "Overnight"
            and operation.get("auctionStatus") == "Results"
        ]

        if not records:
            return pd.DataFrame()

        data = pd.DataFrame(records).dropna(subset=["Date"])
        data["Date"] = pd.PeriodIndex(pd.to_datetime(data["Date"]), freq="D")
        data = data.sort_values(["Date", "Amount"])
        daily = data.groupby("Date").agg(
            {"Amount": "sum", "Award Rate": "last", "Counterparties": "last"}
        )
        daily.index.name = None

        return daily.rename(columns={"Amount": "Amount Accepted"})

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE,
        dataset="series",
        entity="overnight_reverse_repo",
        fetch=fetch,
        description=description,
    )
