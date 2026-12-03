"""U.S. Bureau of Economic Analysis (BEA) Model"""

__docformat__ = "google"

import re
from decimal import Decimal

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, to_us_series
from financetoolkit.helpers import round_half_up
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request

# Every monthly series of the National Income and Product Accounts in one text file, one
# row per series and month: W875RX,2026M09,"17,015,175". The BEA's own API needs a key.
URL = "https://apps.bea.gov/national/Release/TXT/NipaDataM.txt"

# Real personal income excluding current transfer receipts (NIPA table 2.6, line 36), in
# millions of chained dollars, the source of FRED's W875RX1 series.
REAL_PERSONAL_INCOME = "W875RX"


def get_real_personal_income() -> pd.DataFrame:
    """
    Retrieves the monthly real personal income excluding current transfer receipts, in billions of chained dollars at
    a seasonally adjusted annual rate, from the U.S. Bureau of Economic Analysis, from 1959.

    The BEA's file holds the series in millions. It is converted to billions rounded to
    one decimal, rounding a half up, the figures the BEA publishes in its tables.

    Returns:
        pd.DataFrame: A single "United States" column indexed by the first day of each
        month ("Date").

    Raises:
        ValueError: When the file has no rows for the series, which means its layout
            changed.
    """
    description = "real personal income"
    row_pattern = re.compile(
        rf'^{REAL_PERSONAL_INCOME},(\d{{4}})M(\d{{2}}),"?([\d,.\-]+)"?\s*$', re.M
    )

    def fetch() -> pd.DataFrame:
        # The file holds every NIPA series (tens of megabytes), so only the rows of this
        # series are kept from the text.
        text = get_request(URL, timeout=300, extra_headers=TOOLKIT_HEADERS).text
        observations = {
            pd.Period(f"{year}-{month}-01", freq="D"): round_half_up(
                Decimal(value.replace(",", "")) / 1000, 1
            )
            for year, month, value in row_pattern.findall(text)
        }

        return to_us_series(
            observations, f"BEA's NIPA file ({REAL_PERSONAL_INCOME})", description
        )

    return collect_cached_data(
        source=policy_model.BUREAU_OF_ECONOMIC_ANALYSIS,
        dataset="series",
        entity=REAL_PERSONAL_INCOME,
        fetch=fetch,
        description=description,
    )


# Every annual series of the National Income and Product Accounts, in the layout of the
# monthly file: A001RD,2025,"128.801".
ANNUAL_URL = "https://apps.bea.gov/national/Release/TXT/NipaDataA.txt"

# The implicit price deflator of the gross national product (NIPA table 1.7.9, line 4,
# 2017 = 100), the price-level index of Ohlson's (1980) O-Score.
GROSS_NATIONAL_PRODUCT_DEFLATOR = "A001RD"


def get_gross_national_product_deflator() -> pd.DataFrame:
    """
    Retrieves the yearly implicit price deflator of the US gross national product (2017 =
    100) from the U.S. Bureau of Economic Analysis, from 1929.

    Returns:
        pd.DataFrame: A single "United States" column indexed by year.

    Raises:
        ValueError: When the file has no rows for the series, which means its layout
            changed.
    """
    description = "gross national product deflator"
    row_pattern = re.compile(
        rf'^{GROSS_NATIONAL_PRODUCT_DEFLATOR},(\d{{4}}),"?([\d,.\-]+)"?\s*$', re.M
    )

    def fetch() -> pd.DataFrame:
        # The file holds every annual NIPA series (about 12 MB), so only the rows of this
        # series are kept from the text.
        text = get_request(ANNUAL_URL, timeout=300, extra_headers=TOOLKIT_HEADERS).text
        observations = {
            pd.Period(year, freq="Y"): float(value.replace(",", ""))
            for year, value in row_pattern.findall(text)
        }
        if not observations:
            raise ValueError(
                f"BEA's NIPA file has no {description} "
                f"({GROSS_NATIONAL_PRODUCT_DEFLATOR}), which means its layout changed."
            )

        return pd.DataFrame(
            {"United States": list(observations.values())},
            index=pd.PeriodIndex(list(observations), freq="Y", name="Date"),
        ).sort_index()

    return collect_cached_data(
        source=policy_model.BUREAU_OF_ECONOMIC_ANALYSIS,
        dataset="series",
        entity=GROSS_NATIONAL_PRODUCT_DEFLATOR,
        fetch=fetch,
        description=description,
    )


# The price indices of personal consumption expenditures (NIPA table 2.8.4, lines 1 and 25,
# 2017 = 100, seasonally adjusted): all items and excluding food and energy, the sources of
# FRED's PCEPI and PCEPILFE series.
PERSONAL_CONSUMPTION_PRICES = {"DPCERG": "pce", "DPCCRG": "core_pce"}


def _read_series(url: str, codes: dict[str, str], frequency: str) -> pd.DataFrame:
    """
    Reads the rows of some series from one of the BEA's NIPA text files.

    Args:
        url (str): The monthly (NipaDataM.txt) or quarterly (NipaDataQ.txt) file.
        codes (dict[str, str]): The column name per series code.
        frequency (str): "M" for the monthly file or "Q" for the quarterly file.

    Returns:
        pd.DataFrame: A column per series as published (millions of dollars or index points), indexed by month or
        quarter.

    Raises:
        ValueError: When the file has no rows for one of the series, which means its layout changed.
    """
    row_pattern = re.compile(
        rf'^({"|".join(codes)}),(\d{{4}})({frequency}\d{{1,2}}),"?([\d,.\-]+)"?\s*$',
        re.M,
    )
    # The file holds every NIPA series (tens of megabytes), so only the rows of these series
    # are kept from the text.
    text = get_request(url, timeout=300, extra_headers=TOOLKIT_HEADERS).text
    observations: dict[str, dict[pd.Period, float]] = {
        name: {} for name in codes.values()
    }

    for code, year, period, value in row_pattern.findall(text):
        index = (
            pd.Period(f"{year}-{period[1:]}", freq="M")
            if frequency == "M"
            else pd.Period(f"{year}Q{period[1:]}", freq="Q")
        )
        observations[codes[code]][index] = float(value.replace(",", ""))

    if missing := [code for code, name in codes.items() if not observations[name]]:
        raise ValueError(
            f"BEA's NIPA file has no rows for {', '.join(missing)}, which means its layout changed."
        )

    return pd.DataFrame(observations).sort_index()


def get_personal_consumption_price_index() -> pd.DataFrame:
    """
    Retrieves the monthly chain-type price index of personal consumption expenditures (PCE) and of PCE excluding food
    and energy (core PCE), seasonally adjusted, 2017 = 100, from the U.S. Bureau of Economic Analysis, from 1959.

    Returns:
        pd.DataFrame: A "pce" and a "core_pce" column, indexed by month.
    """
    description = "personal consumption expenditures price index"

    return collect_cached_data(
        source=policy_model.BUREAU_OF_ECONOMIC_ANALYSIS,
        dataset="series",
        entity=",".join(PERSONAL_CONSUMPTION_PRICES),
        fetch=lambda: _read_series(URL, PERSONAL_CONSUMPTION_PRICES, "M"),
        description=description,
    )


# Every quarterly series of the National Income and Product Accounts, in the layout of the
# monthly file: A051RC,2026Q3,"4,915,491".
QUARTERLY_URL = "https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt"

# Corporate profits with inventory valuation and capital consumption adjustments (NIPA table
# 1.12, line 13), profits before tax without them (table 1.12, line 43), profits after tax with
# them (table 1.12, line 15) and gross domestic income (table 1.10, line 1), in millions of
# dollars at a seasonally adjusted annual rate.
CORPORATE_PROFITS = {
    "A051RC": "Corporate Profits",
    "A053RC": "Profits Before Tax",
    "A551RC": "Profits After Tax",
    "A261RC": "Gross Domestic Income",
}


def get_corporate_profits() -> pd.DataFrame:
    """
    Retrieves the quarterly US corporate profits with inventory valuation and capital consumption adjustments, the
    profits before tax without them, the profits after tax with them and the gross domestic income, in billions of
    dollars at a seasonally adjusted annual rate, from the U.S. Bureau of Economic Analysis, from 1947.

    Returns:
        pd.DataFrame: A "Corporate Profits", "Profits Before Tax", "Profits After Tax" and "Gross Domestic Income"
        column, indexed by quarter.
    """
    description = "corporate profits"

    return collect_cached_data(
        source=policy_model.BUREAU_OF_ECONOMIC_ANALYSIS,
        dataset="series",
        entity=",".join(CORPORATE_PROFITS),
        fetch=lambda: _read_series(QUARTERLY_URL, CORPORATE_PROFITS, "Q") / 1000,
        description=description,
    )
