"""Aswath Damodaran Implied Equity Risk Premium Model"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data
from financetoolkit.utilities.excel_model import read_excel
from financetoolkit.utilities.requests_model import get_request

# Aswath Damodaran (NYU Stern) publishes the equity risk premium the level of the S&P 500
# implies at the start of every month since September 2008 and at the end of every year since
# 1960, free to use with a citation (https://pages.stern.nyu.edu/~adamodar/New_Home_Page/data.html).
MONTHLY_URL = "https://pages.stern.nyu.edu/~adamodar/pc/implprem/ERPbymonth.xlsx"
YEARLY_URL = "https://pages.stern.nyu.edu/~adamodar/pc/datasets/histimpl.xls"

# The columns of each file the Finance Toolkit keeps, by their header, with its names.
MONTHLY_COLUMNS = {
    "S&P 500": "S&P 500",
    "T.Bond Rate": "Treasury Bond Rate",
    "CF (Trailing 12 month)": "Cash Flow",
    "Expected growth rate": "Expected Growth Rate",
    "ERP (T12m)": "Implied Equity Risk Premium",
    "ERP (T12 m with sustainable payout)": "Implied Equity Risk Premium (Sustainable Payout)",
    "ERP (Normalized)": "Implied Equity Risk Premium (Normalized Cash Flow)",
    "ERP (Smoothed)": "Implied Equity Risk Premium (Smoothed)",
    "Expected Return": "Expected Return",
}
YEARLY_COLUMNS = {
    "S&P 500": "S&P 500",
    "T.Bond Rate": "Treasury Bond Rate",
    "Dividends + Buybacks": "Cash Flow",
    "Analyst Growth Estimate": "Expected Growth Rate",
    "Implied ERP (FCFE)": "Implied Equity Risk Premium",
    "Implied Premium (FCFE with sustainable Payout)": "Implied Equity Risk Premium (Sustainable Payout)",
    "Implied Premium (DDM)": "Implied Equity Risk Premium (Dividends)",
}


def to_number(value: object) -> float:
    """
    A cell as a number: the workbooks hold a few values typed as text in a European format
    ("6,36%"), which are read as the decimal they show (0.0636).
    """
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        try:
            return float(text.rstrip("%")) / (100 if text.endswith("%") else 1)
        except ValueError:
            return float("nan")

    return pd.to_numeric(value, errors="coerce")


def parse_implied_premium_sheet(
    sheet: pd.DataFrame, first_header: str, columns: dict[str, str]
) -> pd.DataFrame:
    """
    Reads one of Damodaran's implied equity risk premium worksheets: the table below the row
    whose first cell is `first_header`, with a date or year in its first column.

    Args:
        sheet (pd.DataFrame): The worksheet, read without a header.
        first_header (str): The header of the first column ("Start of month" or "Year").
        columns (dict[str, str]): The headers to keep and their names.

    Returns:
        pd.DataFrame: One row per date with the kept columns as decimals and levels.

    Raises:
        ValueError: When the header row or one of the columns is missing.
    """
    matches = sheet.index[sheet[0].astype(str).str.strip() == first_header]
    if matches.empty:
        raise ValueError(
            f"The implied equity risk premium file has no '{first_header}' header, which means "
            "its layout changed."
        )
    header = sheet.loc[matches[0]].astype(str).str.strip()
    positions = {name: header[header == name].index for name in columns}
    if missing := [name for name, found in positions.items() if found.empty]:
        raise ValueError(
            f"The implied equity risk premium file has no {', '.join(missing)} column, which means "
            "its layout changed."
        )

    rows = sheet.loc[matches[0] + 1 :]
    data = pd.DataFrame(
        {
            columns[name]: rows[found[0]].map(to_number)
            for name, found in positions.items()
        }
    )
    data.index = rows[0]

    return data[pd.notna(data.index)].dropna(how="all")


def get_implied_equity_risk_premium(period: str = "monthly") -> pd.DataFrame:
    """
    Retrieves Aswath Damodaran's implied equity risk premium of the S&P 500: the premium over
    the 10-year Treasury bond rate at which the expected cash flows to its shareholders
    (dividends and buybacks) are worth the index level.

    Args:
        period (str, optional): "monthly" (the start of every month since September 2008) or
            "yearly" (the end of every year since 1960). Defaults to "monthly".

    Returns:
        pd.DataFrame: The S&P 500, the Treasury Bond Rate, the Cash Flow (the trailing twelve
        months' dividends and buybacks in index points), the Expected Growth Rate, the Implied
        Equity Risk Premium and its variants, as decimals, indexed by month or year.

    Raises:
        ValueError: When the file's layout changed.
    """
    monthly = period == "monthly"
    description = "Damodaran implied equity risk premium"

    def fetch() -> pd.DataFrame:
        sheet = read_excel(
            get_request(MONTHLY_URL if monthly else YEARLY_URL, timeout=60).content,
            description,
            sheet_name=0,
            header=None,
        )
        data = parse_implied_premium_sheet(
            sheet,
            "Start of month" if monthly else "Year",
            MONTHLY_COLUMNS if monthly else YEARLY_COLUMNS,
        )
        data.index = (
            pd.PeriodIndex(pd.to_datetime(data.index), freq="M")
            if monthly
            else pd.PeriodIndex(data.index.astype(int).astype(str), freq="Y")
        )
        data.index.name = None

        return data.astype(float)

    return collect_cached_data(
        source=policy_model.DAMODARAN,
        dataset="implied_equity_risk_premium",
        entity=period,
        fetch=fetch,
        description=description,
    )
