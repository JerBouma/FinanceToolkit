"""Aswath Damodaran Equity Risk Premium Model"""

__docformat__ = "google"

import pandas as pd

from financetoolkit import fmp_model
from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data
from financetoolkit.utilities.excel_model import read_excel
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.requests_model import get_request

logger = get_logger()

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

# The equity risk premium of every country he rates, updated every January, which is also the
# table FinancialModelingPrep passes on, with the names it gives three countries.
COUNTRY_URL = "https://pages.stern.nyu.edu/~adamodar/pc/datasets/ctryprem.xlsx"
COUNTRY_SHEET = "ERPs by country"
COUNTRY_COLUMNS = {
    "Country": "Country",
    "Africa": "Continent",
    "Country Risk Premium": "Country Risk Premium",
    "Total Equity Risk Premium": "Total Equity Risk Premium",
}
COUNTRY_NAMES = {
    "Côte d'Ivoire": "Ivory Coast",
    "Guernsey (States of)": "Guernsey",
    "Macao": "Macau",
}


def parse_country_premium_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Reads the worksheet with the equity risk premium of every country with a sovereign rating.

    Args:
        sheet (pd.DataFrame): The worksheet, read without a header.

    Returns:
        pd.DataFrame: The Continent, Country Risk Premium and Total Equity Risk Premium (as decimals) per country.

    Raises:
        ValueError: When the layout of the worksheet changed.
    """
    headers = sheet.index[sheet[0].astype(str).str.strip() == "Country"]
    names = (
        sheet.loc[headers[0]].astype(str).str.strip().tolist() if len(headers) else []
    )

    # The header above the regions holds the name of the first of them.
    if missing := [column for column in COUNTRY_COLUMNS if column not in names]:
        raise ValueError(
            f"The Damodaran country equity risk premiums have no {', '.join(missing)} column, "
            "which means the layout changed."
        )

    table = sheet.loc[
        headers[0] + 1 :, [names.index(column) for column in COUNTRY_COLUMNS]
    ].set_axis(list(COUNTRY_COLUMNS.values()), axis=1)
    # The countries without a sovereign rating come below in a table of their own, under a title.
    untitled = table["Continent"].isna()
    if untitled.any():
        table = table.loc[: untitled.idxmax()].iloc[:-1]

    table["Country"] = table["Country"].str.strip().replace(COUNTRY_NAMES)
    premiums = ["Country Risk Premium", "Total Equity Risk Premium"]
    table[premiums] = table[premiums].apply(pd.to_numeric, errors="coerce")

    return table.dropna(subset=premiums).set_index("Country").sort_index()


def get_market_risk_premium(
    api_key: str | None = None, overwrite: bool = False
) -> pd.DataFrame:
    """
    Retrieves the equity risk premium of every country from Aswath Damodaran, or the copy FinancialModelingPrep
    passes on when his website cannot be reached and there is an API key.

    Args:
        api_key (str | None, optional): The API key of FinancialModelingPrep. Defaults to None.
        overwrite (bool, optional): Whether to retrieve the table again when it is cached. Defaults to False.

    Returns:
        pd.DataFrame: The Continent, Country Risk Premium and Total Equity Risk Premium per country, as decimals
        (0.0446 for 4.46%), or an empty DataFrame (logged) when neither source answers.
    """
    description = "Damodaran country equity risk premiums"

    def fetch() -> pd.DataFrame:
        return parse_country_premium_sheet(
            read_excel(
                get_request(COUNTRY_URL, timeout=60).content,
                description,
                sheet_name=COUNTRY_SHEET,
                header=None,
            )
        )

    try:
        premiums = collect_cached_data(
            source=policy_model.DAMODARAN,
            dataset="country_risk_premiums",
            entity="countries",
            fetch=fetch,
            description=description,
            fallback="the copy of FinancialModelingPrep is used" if api_key else None,
            overwrite=overwrite,
        )
    except ValueError as error:
        logger.warning("%s", error)
        premiums = pd.DataFrame()

    if premiums.empty and api_key:
        # Empty, with the reason logged, when FinancialModelingPrep does not answer either.
        return collect_cached_data(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset="market_risk_premium",
            entity=policy_model.MARKET_RISK_PREMIUM_ENTITY,
            fetch=lambda: fmp_model.get_market_risk_premium(api_key=api_key),
            description="market risk premium",
            expect_empty=True,
            overwrite=overwrite,
        )

    return premiums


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
