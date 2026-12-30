"""Aswath Damodaran Synthetic Rating Model and Industry Datasets"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.currencies_model import write_share_class
from financetoolkit.economics.helpers import collect_cached_data
from financetoolkit.utilities.error_model import check_option
from financetoolkit.utilities.excel_model import read_excel
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.requests_model import get_request

logger = get_logger()

# Aswath Damodaran's synthetic rating workbook (NYU Stern), which maps a company's interest
# coverage ratio to a bond rating and the default spread of that rating. He updates the
# spreads every January.
RATINGS_URL = "https://pages.stern.nyu.edu/~adamodar/pc/ratings.xls"

# The title above each table, the column the table starts in, and the firm type it covers.
TABLES = {
    "For large non-financial service firms": (0, "Large"),
    "For smaller and riskier firms": (0, "Small"),
    "For financial service firms": (5, "Financial"),
}

# Each table starts three rows below its title and has one row per rating.
ROWS_BELOW_TITLE = 3
RATINGS_PER_TABLE = 15


def get_synthetic_rating_table() -> pd.DataFrame:
    """
    Retrieves Aswath Damodaran's synthetic rating tables.

    Per firm type (large non-financial, smaller and riskier, financial service firms), the
    interest coverage range of every bond rating and the default spread of that rating.

    Returns:
        pd.DataFrame: One row per firm type and rating with the Lower and Upper bound of the
        interest coverage ratio, the Rating (Moody's/S&P notation) and the Default Spread as
        a decimal.

    Raises:
        ValueError: When the workbook's layout changed.
    """
    description = "Damodaran synthetic rating table"

    def fetch() -> pd.DataFrame:
        sheet = read_excel(
            get_request(RATINGS_URL, timeout=60).content,
            description,
            sheet_name=0,
            header=None,
        )
        tables = []

        for title, (column, firm_type) in TABLES.items():
            matches = sheet.index[
                sheet[column].astype(str).str.strip().str.startswith(title)
            ]
            if matches.empty:
                raise ValueError(
                    f"The {description} has no '{title}' table, which means its layout changed."
                )
            start = matches[0] + ROWS_BELOW_TITLE
            rows = sheet.iloc[
                start : start + RATINGS_PER_TABLE, column : column + 4
            ].copy()
            rows.columns = ["Lower", "Upper", "Rating", "Default Spread"]
            rows[["Lower", "Upper", "Default Spread"]] = rows[
                ["Lower", "Upper", "Default Spread"]
            ].apply(pd.to_numeric, errors="coerce")
            rows = rows.dropna(subset=["Lower", "Upper", "Default Spread"])
            if len(rows) != RATINGS_PER_TABLE:
                raise ValueError(
                    f"The '{title}' table of the {description} does not have "
                    f"{RATINGS_PER_TABLE} ratings, which means its layout changed."
                )
            rows.insert(0, "Firm Type", firm_type)
            tables.append(rows)

        return pd.concat(tables).reset_index(drop=True)

    return collect_cached_data(
        source=policy_model.DAMODARAN,
        dataset="synthetic_ratings",
        entity="ratings",
        fetch=fetch,
        description=description,
    )


# Aswath Damodaran's industry datasets (NYU Stern), updated every January from the
# previous year's figures. The US file and the regional files of a dataset share one layout.
INDUSTRY_URL = "https://pages.stern.nyu.edu/~adamodar/pc/datasets/{file}.xls"

# Each dataset's file name for US companies and the prefix of its regional files.
INDUSTRY_DATASETS = {
    "betas": ("betas", "beta"),
    "total_betas": ("totalbeta", "totalbeta"),
    "cost_of_capital": ("wacc", "wacc"),
    "margins": ("margin", "margin"),
    "price_to_earnings": ("pedata", "pe"),
    "price_to_book": ("pbvdata", "pbv"),
    "price_to_sales": ("psdata", "ps"),
    "enterprise_value_multiples": ("vebitda", "vebitda"),
}

# Each region and the suffix of its file; the US files have none.
INDUSTRY_REGIONS = {
    "United States": "",
    "Europe": "Europe",
    "Japan": "Japan",
    "Australia, New Zealand and Canada": "Rest",
    "Emerging Markets": "emerg",
    "China": "China",
    "India": "India",
    "Global": "Global",
}


def get_industry_file_name(dataset: str, region: str) -> str:
    """
    Returns the file name of one of Aswath Damodaran's industry datasets for a region.

    Args:
        dataset (str): The dataset, one of the keys of INDUSTRY_DATASETS.
        region (str): The region, one of the keys of INDUSTRY_REGIONS.

    Returns:
        str: The file name without its extension, e.g. "waccEurope".

    Raises:
        ValueError: When the dataset or region is not available.
    """
    check_option("dataset", dataset, INDUSTRY_DATASETS)
    check_option("region", region, INDUSTRY_REGIONS)

    us_file, regional_prefix = INDUSTRY_DATASETS[dataset]
    suffix = INDUSTRY_REGIONS[region]

    return regional_prefix + suffix if suffix else us_file


def parse_industry_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Reads the "Industry Averages" worksheet of one of Aswath Damodaran's industry datasets.

    The worksheet opens with a block of notes, followed by a header row that starts with
    "Industry Name" and one row per industry, ending with the market totals. Columns
    that share a name (such as EV/EBITDA for firms with a positive EBITDA and for all
    firms) are told apart by the group label above them. The yearly history columns at
    the end of the beta files are left out: their label differs per region (unlevered
    beta corrected for cash in the US file, levered beta elsewhere), so they cannot be
    named reliably.

    Args:
        sheet (pd.DataFrame): The worksheet, read without a header.

    Returns:
        pd.DataFrame: One row per industry (and the market totals), indexed by Industry,
        with Damodaran's figures as he reports them: rates, margins and returns as
        decimals, betas and multiples as numbers.

    Raises:
        ValueError: When the worksheet has no "Industry Name" header row, which means its
            layout changed.
    """
    first_column = sheet[0].astype(str).str.strip()
    header_rows = sheet.index[first_column == "Industry Name"]
    if header_rows.empty:
        raise ValueError(
            "The Damodaran industry dataset has no 'Industry Name' header row, "
            "which means its layout changed."
        )
    header_row = header_rows[0]
    position = sheet.index.get_loc(header_row)

    names = [" ".join(str(name).split()) for name in sheet.iloc[position]]
    groups = (
        sheet.iloc[position - 1].ffill().astype(str).tolist()
        if position > 0
        else [""] * len(names)
    )

    columns = {}
    for index, name in enumerate(names[1:], start=1):
        if name == "nan":
            continue
        # A year such as 2023 or 2023.0 heads a column of the yearly beta history, which
        # ends with its average, e.g. "Average (2022-2026)".
        if name.replace(".0", "").isdigit() or (
            name.startswith("Average")
            and any(character.isdigit() for character in name)
        ):
            continue
        # The files write "Number of firms" and "Number of Firms".
        columns[index] = (
            "Number of Firms" if name.lower() == "number of firms" else name
        )

    duplicated = {
        name for name in columns.values() if list(columns.values()).count(name) > 1
    }
    for index, name in columns.items():
        if name in duplicated:
            columns[index] = f"{name} ({' '.join(groups[index].split())})"

    data = sheet.iloc[position + 1 :, [0, *columns]].copy()
    data.columns = ["Industry", *columns.values()]
    data["Industry"] = data["Industry"].astype(str).str.strip()
    data = data[~data["Industry"].isin(["", "nan"])]
    # The European files call the market total "Grand Total", the others "Total Market".
    data["Industry"] = data["Industry"].replace("Grand Total", "Total Market")

    data = data.set_index("Industry")
    data = data.apply(pd.to_numeric, errors="coerce")

    return data.dropna(how="all")


def get_industry_statistics(dataset: str, region: str) -> pd.DataFrame:
    """
    Retrieves one of Aswath Damodaran's industry datasets for a region.

    Args:
        dataset (str): The dataset, one of the keys of INDUSTRY_DATASETS.
        region (str): The region, one of the keys of INDUSTRY_REGIONS.

    Returns:
        pd.DataFrame: One row per industry (and the market totals), indexed by Industry, or
            an empty DataFrame (logged) when the source cannot be reached or answers with
            something other than the workbook, such as an error page.

    Raises:
        ValueError: When the dataset or region is not available, or the workbook's layout
            changed.
    """
    file_name = get_industry_file_name(dataset, region)
    description = f"Damodaran {dataset.replace('_', ' ')} dataset for {region}"

    unreadable: list[str] = []

    def fetch() -> pd.DataFrame:
        content = get_request(INDUSTRY_URL.format(file=file_name), timeout=60).content

        try:
            sheet = read_excel(
                content, description, sheet_name="Industry Averages", header=None
            )
        except ValueError as error:
            # An error page instead of the workbook: the source was reached but sent no
            # data, reported here rather than raised, as there is nothing to calculate.
            unreadable.append(str(error))
            return pd.DataFrame()

        return parse_industry_sheet(sheet)

    statistics = collect_cached_data(
        source=policy_model.DAMODARAN,
        dataset="industry_statistics",
        entity=file_name,
        fetch=fetch,
        description=description,
        expect_empty=True,
    )

    if unreadable:
        logger.error("%s No data is returned for it.", unreadable[0])

    return statistics


# Damodaran keeps the datasets of earlier years on his Archived Data page
# (https://pages.stern.nyu.edu/~adamodar/New_Home_Page/dataarchived.html), named by the year of
# the data: betas24.xls holds the US industry betas he published on 5 January 2025 from the
# returns up to 2024, betaEurope24.xls those of Europe. The same terms apply as to his current data.
ARCHIVE_URL = "https://pages.stern.nyu.edu/~adamodar/pc/archives/{file}.xls"
UNLEVERED_BETA_COLUMN = "Unlevered beta corrected for cash"

# The first year of data each region's archive holds: the US file of 1998 has no unlevered
# beta corrected for cash yet, and the regional files start with the data of 2011.
FIRST_ARCHIVED_BETAS = {"United States": 1999}
FIRST_ARCHIVED_REGIONAL_BETAS = 2011


def parse_industry_betas(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Reads the unlevered beta corrected for cash of every industry, and the year the file was
    published, from one of Aswath Damodaran's betas workbooks of any year.

    The layout differs between the years: the table is on a worksheet named "Sheet1" until the
    data of 2017 and on "Industry Averages" after, its header starts with "Industry Name",
    "Industry" or a misspelling of it ("Indusry Name", "Induistry Name"), and the column is
    written "Unlevered beta corrected for cash" or "Unlevered Beta corrected for cash". The files
    from the data of 2013 open with the date they were updated; the earlier ones have no date.

    Args:
        sheets (dict[str, pd.DataFrame]): The worksheets of the workbook, read without a header.

    Returns:
        pd.DataFrame: The "Unlevered beta corrected for cash" and the "Year Published" (NaN when
        the file has no date) per industry, indexed by Industry, or an empty DataFrame when no
        worksheet has the column.
    """
    for sheet in sheets.values():
        if sheet.empty:
            continue

        labels = sheet.map(lambda value: " ".join(str(value).split()).lower())
        header_rows = labels.index[
            labels[0].str.startswith("ind")
            & labels.eq(UNLEVERED_BETA_COLUMN.lower()).any(axis=1)
        ]
        if header_rows.empty:
            continue

        position = sheet.index.get_loc(header_rows[0])
        column = labels.columns[
            labels.iloc[position].eq(UNLEVERED_BETA_COLUMN.lower()).to_numpy()
        ][0]

        published = np.nan
        for row in range(position):
            if labels.iloc[row, 0] == "date updated:":
                published = float(pd.Timestamp(sheet.iloc[row, 1]).year)

        betas = pd.DataFrame(
            {
                UNLEVERED_BETA_COLUMN: pd.to_numeric(
                    sheet.iloc[position + 1 :, column], errors="coerce"
                ).to_numpy(),
                "Year Published": published,
            },
            index=sheet.iloc[position + 1 :, 0].astype(str).str.strip(),
        )
        betas.index.name = "Industry"

        return betas[
            ~betas.index.isin(["", "nan"]) & betas[UNLEVERED_BETA_COLUMN].notna()
        ]

    return pd.DataFrame()


def get_industry_betas(
    region: str, year: int | None = None, failures: dict[str, str] | None = None
) -> pd.DataFrame:
    """
    Retrieves Aswath Damodaran's unlevered beta corrected for cash of every industry in a
    region, as he published it in January of a year.

    He publishes the betas every January from the returns up to the year before, and archives
    the file of each year under the year of its data: the betas published in January 2025 are
    the archive file of 2024 (betas24.xls for the United States).

    Args:
        region (str): The region, one of the keys of INDUSTRY_REGIONS.
        year (int | None, optional): The year the betas were published in. Defaults to None,
            which retrieves the current file.
        failures (dict[str, str] | None, optional): Where an archive file that could not be
            retrieved is recorded, as the reason per file name, so a caller asking for many
            years reports them in one line. Defaults to None, which logs the failure.

    Returns:
        pd.DataFrame: The "Unlevered beta corrected for cash" and the "Year Published" per
        industry, indexed by Industry, or an empty DataFrame when the year has no archive file
        or it could not be retrieved.

    Raises:
        ValueError: When the region is not available.
    """
    file_name = get_industry_file_name("betas", region)

    if year is not None:
        first_year = FIRST_ARCHIVED_BETAS.get(region, FIRST_ARCHIVED_REGIONAL_BETAS)
        if year - 1 < first_year:
            return pd.DataFrame()
        file_name = f"{file_name}{(year - 1) % 100:02d}"

    url = (ARCHIVE_URL if year is not None else INDUSTRY_URL).format(file=file_name)
    description = f"Damodaran industry betas of {file_name}.xls"

    betas = collect_cached_data(
        source=policy_model.DAMODARAN,
        dataset="industry_beta_archive" if year is not None else "industry_betas",
        entity=file_name,
        fetch=lambda: parse_industry_betas(
            read_excel(
                get_request(url, timeout=60).content,
                description,
                sheet_name=None,
                header=None,
            )
        ),
        description=description,
        expect_empty=True,
        failures=failures,
    )

    if not betas.empty and year is not None:
        # The archive files before the data of 2013 have no date, and are published in the
        # January after the year of their data like the later ones.
        betas["Year Published"] = betas["Year Published"].fillna(year)

    return betas


# Aswath Damodaran's list of the companies in his industry datasets (about 48,000, one row per
# company at its primary listing), with the industry and region he assigns each to. The
# listings are written as S&P Capital IQ exchange codes, "ENXTAM:ASML". Like the industry
# datasets it is published openly on his Current Data page:
# https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datacurrent.html
COMPANY_LIST_URL = INDUSTRY_URL.format(file="indname")
COMPANY_LIST_SHEET = "By company name"

# The regions of the company list and the region files of the industry datasets: China and
# India have files of their own within the emerging markets.
COMPANY_REGIONS = {
    "United States": "United States",
    "Developed Europe": "Europe",
    "Japan": "Japan",
    "Australia, NZ and Canada": "Australia, New Zealand and Canada",
    "Emerging Markets": "Emerging Markets",
}
EMERGING_SUB_REGIONS = {"China": "China", "India": "India"}

# The S&P Capital IQ exchange codes of the company list per Yahoo Finance (and
# FinancialModelingPrep) ticker suffix, in the order they are tried. A ticker without a
# suffix is a United States listing.
EXCHANGE_CODES = {
    "": ["NYSE", "NasdaqGS", "NasdaqGM", "NasdaqCM", "NYSEAM", "OTCPK"],
    "AS": ["ENXTAM"],
    "PA": ["ENXTPA"],
    "BR": ["ENXTBR"],
    "LS": ["ENXTLS"],
    "IR": ["ISE"],
    "DE": ["XTRA", "DB"],
    "F": ["DB", "XTRA"],
    "L": ["LSE", "AIM"],
    "SW": ["SWX"],
    "MI": ["BIT"],
    "MC": ["BME"],
    "ST": ["OM", "NGM"],
    "CO": ["CPSE"],
    "HE": ["HLSE"],
    "OL": ["OB"],
    "VI": ["WBAG"],
    "WA": ["WSE"],
    "AT": ["ATSE"],
    "IS": ["IBSE"],
    "T": ["TSE"],
    "HK": ["SEHK"],
    "SS": ["SHSE"],
    "SZ": ["SZSE"],
    "KS": ["KOSE"],
    "KQ": ["KOSDAQ"],
    "TW": ["TWSE"],
    "TWO": ["TPEX"],
    "NS": ["NSEI"],
    "BO": ["BSE"],
    "AX": ["ASX"],
    "NZ": ["NZSE"],
    "TO": ["TSX"],
    "V": ["TSXV"],
    "SA": ["BOVESPA"],
    "MX": ["BMV"],
    "JO": ["JSE"],
    "SI": ["SGX", "Catalist"],
    "KL": ["KLSE"],
    "BK": ["SET"],
    "JK": ["IDX"],
    "TA": ["TASE"],
    "SR": ["SASE"],
}

# Words that differ between how two sources write the same company name.
COMPANY_NAME_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "plc",
    "sa",
    "nv",
    "ag",
    "se",
    "ab",
    "asa",
    "as",
    "spa",
    "the",
    "holding",
    "holdings",
    "group",
}


def normalize_company_name(name: str) -> str:
    """
    Returns a company name without punctuation, case and legal-form words such as Inc., N.V.
    or plc, so that two sources' spellings of one company compare equal.

    Args:
        name (str): The company name.

    Returns:
        str: The normalized name, e.g. "asml" for "ASML Holding N.V.".
    """
    words = "".join(
        character if character.isalnum() else " "
        for character in str(name).lower().replace(".", "")
    ).split()
    return " ".join(word for word in words if word not in COMPANY_NAME_SUFFIXES)


def get_company_listing_codes(ticker: str) -> list[str]:
    """
    Returns the S&P Capital IQ listings ("ENXTAM:ASML") a Yahoo Finance or FinancialModelingPrep
    ticker can have in Damodaran's company list, in the order they are tried.

    Hong Kong codes drop their leading zeros, Korean codes carry an "A" in front, and the share
    classes that Yahoo Finance writes with a dash are written with a dot (United States) or a
    space (elsewhere).

    Args:
        ticker (str): The ticker, e.g. "ASML.AS", "0700.HK" or "BRK-B".

    Returns:
        list[str]: The candidate listings, empty for a suffix the list does not cover.
    """
    symbol, dot, suffix = write_share_class(ticker.upper()).rpartition(".")
    if not dot:
        symbol, suffix = suffix, ""
    codes = EXCHANGE_CODES.get(suffix)
    if codes is None:
        return []

    # Share classes: "BRK-B" is "BRK.B" in the United States and "NOVO-B.CO" is "NOVO B".
    symbol = symbol.replace("-", "." if suffix == "" else " ")
    if suffix == "HK":
        symbol = symbol.lstrip("0") or "0"
    if suffix in {"KS", "KQ"}:
        symbol = f"A{symbol}"

    return [f"{code}:{symbol}" for code in codes]


def parse_company_list(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Reads the "By company name" worksheet of Damodaran's company list.

    Args:
        sheet (pd.DataFrame): The worksheet, read with its header row.

    Returns:
        pd.DataFrame: One row per company, indexed by its listing ("ENXTAM:ASML"), with the
        Company Name (normalized, see normalize_company_name), Industry, Country and Region
        (a region of INDUSTRY_REGIONS).

    Raises:
        ValueError: When a column the list should have is missing, which means its layout
            changed.
    """
    columns = [
        "Company Name",
        "Exchange:Ticker",
        "Industry Group",
        "Country",
        "Broad Group",
        "Sub Group",
    ]
    missing = [column for column in columns if column not in sheet.columns]
    if missing:
        raise ValueError(
            f"The Damodaran company list has no {', '.join(missing)} column, which means its layout changed."
        )

    companies = (
        sheet[columns].dropna(subset=["Exchange:Ticker", "Industry Group"]).copy()
    )
    companies["Exchange:Ticker"] = companies["Exchange:Ticker"].astype(str).str.strip()
    # The names end with the listing in brackets, "ASML Holding N.V. (ENXTAM:ASML)".
    companies["Company Name"] = (
        companies["Company Name"]
        .astype(str)
        .str.replace(r"\s*\([^()]*\)\s*$", "", regex=True)
        .map(normalize_company_name)
    )
    companies["Region"] = (
        companies["Sub Group"]
        .map(EMERGING_SUB_REGIONS)
        .where(companies["Broad Group"] == "Emerging Markets")
        .fillna(companies["Broad Group"].map(COMPANY_REGIONS))
    )
    companies = companies.rename(columns={"Industry Group": "Industry"})

    return companies.drop_duplicates("Exchange:Ticker").set_index("Exchange:Ticker")[
        ["Company Name", "Industry", "Country", "Region"]
    ]


def get_company_industries() -> pd.DataFrame:
    """
    Retrieves Aswath Damodaran's list of companies with the industry and region he assigns
    each to, the companies behind his industry datasets.

    Returns:
        pd.DataFrame: One row per company, see parse_company_list, or an empty DataFrame
            (logged) when the source cannot be reached or answers with something other than
            the workbook.

    Raises:
        ValueError: When the workbook's layout changed.
    """
    description = "Damodaran company list"
    unreadable: list[str] = []

    def fetch() -> pd.DataFrame:
        content = get_request(COMPANY_LIST_URL, timeout=120).content

        try:
            sheet = read_excel(content, description, sheet_name=COMPANY_LIST_SHEET)
        except ValueError as error:
            unreadable.append(str(error))
            return pd.DataFrame()

        return parse_company_list(sheet)

    companies = collect_cached_data(
        source=policy_model.DAMODARAN,
        dataset="company_industries",
        entity="indname",
        fetch=fetch,
        description=description,
        expect_empty=True,
    )

    if unreadable:
        logger.error("%s No data is returned for it.", unreadable[0])

    return companies


def find_company(
    ticker: str, company_name: str | None, companies: pd.DataFrame
) -> pd.Series | None:
    """
    Finds a company in Damodaran's company list: by its listing first, and where the ticker is
    not the listing the list holds (a second share class or a listing on another exchange)
    by its name, when exactly one company has that name.

    Args:
        ticker (str): The Yahoo Finance or FinancialModelingPrep ticker.
        company_name (str | None): The company's name, or None to match on the listing only.
        companies (pd.DataFrame): The company list, see get_company_industries.

    Returns:
        pd.Series | None: The company's row (Company Name, Industry, Country, Region), or None
            when it is not found.
    """
    for listing in get_company_listing_codes(ticker):
        if listing in companies.index:
            return companies.loc[listing]

    if company_name:
        name = normalize_company_name(company_name)
        matches = companies[companies["Company Name"] == name]
        if name and len(matches) == 1:
            return matches.iloc[0]

    return None
