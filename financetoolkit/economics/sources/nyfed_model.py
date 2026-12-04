"""Federal Reserve Bank of New York Model"""

__docformat__ = "google"

import io

import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.excel_model import read_excel
from financetoolkit.utilities.requests_model import get_request
from financetoolkit.utilities.sources_model import record_source

# The Treasury term premia of Adrian, Crump and Moench (2013), which the New York Fed
# updates daily from 1961 in one workbook with a daily and a month-end worksheet.
TERM_PREMIUM_URL = "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
TERM_PREMIUM_SHEET = "ACM Daily"

# Per maturity of 1 to 10 years, the workbook holds the fitted yield (ACMY), the term
# premium (ACMTP) and the risk-neutral yield (ACMRNY): the yield if investors were
# indifferent to risk, i.e. the average expected short rate over the maturity.
TERM_PREMIUM_COMPONENTS = {
    "ACMTP": "Term Premium",
    "ACMRNY": "Expected Short Rate",
    "ACMY": "Fitted Yield",
}
TERM_PREMIUM_MATURITIES = range(1, 11)

# The Global Supply Chain Pressure Index, which the New York Fed updates monthly from
# 1998 in a workbook with a single monthly worksheet.
SUPPLY_CHAIN_PRESSURE_URL = "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
SUPPLY_CHAIN_PRESSURE_SHEET = "GSCPI Monthly Data"


def get_term_premium() -> pd.DataFrame:
    """
    Retrieve the daily Treasury term premia of the Adrian, Crump and Moench (2013) model: the extra yield investors
    demand for holding longer-dated Treasuries.

    Per maturity of 1 to 10 years from 1961 it gives the term premium, the expected short rate (the risk-neutral
    yield) and the fitted zero-coupon yield, which is their sum.

    Returns:
        pd.DataFrame: The components as decimals (continuously compounded), indexed by day
        with a column per component and maturity ("1Y" to "10Y").

    Raises:
        ValueError: When the workbook misses one of the expected columns.
    """
    description = "ACM term premium"

    def fetch() -> pd.DataFrame:
        response = get_request(TERM_PREMIUM_URL, timeout=120)
        data = read_excel(
            io.BytesIO(response.content), description, sheet_name=TERM_PREMIUM_SHEET
        )

        columns = {
            f"{code}{maturity:02d}": (component, f"{maturity}Y")
            for code, component in TERM_PREMIUM_COMPONENTS.items()
            for maturity in TERM_PREMIUM_MATURITIES
        }
        require_columns(data, {"DATE", *columns}, description)

        term_premium = data[list(columns)].apply(pd.to_numeric, errors="coerce")
        term_premium.columns = pd.MultiIndex.from_tuples(list(columns.values()))
        term_premium.index = pd.PeriodIndex(
            pd.to_datetime(data["DATE"], format="%d-%b-%Y"), freq="D"
        )
        term_premium.index.name = None

        # The workbook is in percent, while rates are decimals.
        return (term_premium / 100).dropna(how="all").sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE,
        dataset="series",
        entity="acm_term_premium",
        fetch=fetch,
        description=description,
    )


def get_supply_chain_pressure_index() -> pd.DataFrame:
    """
    Retrieve the monthly Global Supply Chain Pressure Index (GSCPI) from 1998: the pressure on global supply chains in
    standard deviations from its average.

    It combines shipping costs (the Baltic Dry Index, the Harpex index and air freight rates) with the delivery times,
    backlogs and purchased stocks of the manufacturing surveys of the largest economies.

    Returns:
        pd.DataFrame: The index in standard deviations, indexed by month with a single
        "World" column.

    Raises:
        ValueError: When the workbook misses one of the expected columns.
    """
    description = "Global Supply Chain Pressure Index"

    def fetch() -> pd.DataFrame:
        response = get_request(SUPPLY_CHAIN_PRESSURE_URL, timeout=60)
        data = read_excel(
            io.BytesIO(response.content),
            description,
            sheet_name=SUPPLY_CHAIN_PRESSURE_SHEET,
        )
        require_columns(data, {"Date", "GSCPI"}, description)

        # Empty rows sit between the header and the first month.
        data = data.dropna(subset=["Date", "GSCPI"])
        index = pd.PeriodIndex(pd.to_datetime(data["Date"], format="mixed"), freq="M")
        index.name = None

        return pd.DataFrame(
            {"World": pd.to_numeric(data["GSCPI"], errors="coerce").to_numpy()},
            index=index,
        ).sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE,
        dataset="series",
        entity="gscpi",
        fetch=fetch,
        description=description,
    )


# The natural rate of interest (r-star) of Laubach and Williams (2003) for the United States
# and of Holston, Laubach and Williams (2017, 2023) for the United States, Canada and the
# euro area, which the New York Fed re-estimates every quarter in one workbook per model.
# The New York Fed asks to cite them as "Federal Reserve Bank of New York, Measuring the
# Natural Rate of Interest, https://www.newyorkfed.org/research/policy/rstar".
NATURAL_RATE_URLS = {
    "holston_laubach_williams": "https://www.newyorkfed.org/medialibrary/media/research/economists/williams/data/Holston_Laubach_Williams_current_estimates.xlsx",
    "laubach_williams": "https://www.newyorkfed.org/medialibrary/media/research/economists/williams/data/Laubach_Williams_current_estimates.xlsx",
}
NATURAL_RATE_SHEETS = {
    "holston_laubach_williams": "HLW Estimates",
    "laubach_williams": "data",
}

# The estimates of each workbook, named by the label of their group of columns (the HLW
# workbook) or of their column (the LW workbook, which has one country).
NATURAL_RATE_COUNTRIES = {"US": "United States"}
NATURAL_RATE_COMPONENTS = {
    "Natural Rate": ("Natural Rate (r*)", "rstar"),
    "Trend Growth": ("Trend Growth (g), Annualized", "g"),
    "Other Determinants": ("Other Determinants (z)", "z"),
    "Output Gap": ("Output Gap", "Output gap"),
}


def _parse_holston_laubach_williams(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Reads the HLW worksheet: a row of component groups above a row of countries, with a
    column per component and country.

    Args:
        sheet (pd.DataFrame): The worksheet read without a header.

    Returns:
        pd.DataFrame: The estimates in percent, indexed by quarter with a (Country,
        Component) column each.
    """
    header = sheet.index[sheet.iloc[:, 0].astype(str).str.strip().eq("Date")][0]
    groups = sheet.iloc[header - 1].ffill()
    countries = sheet.iloc[header]
    labels = {label: name for name, (label, _) in NATURAL_RATE_COMPONENTS.items()}

    columns = {
        position: (
            NATURAL_RATE_COUNTRIES.get(
                str(countries.iloc[position]).strip(),
                str(countries.iloc[position]).strip(),
            ),
            labels[str(groups.iloc[position]).strip()],
        )
        for position in range(1, sheet.shape[1])
        if str(groups.iloc[position]).strip() in labels
        and pd.notna(countries.iloc[position])
    }

    rows = sheet.iloc[header + 1 :]
    estimates = rows.iloc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    estimates.columns = pd.MultiIndex.from_tuples(list(columns.values()))
    estimates.index = pd.to_datetime(rows.iloc[:, 0], errors="coerce")

    # By country, with the components in the order of the LW workbook.
    return estimates[
        [
            (country, component)
            for country in dict.fromkeys(country for country, _ in columns.values())
            for component in NATURAL_RATE_COMPONENTS
            if (country, component) in estimates.columns
        ]
    ]


def _parse_laubach_williams(sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Reads the LW worksheet: a row of estimate names, with the one-sided estimates of the
    United States first and the two-sided (smoothed) estimates after them.

    Args:
        sheet (pd.DataFrame): The worksheet read without a header.

    Returns:
        pd.DataFrame: The one-sided estimates in percent, indexed by quarter with a
        (Country, Component) column each.
    """
    header = sheet.index[sheet.iloc[:, 0].astype(str).str.strip().eq("Date")][0]
    names = sheet.iloc[header].astype(str).str.strip().tolist()
    rows = sheet.iloc[header + 1 :]

    estimates = pd.DataFrame(
        {
            ("United States", component): pd.to_numeric(
                rows.iloc[:, names.index(name)], errors="coerce"
            ).to_numpy()
            # The first column with the name holds the one-sided estimate.
            for component, (_, name) in NATURAL_RATE_COMPONENTS.items()
        },
        index=pd.to_datetime(rows.iloc[:, 0], errors="coerce"),
    )

    return estimates


def get_natural_rate_of_interest(
    model: str = "holston_laubach_williams",
) -> pd.DataFrame:
    """
    Retrieve the New York Fed's quarterly estimates of the natural rate of interest (r-star) with the trend growth,
    other determinants and output gap the model estimates with it, from 1961.

    Args:
        model (str, optional): The model. Options are: "holston_laubach_williams" (the United States, Canada and the
            euro area), "laubach_williams" (the United States). Defaults to "holston_laubach_williams".

    Returns:
        pd.DataFrame: The one-sided estimates as decimals, indexed by quarter with a
        (Country, Component) column each.

    Raises:
        ValueError: When the workbook has no row of dates or misses an estimate.
    """
    description = f"{model.replace('_', '-').title()} natural rate of interest"

    def fetch() -> pd.DataFrame:
        response = get_request(NATURAL_RATE_URLS[model], timeout=120)
        sheet = read_excel(
            io.BytesIO(response.content),
            description,
            sheet_name=NATURAL_RATE_SHEETS[model],
            header=None,
        )

        try:
            estimates = (
                _parse_holston_laubach_williams(sheet)
                if model == "holston_laubach_williams"
                else _parse_laubach_williams(sheet)
            )
        except (IndexError, KeyError, ValueError) as error:
            raise ValueError(
                f"The workbook of the {description} misses its dates or one of its estimates "
                f"({error}), which means its layout changed."
            ) from error

        estimates = estimates[estimates.index.notna()]
        estimates.index = pd.PeriodIndex(estimates.index, freq="Q")
        estimates.index.name = None
        estimates.columns.names = ["Country", "Component"]

        # The workbooks are in percent, while rates are decimals.
        return (estimates / 100).dropna(how="all").sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE,
        dataset="natural_rate",
        entity=model,
        fetch=fetch,
        description=description,
    )


# The New York Fed's monthly Survey of Consumer Expectations from June 2013, one workbook
# with a worksheet per subject. Its licence (in the workbook and on
# https://www.newyorkfed.org/microeconomics/sce) grants a worldwide, royalty-free right to
# reproduce, use and distribute the published data, with this attribution and disclaimer:
# "Source: Survey of Consumer Expectations, © 2013-2026 Federal Reserve Bank of New York
# (FRBNY). The SCE data are available without charge at
# http://www.newyorkfed.org/microeconomics/sce and may be used subject to license terms
# posted there. FRBNY disclaims any responsibility for this analysis and interpretation of
# Survey of Consumer Expectations data."
CONSUMER_EXPECTATIONS_URL = "https://www.newyorkfed.org/medialibrary/interactives/sce/sce/downloads/data/frbny-sce-data.xlsx"
CONSUMER_INFLATION_SHEET = "Inflation expectations"

# The statistics of the respondents' expected inflation per horizon, by the start of their
# column label.
# The point prediction is matched before the median, whose label starts its own.
CONSUMER_INFLATION_STATISTICS = {
    "Median point prediction": "Median Point Prediction",
    "Median": "Median",
    "25th Percentile": "25th Percentile",
    "75th Percentile": "75th Percentile",
}
CONSUMER_INFLATION_ORDER = [
    "Median",
    "25th Percentile",
    "75th Percentile",
    "Median Point Prediction",
]
CONSUMER_INFLATION_HORIZONS = {"one-year": "1Y", "three-year": "3Y", "five-year": "5Y"}


def get_consumer_inflation_expectations() -> pd.DataFrame:
    """
    Retrieve the inflation US households expect one, three and five years ahead in the New York Fed's monthly Survey
    of Consumer Expectations, from June 2013 (five years ahead from January 2022).

    Returns:
        pd.DataFrame: The expected inflation as decimals, indexed by month with a
        (Statistic, Horizon) column each: the median, 25th and 75th percentile of the
        respondents' expectations and the median of their point predictions.

    Raises:
        ValueError: When the worksheet has no row of column labels or none of the expected
            columns.
    """
    description = "Survey of Consumer Expectations inflation expectations"
    record_source(policy_model.CONSUMER_EXPECTATIONS_SURVEY)

    def fetch() -> pd.DataFrame:
        response = get_request(CONSUMER_EXPECTATIONS_URL, timeout=120)
        sheet = read_excel(
            io.BytesIO(response.content),
            description,
            sheet_name=CONSUMER_INFLATION_SHEET,
            header=None,
        )

        # The column labels are on the first row that names a median.
        labels = sheet.apply(
            lambda column: column.astype(str).str.startswith("Median")
        ).any(axis=1)

        if not labels.any():
            raise ValueError(
                f"The {description} worksheet has no row of column labels, which means its layout changed."
            )

        header = labels.idxmax()
        columns = {}

        for position, cell in enumerate(sheet.loc[header]):
            label = str(cell).strip()
            statistic = next(
                (
                    name
                    for start, name in CONSUMER_INFLATION_STATISTICS.items()
                    if label.startswith(start)
                ),
                None,
            )
            horizon = next(
                (
                    name
                    for word, name in CONSUMER_INFLATION_HORIZONS.items()
                    if word in label
                ),
                None,
            )
            if statistic and horizon:
                columns[position] = (statistic, horizon)

        if not columns:
            raise ValueError(
                f"The {description} worksheet has none of the expected columns, which means its layout changed."
            )

        rows = sheet.loc[header + 1 :]
        # Months are written as 202610.
        months = pd.to_datetime(
            rows.iloc[:, 0].astype(str).str.replace(r"\.0$", "", regex=True),
            format="%Y%m",
            errors="coerce",
        )
        expectations = rows.iloc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
        expectations.columns = pd.MultiIndex.from_tuples(
            list(columns.values()), names=["Statistic", "Horizon"]
        )
        expectations = expectations[months.notna().to_numpy()]
        expectations.index = pd.PeriodIndex(months.dropna(), freq="M")
        expectations.index.name = None

        expectations = expectations[
            [
                (statistic, horizon)
                for statistic in CONSUMER_INFLATION_ORDER
                for horizon in CONSUMER_INFLATION_HORIZONS.values()
                if (statistic, horizon) in expectations.columns
            ]
        ]

        # The survey reports percentages, while rates are decimals.
        return (expectations / 100).dropna(how="all").sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE,
        dataset="consumer_expectations",
        entity="inflation",
        fetch=fetch,
        description=description,
    )
