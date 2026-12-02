"""Federal Reserve Board Model"""

__docformat__ = "google"

import io
import re

import pandas as pd
import requests

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.requests_model import get_request

# The seasonally adjusted industrial production indices and capacity utilisation rates of
# the G.17 release, the sources of FRED's INDPRO and TCU series. Every series is one row
# per year with the twelve months.
URL = "https://www.federalreserve.gov/releases/g17/Current/ipdisk/ip_sa.txt"
UTILIZATION_URL = (
    "https://www.federalreserve.gov/releases/g17/Current/ipdisk/utl_sa.txt"
)

# The total index, which is total industry in the capacity utilisation file.
TOTAL_INDEX = "B50001"

# A data row holds the series code, the year and the months: "B50001" 2026 101.926 ...
ROW_PATTERN = re.compile(rf'"{TOTAL_INDEX}"\s+(\d{{4}})\s+(.*)$')

COUNTRY = "United States"


def _read_total_index(text: str, description: str) -> pd.DataFrame:
    """
    Reads the monthly values of the total index (B50001) from a G.17 data file.

    Args:
        text (str): The file.
        description (str): What is read, used in the error message.

    Returns:
        pd.DataFrame: A single "United States" column, indexed by month.

    Raises:
        ValueError: When the file has no rows for the total index, which means its layout
            changed.
    """
    observations = {}

    # Months not published yet are absent or zero.
    for line in text.splitlines():
        # The first row of a series also carries its label in front of the code.
        match = ROW_PATTERN.search(line)
        if match is None:
            continue

        year, values = match.group(1), match.group(2).split()

        for month, value in enumerate(values[:12], start=1):
            number = pd.to_numeric(value, errors="coerce")
            if pd.notna(number) and number > 0:
                observations[pd.Period(f"{year}-{month:02d}", freq="M")] = number

    if not observations:
        raise ValueError(
            f"The G.17 file has no rows for the total {description} ({TOTAL_INDEX}), which "
            "means the Federal Reserve changed its layout."
        )

    return pd.DataFrame(
        {COUNTRY: list(observations.values())},
        index=pd.PeriodIndex(list(observations), freq="M"),
    ).sort_index()


def get_industrial_production_index() -> pd.DataFrame:
    """
    Retrieves the monthly Industrial Production Index (2017 = 100), seasonally adjusted,
    from the Federal Reserve's G.17 release, from 1919.

    Returns:
        pd.DataFrame: A single "United States" column, indexed by the first day of each
        month ("Date") as FRED dates it.

    Raises:
        ValueError: When the file has no rows for the total index, which means its layout
            changed.
    """
    description = "industrial production index"

    def fetch() -> pd.DataFrame:
        index = _read_total_index(get_request(URL, timeout=120).text, description)
        index.index = index.index.asfreq("D", how="start")
        index.index.name = "Date"

        return index

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="series",
        entity=TOTAL_INDEX,
        fetch=fetch,
        description=description,
    )


def get_capacity_utilization() -> pd.DataFrame:
    """
    Retrieve the monthly capacity utilisation of total industry from the Federal Reserve's G.17 release, from 1967:
    how much of industry's capacity is in use.

    It covers manufacturing, mining and electric and gas utilities, seasonally adjusted: the industrial production
    index as a share of the Federal Reserve's index of sustainable maximum output (capacity).

    Returns:
        pd.DataFrame: The capacity utilisation as a decimal (0.764 for 76.4%), a single
        "United States" column indexed by month.

    Raises:
        ValueError: When the file has no rows for total industry, which means its layout
            changed.
    """
    description = "capacity utilization"

    def fetch() -> pd.DataFrame:
        return _read_total_index(
            get_request(UTILIZATION_URL, timeout=120).text, description
        )

    # The Federal Reserve publishes the utilisation in percent of capacity.
    return (
        collect_cached_data(
            source=policy_model.FEDERAL_RESERVE_BOARD,
            dataset="series",
            entity=f"utilization/{TOTAL_INDEX}",
            fetch=fetch,
            description=description,
        )
        / 100
    )


# The credit spread of Gilchrist and Zakrajšek (2012) and its excess bond premium, which
# the Federal Reserve Board updates monthly from 1973.
EXCESS_BOND_PREMIUM_URL = (
    "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
)

EXCESS_BOND_PREMIUM_COLUMNS = {
    "gz_spread": "GZ Credit Spread",
    "ebp": "Excess Bond Premium",
    "est_prob": "Recession Probability",
}


def get_excess_bond_premium() -> pd.DataFrame:
    """
    Retrieve the Gilchrist-Zakrajšek credit spread and its excess bond premium: the part of US corporate bond spreads
    that expected defaults do not explain, a gauge of credit conditions.

    The credit spread is the average spread of US corporate bonds over Treasuries with the same cash flows; the
    probability of a recession over the next twelve months the premium implies comes with it, monthly from 1973.

    Returns:
        pd.DataFrame: The spread and premium as decimals and the probability as a fraction,
        indexed by month.

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    description = "excess bond premium"

    def fetch() -> pd.DataFrame:
        response = get_request(EXCESS_BOND_PREMIUM_URL, timeout=60)
        data = pd.read_csv(io.StringIO(response.text))
        require_columns(data, {"date", *EXCESS_BOND_PREMIUM_COLUMNS}, description)

        # Dates have been written both as 1/1/1973 and as 1973-01-01.
        index = pd.PeriodIndex(pd.to_datetime(data["date"], format="mixed"), freq="M")
        premium = data[list(EXCESS_BOND_PREMIUM_COLUMNS)].rename(
            columns=EXCESS_BOND_PREMIUM_COLUMNS
        )
        premium.index = index
        premium = premium.apply(pd.to_numeric, errors="coerce")

        # The spread and premium are published in percentage points; the probability is
        # already a fraction.
        premium[["GZ Credit Spread", "Excess Bond Premium"]] /= 100

        return premium.sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="series",
        entity="excess_bond_premium",
        fetch=fetch,
        description=description,
    )


# The fitted Treasury curves of the Federal Reserve Board's staff, updated every week with
# daily data: the nominal curve of Gürkaynak, Sack and Wright (2007) from 1961, the TIPS
# (real) curve of Gürkaynak, Sack and Wright (2010) from 1999 and the term premia of the
# three-factor model of Kim and Wright (2005) from 1990. Data of the Board is in the public
# domain (https://www.federalreserve.gov/disclaimer.htm). Every file starts with notes on
# the series before the header row, which starts with "Date".
YIELD_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/{file}.csv"
YIELD_CURVE_FILES = {"nominal": "feds200628", "real": "feds200805"}

# The zero-coupon yield columns of each curve and the maturities they cover: SVENY01 to
# SVENY30 for the nominal curve and TIPSY02 to TIPSY20 for the TIPS curve.
YIELD_CURVE_MATURITIES = {
    "nominal": ("SVENY", range(1, 31)),
    "real": ("TIPSY", range(2, 21)),
}

# The Svensson (1994) parameters of each fitted curve. The betas are in percent and the
# taus in years; -999.99 marks a tau the fit did not use (a Nelson-Siegel curve).
SVENSSON_PARAMETERS = {
    "BETA0": "Beta 0",
    "BETA1": "Beta 1",
    "BETA2": "Beta 2",
    "BETA3": "Beta 3",
    "TAU1": "Tau 1",
    "TAU2": "Tau 2",
}
UNUSED_PARAMETER = -999.99

KIM_WRIGHT_URL = YIELD_CURVE_URL.format(file="feds200533")
KIM_WRIGHT_MATURITIES = range(1, 11)


def read_yield_curve_table(text: str, description: str) -> pd.DataFrame:
    """
    Read one of the Federal Reserve Board's yield curve tables, skipping the notes above
    the header row.

    Args:
        text (str): The CSV file.
        description (str): What is read, used in the error message.

    Returns:
        pd.DataFrame: The table indexed by day, with the file's own column names.

    Raises:
        ValueError: When the file has no header row starting with "Date".
    """
    lines = text.splitlines()
    header = next(
        (row for row, line in enumerate(lines) if line.startswith("Date,")), None
    )

    if header is None:
        raise ValueError(
            f"The {description} file of the Federal Reserve Board has no row of column names "
            "starting with 'Date', so its format changed."
        )

    data = pd.read_csv(io.StringIO("\n".join(lines[header:])), na_values=["NA"])
    data.index = pd.PeriodIndex(pd.to_datetime(data.pop("Date")), freq="D")
    data.index.name = None

    return data.apply(pd.to_numeric, errors="coerce")


def parse_gsw_yield_curve(text: str, curve: str) -> pd.DataFrame:
    """
    Parse the Gürkaynak-Sack-Wright yield curve file of the Federal Reserve Board into the
    zero-coupon yields and the Svensson parameters of every day.

    Args:
        text (str): The CSV file.
        curve (str): The curve, "nominal" or "real".

    Returns:
        pd.DataFrame: The zero-coupon yields as decimals (continuously compounded) in columns
        "1Y" to "30Y" ("2Y" to "20Y" for the real curve), followed by the parameters, the
        betas as decimals and the taus in years.

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    description = f"Gürkaynak-Sack-Wright {curve} yield curve"
    data = read_yield_curve_table(text, description)

    prefix, maturities = YIELD_CURVE_MATURITIES[curve]
    yield_columns = {
        f"{prefix}{maturity:02d}": f"{maturity}Y" for maturity in maturities
    }
    require_columns(data, {*yield_columns, *SVENSSON_PARAMETERS}, description)

    yields = data[list(yield_columns)].rename(columns=yield_columns) / 100
    parameters = (
        data[list(SVENSSON_PARAMETERS)]
        .rename(columns=SVENSSON_PARAMETERS)
        .mask(lambda values: values == UNUSED_PARAMETER)
    )
    parameters[["Beta 0", "Beta 1", "Beta 2", "Beta 3"]] /= 100

    # The Board lists the latest days before their fit is in, with every value empty.
    return pd.concat([yields, parameters], axis=1).dropna(how="all").sort_index()


def get_gsw_yield_curve(curve: str = "nominal") -> pd.DataFrame:
    """
    Retrieve the daily US Treasury yield curve that the Federal Reserve Board fits with the method of Gürkaynak, Sack
    and Wright: the zero-coupon yields and the Svensson parameters of the nominal curve from 1961 or the TIPS (real)
    curve from 1999.

    Args:
        curve (str): The curve, "nominal" or "real". Defaults to "nominal".

    Returns:
        pd.DataFrame: The zero-coupon yields as decimals (continuously compounded) per maturity in years, followed by
        the Svensson parameters (betas as decimals, taus in years), indexed by day.

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    url = YIELD_CURVE_URL.format(file=YIELD_CURVE_FILES[curve])

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="yield_curve",
        entity=f"gsw_{curve}",
        fetch=lambda: parse_gsw_yield_curve(get_request(url, timeout=180).text, curve),
        description=f"Gürkaynak-Sack-Wright {curve} yield curve",
    )


def parse_kim_wright_term_premium(text: str) -> pd.DataFrame:
    """
    Parse the Kim-Wright term premium file of the Federal Reserve Board into the term premium, the expected short rate
    and the fitted zero-coupon yield per maturity.

    Args:
        text (str): The CSV file.

    Returns:
        pd.DataFrame: The components as decimals (continuously compounded), indexed by day with a column per component
        ("Term Premium", "Expected Short Rate", "Fitted Yield") and maturity ("1Y" to "10Y").

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    description = "Kim-Wright term premium"
    data = read_yield_curve_table(text, description)

    fitted = {
        f"THREEFY{maturity:02d}00.B": f"{maturity}Y"
        for maturity in KIM_WRIGHT_MATURITIES
    }
    premium = {
        f"THREEFYTP{maturity:02d}00.B": f"{maturity}Y"
        for maturity in KIM_WRIGHT_MATURITIES
    }
    require_columns(data, {*fitted, *premium}, description)

    fitted_yield = data[list(fitted)].rename(columns=fitted) / 100
    term_premium = data[list(premium)].rename(columns=premium) / 100

    # The expected short rate is the fitted yield minus the term premium (the risk-neutral
    # yield), as the file's notes define it.
    components = pd.concat(
        {
            "Term Premium": term_premium,
            "Expected Short Rate": fitted_yield - term_premium,
            "Fitted Yield": fitted_yield,
        },
        axis=1,
    )

    return components.dropna(how="all").sort_index()


def get_kim_wright_term_premium() -> pd.DataFrame:
    """
    Retrieve the daily Treasury term premia of the three-factor arbitrage-free model of Kim and Wright (2005), as the
    Federal Reserve Board publishes them from 1990 for maturities of 1 to 10 years.

    Returns:
        pd.DataFrame: The components as decimals (continuously compounded), indexed by day with a column per component
        ("Term Premium", "Expected Short Rate", "Fitted Yield") and maturity ("1Y" to "10Y").

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="yield_curve",
        entity="kim_wright_term_premium",
        fetch=lambda: parse_kim_wright_term_premium(
            get_request(KIM_WRIGHT_URL, timeout=180).text
        ),
        description="Kim-Wright term premium",
    )


# The scenarios of the Federal Reserve's annual supervisory stress test, published in
# February of the year of the test, each as a CSV file for US ("Domestic") and foreign
# ("International") variables, with the history of the same variables from 1976.
SUPERVISORY_SCENARIO_URL = "https://www.federalreserve.gov/supervisionreg/files/{year}_Final_{scenario}_{region}.csv"
# The files of some years are named after the table of the scenario instead, e.g.
# 2025-Table_3A_Supervisory_Severely_Adverse_Domestic.csv (A domestic, B international).
SUPERVISORY_SCENARIO_TABLE_URL = (
    "https://www.federalreserve.gov/supervisionreg/files/"
    "{year}-Table_{table}{part}_{scenario}_{region}.csv"
)
SUPERVISORY_SCENARIO_TABLES = {"historic": 1, "baseline": 2, "adverse": 3}
# The status of a scenario file that is not published (yet).
NOT_PUBLISHED = 404

SUPERVISORY_SCENARIOS = {
    "baseline": "Supervisory_Baseline",
    "adverse": "Supervisory_Severely_Adverse",
    "historic": "Historic",
}
SUPERVISORY_REGIONS = {
    "Euro area": "Euro Area",
    "Developing Asia": "Developing Asia",
    "Japan": "Japan",
    "U.K.": "United Kingdom",
}


def _parse_supervisory_scenario(
    text: str, domestic: bool, description: str
) -> pd.DataFrame:
    """
    Reads one scenario file into a column per region and variable, indexed by quarter.

    Args:
        text (str): The CSV file.
        domestic (bool): Whether the file holds the US variables.
        description (str): What is read, used in the error message.

    Returns:
        pd.DataFrame: The variables, with rates and growth as decimals and levels, index
        values and exchange rates as published.
    """
    data = pd.read_csv(io.StringIO(text))
    require_columns(data, {"Date"}, description)

    data.index = pd.PeriodIndex(data["Date"].str.replace(" ", ""), freq="Q")
    data = data.drop(
        columns=[column for column in ("Scenario Name", "Date") if column in data]
    )
    data = data.apply(pd.to_numeric, errors="coerce")
    columns = []

    for column in data.columns:
        if domestic:
            region, variable = "United States", column
        else:
            prefix = next(
                (name for name in SUPERVISORY_REGIONS if column.startswith(name)), None
            )
            if prefix is None:
                region, variable = "Other", column
            else:
                region = SUPERVISORY_REGIONS[prefix]
                variable = column[len(prefix) :].strip()
                variable = variable[:1].upper() + variable[1:]

        # The VIX is a volatility in percent, returned as a decimal like elsewhere.
        if variable.startswith("Market Volatility Index"):
            variable = "Market Volatility Index (VIX)"

        # Growth, inflation, rates and the VIX are published in percent; levels and
        # exchange rates are not.
        if "(Level)" not in variable and "exchange rate" not in variable:
            data[column] = data[column] / 100

        columns.append((region, variable))

    data.columns = pd.MultiIndex.from_tuples(columns, names=["Country", "Variable"])
    data.index.name = None

    return data.sort_index()


def get_supervisory_scenario(scenario: str, year: int | None = None) -> pd.DataFrame:
    """
    Retrieve a scenario of the Federal Reserve's supervisory stress test: the paths of US and international economic
    and market variables under the baseline or the severely adverse scenario.

    Next to the baseline and the severely adverse scenario it gives the history of the same variables from 1976: for
    the United States GDP, income, unemployment, inflation, Treasury, BBB corporate and mortgage rates, equity, house
    and commercial property prices and the VIX, and for the euro area, developing Asia, Japan and the United Kingdom
    GDP, inflation and exchange rates.

    As the Federal Reserve publishes them, the growth and inflation variables (GDP,
    disposable income, CPI and the international GDP growth and inflation) are
    annualized quarter-on-quarter rates, not the change on the same quarter a year
    earlier.

    Args:
        scenario (str): The scenario. Options are: "baseline" (the baseline scenario), "adverse" (the severely adverse
            scenario), "historic" (the history of the variables).
        year (int | None): The year of the stress test. Defaults to None, which takes the
            latest published.

    Returns:
        pd.DataFrame: The variables, indexed by quarter with a column per region and
        variable.
    """
    years = [year] if year else [pd.Timestamp.now().year, pd.Timestamp.now().year - 1]
    description = f"Federal Reserve supervisory {scenario} scenario"

    for candidate in years:

        def fetch(candidate: int = candidate) -> pd.DataFrame:
            frames = []
            for region in ("Domestic", "International"):
                urls = [
                    SUPERVISORY_SCENARIO_URL.format(
                        year=candidate,
                        scenario=SUPERVISORY_SCENARIOS[scenario],
                        region=region,
                    ),
                    SUPERVISORY_SCENARIO_TABLE_URL.format(
                        year=candidate,
                        table=SUPERVISORY_SCENARIO_TABLES[scenario],
                        part="A" if region == "Domestic" else "B",
                        scenario=SUPERVISORY_SCENARIOS[scenario],
                        region=region,
                    ),
                ]
                response = None
                for url in urls:
                    try:
                        response = get_request(url, timeout=60)
                        break
                    except requests.exceptions.HTTPError as error:
                        # The scenarios of a year are published in February, under
                        # one of the two names.
                        if (
                            error.response is None
                            or error.response.status_code != NOT_PUBLISHED
                        ):
                            raise
                if response is None:
                    return pd.DataFrame()
                frames.append(
                    _parse_supervisory_scenario(
                        response.text, region == "Domestic", description
                    )
                )
            return pd.concat(frames, axis=1)

        scenario_data = collect_cached_data(
            source=policy_model.FEDERAL_RESERVE_BOARD,
            dataset="scenario",
            entity=f"{candidate}/{scenario}",
            fetch=fetch,
            description=f"{description} of {candidate}",
        )

        if not scenario_data.empty:
            return scenario_data

    return pd.DataFrame()


# Table 5 of the H.4.1 release (Factors Affecting Reserve Balances), the consolidated
# statement of condition of all Federal Reserve Banks, as the Data Download Program's
# package with the full weekly history from December 2002, in millions of dollars.
BALANCE_SHEET_URL = (
    "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H41"
    "&series=ccfdc0c8cb86be87af324da79a6f8826&lastobs=&from=01/01/2002&to=12/31/2099"
    "&filetype=csv&label=include&layout=seriescolumn&type=package"
)

# Total assets (less eliminations from consolidation) on Wednesday, the series FRED
# republishes as WALCL.
TOTAL_ASSETS_SERIES = "RESPPMA_N.WW"


def get_total_assets() -> pd.DataFrame:
    """
    Retrieve the total assets of the Federal Reserve, the Wednesday level of the consolidated statement of condition of
    all Federal Reserve Banks in the weekly H.4.1 release, from December 2002.

    Returns:
        pd.DataFrame: The total assets in millions of US dollars, indexed by the Wednesday of
        each week with a single "United States" column.

    Raises:
        ValueError: When the file misses the dates or the total assets.
    """
    description = "Federal Reserve total assets"

    def fetch() -> pd.DataFrame:
        response = get_request(BALANCE_SHEET_URL, timeout=120)

        # Rows describing the series (description, unit, multiplier, currency and
        # identifier) come before the row of series names and the observations.
        lines = response.text.splitlines()
        header = next(
            (
                number
                for number, line in enumerate(lines)
                if line.startswith('"Time Period"')
            ),
            None,
        )

        if header is None:
            raise ValueError(
                f"The H.4.1 file has no row of series names for the {description}, which means "
                "its layout changed."
            )

        data = pd.read_csv(io.StringIO("\n".join(lines[header:])))
        require_columns(data, {"Time Period", TOTAL_ASSETS_SERIES}, description)

        total_assets = pd.DataFrame(
            {
                COUNTRY: pd.to_numeric(
                    data[TOTAL_ASSETS_SERIES], errors="coerce"
                ).to_numpy()
            },
            index=pd.PeriodIndex(
                pd.to_datetime(data["Time Period"], format="%Y-%m-%d"), freq="D"
            ),
        )

        total_assets.index.name = None

        return total_assets.dropna().sort_index()

    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="balance_sheet",
        entity="h41_total_assets",
        fetch=fetch,
        description=description,
    )
