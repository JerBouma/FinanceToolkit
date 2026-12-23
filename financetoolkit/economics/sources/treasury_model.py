"""U.S. Department of the Treasury Model"""

__docformat__ = "google"

import io
import re
from datetime import datetime

import pandas as pd

from financetoolkit import helpers
from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities import error_model
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.requests_model import get_request

logger = get_logger()

BASE_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rate-archives/{name}-{period}.csv"
)

# The daily par yield curve is published from 1990 and the real (TIPS) par yield curve
# from 2003. The Treasury's TextView page offers one file per year from 2024 and a file per
# archived period before that, the periods listed in its manifest
# (https://home.treasury.gov/api/rates/manifest.json). The archives are final, so they are
# named here rather than looked up on every call.
CURVES = {
    "nominal": {"name": "par-yield-curve-rates", "first_year": 1990},
    "real": {"name": "par-real-yield-curve-rates", "first_year": 2003},
}
ARCHIVES = {
    "nominal": ["1990-1999", "2000-2009", "2010-2019", "2020-2023"],
    "real": ["2003-2009", "2010-2019", "2020-2023"],
}

# The maturities of each curve as the Treasury names them, in the order of the curve.
COLUMNS = {
    "nominal": [
        "1 Mo",
        "1.5 Month",
        "2 Mo",
        "3 Mo",
        "4 Mo",
        "6 Mo",
        "1 Yr",
        "2 Yr",
        "3 Yr",
        "5 Yr",
        "7 Yr",
        "10 Yr",
        "20 Yr",
        "30 Yr",
    ],
    "real": ["5 YR", "7 YR", "10 YR", "20 YR", "30 YR"],
}
FIRST_YEARLY_FILE = 2024

# The maturities of the real yield curve, named as FRED's real yield series are in the
# Economics module, with the column each curve uses for them.
MATURITIES = {
    "5 Year": {"nominal": "5 Yr", "real": "5 YR"},
    "7 Year": {"nominal": "7 Yr", "real": "7 YR"},
    "10 Year": {"nominal": "10 Yr", "real": "10 YR"},
    "20 Year": {"nominal": "20 Yr", "real": "20 YR"},
    "30 Year": {"nominal": "30 Yr", "real": "30 YR"},
}

COUNTRY = "United States"


# The Treasury's names for the maturities of the US par yield curve, in the labels the
# government bond yield curve uses for every country.
LABELS = {
    "1 Mo": "1M",
    "1.5 Month": "1.5M",
    "2 Mo": "2M",
    "3 Mo": "3M",
    "4 Mo": "4M",
    "6 Mo": "6M",
    "1 Yr": "1Y",
    "2 Yr": "2Y",
    "3 Yr": "3Y",
    "5 Yr": "5Y",
    "7 Yr": "7Y",
    "10 Yr": "10Y",
    "20 Yr": "20Y",
    "30 Yr": "30Y",
}


def _get_period(year: int, curve: str) -> str:
    """
    Returns the period of the file that holds a year of the nominal or real par yield curve.

    Args:
        year (int): The year.
        curve (str): "nominal" or "real".

    Returns:
        str: The year itself from 2024, else the archived period that contains it (e.g.
        "2010-2019").
    """
    if year >= FIRST_YEARLY_FILE:
        return str(year)

    return next(
        period
        for period in ARCHIVES[curve]
        if int(period[:4]) <= year <= int(period[-4:])
    )


def _get_file(period: str, curve: str) -> pd.DataFrame:
    """
    Retrieves one file of the daily nominal or real par yield curve: a year from 2024 or an
    archived period before that. Only the current year's file still changes, so every other
    file is cached for longer.

    Args:
        period (str): The year or archived period of the file (e.g. "2026" or "2010-2019").
        curve (str): "nominal" or "real".

    Returns:
        pd.DataFrame: The yields as decimals, indexed by day with a column per maturity
        as the Treasury names them (e.g. "10 Yr", or "10 YR" for the real curve).
    """
    description = f"{period} Treasury {curve} par yield curve"

    def fetch() -> pd.DataFrame:
        response = get_request(
            BASE_URL.format(name=CURVES[curve]["name"], period=period), timeout=120
        )
        data = pd.read_csv(io.StringIO(response.text), dtype=str)

        # The archives write the headers in lower case in some periods ("10 yr", "date"),
        # so every header is matched to the Treasury's own name regardless of case.
        names = {name.lower(): name for name in ["Date", *COLUMNS[curve]]}
        data = data.rename(
            columns=lambda column: names.get(column.strip().lower(), column)
        )
        require_columns(
            data, {"Date", "10 Yr" if curve == "nominal" else "10 YR"}, description
        )

        # The older archives write two-digit years (1/2/90), the newer files four (01/02/1990).
        data = data.dropna(subset=["Date"]).set_index("Date")
        four_digit_year = re.fullmatch(r"\d+/\d+/\d{4}", str(data.index[0]))
        data.index = pd.PeriodIndex(
            pd.to_datetime(
                data.index, format="%m/%d/%Y" if four_digit_year else "%m/%d/%y"
            ),
            freq="D",
        )
        data.index.name = None

        # The Treasury publishes the yields in percent.
        return data.apply(pd.to_numeric, errors="coerce").sort_index() / 100

    suffix = "" if curve == "nominal" else "_real"

    return collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset=(
            f"par_yield_curve{suffix}"
            if period == str(datetime.now().year)
            else f"par_yield_curve{suffix}_year"
        ),
        entity=period,
        fetch=fetch,
        description=description,
        quiet=True,
    )


def get_yield_curve(
    curve: str = "nominal", start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame:
    """
    Retrieves the daily nominal or real par yield curve of US Treasuries as published by the U.S. Department of the
    Treasury.

    Only the files that hold the years between the start and end date are requested: one per year from 2024 and one
    per archived period before that.

    Args:
        curve (str): The curve. Options are: "nominal" (nominal par yields, from 1990), "real" (TIPS real yields, from
            2003). Defaults to "nominal".
        start_date (str | None): The start date (YYYY-MM-DD). Defaults to None, which
            starts at the first year of the curve.
        end_date (str | None): The end date (YYYY-MM-DD). Defaults to None, which ends in
            the current year.

    Returns:
        pd.DataFrame: The yields as decimals, indexed by business day with a column per
        maturity as the Treasury names them.
    """
    error_model.check_option("curve", curve, CURVES)
    first_year = CURVES[curve]["first_year"]
    current_year = datetime.now().year

    first_year = max(first_year, int(start_date[:4]) if start_date else first_year)
    last_year = min(current_year, int(end_date[:4]) if end_date else current_year)
    years = list(range(first_year, last_year + 1))

    if not years:
        logger.warning(
            "The Treasury %s par yield curve is published from %s to today, so there is no "
            "data between %s and %s.",
            curve,
            CURVES[curve]["first_year"],
            start_date,
            end_date,
        )
        return pd.DataFrame()

    def get_file(period: str) -> tuple[str, pd.DataFrame, str]:
        # A file that cannot be read is reported with the others rather than on its own.
        try:
            return period, _get_file(period, curve), ""
        except ValueError as error:
            if error_model.use_strict_errors():
                raise
            return period, pd.DataFrame(), str(error)

    periods = list(dict.fromkeys(_get_period(year, curve) for year in years))
    results = helpers.run_in_parallel(get_file, [(period,) for period in periods])
    frames = {period: frame for period, frame, _ in results}
    reasons = list(dict.fromkeys(reason for _, _, reason in results if reason))

    # Each file is a request of its own, so the years without data are reported together.
    if missing := [
        str(year) for year in years if frames[_get_period(year, curve)].empty
    ]:
        logger.error(
            "The Treasury %s par yield curve could not be retrieved for %s: %s",
            curve,
            ", ".join(missing),
            (
                reasons[0]
                if reasons
                else "the Treasury could not be reached or published nothing for "
                + ("that year." if len(missing) == 1 else "those years.")
            ),
        )

    frames = [frame for frame in frames.values() if not frame.empty]

    if not frames:
        return pd.DataFrame()

    # An archived period holds more years than were asked for, and a column for a maturity
    # that was not issued in all of them (such as the 30-year from 2002 to 2005), so only
    # the maturities with yields in the years asked for are kept, in the order of the curve.
    yield_curve = pd.concat(frames).sort_index()
    yield_curve = yield_curve[yield_curve.index.year.isin(years)].dropna(
        axis=1, how="all"
    )

    return yield_curve[[column for column in COLUMNS[curve] if column in yield_curve]]


def get_long_term_interest_rate(
    start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame:
    """
    Retrieves the daily 10-year par yield of US Treasuries as published by the U.S.
    Department of the Treasury, from 1990 onwards.

    Args:
        start_date (str | None): The start date (YYYY-MM-DD). Defaults to None, which
            starts in 1990.
        end_date (str | None): The end date (YYYY-MM-DD). Defaults to None, which ends in
            the current year.

    Returns:
        pd.DataFrame: A single "United States" column with the yield as a decimal,
        indexed by business day.
    """
    yield_curve = get_yield_curve("nominal", start_date, end_date)

    if yield_curve.empty:
        return yield_curve

    return yield_curve[["10 Yr"]].rename(columns={"10 Yr": COUNTRY}).dropna()


def get_real_yield_curve(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieve the daily real par yield curve of Treasury Inflation-Protected Securities (TIPS): the yield above
    inflation of the 5, 7, 10, 20 and 30-year maturities.

    These are the same figures FRED republishes as the DFII series.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The real yields as decimals, indexed by business day ("Date") with a
        column per maturity ("5 Year" to "30 Year").
    """
    real_curve = get_yield_curve("real", start_date, end_date)

    if real_curve.empty:
        return real_curve

    real_yield_curve = pd.DataFrame(
        {
            maturity: real_curve.get(columns["real"])
            for maturity, columns in MATURITIES.items()
        },
        index=real_curve.index,
    )
    real_yield_curve.index.name = "Date"

    return real_yield_curve.dropna(how="all")


def get_breakeven_inflation_expectations(
    start_date: str, end_date: str
) -> pd.DataFrame:
    """
    Computes the daily breakeven inflation rates, the nominal par yield minus the real par yield, for the 5, 7, 10, 20
    and 30-Year maturities, plus the 5-Year, 5-Year Forward Inflation Expectation Rate.

    These are the formulas FRED uses for its T5YIE, T10YIE and T5YIFR series, applied to the same Treasury curves.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The breakeven rates as decimals, indexed by business day ("Date")
        with a column per maturity plus "5 Year, 5 Year Forward".
    """
    nominal_curve = get_yield_curve("nominal", start_date, end_date)
    real_curve = get_yield_curve("real", start_date, end_date)

    if nominal_curve.empty or real_curve.empty:
        return pd.DataFrame()

    index = nominal_curve.index.intersection(real_curve.index)
    breakeven_inflation = pd.DataFrame(
        {
            maturity: nominal_curve.loc[index, columns["nominal"]]
            - real_curve.loc[index, columns["real"]]
            for maturity, columns in MATURITIES.items()
            if columns["nominal"] in nominal_curve and columns["real"] in real_curve
        },
        index=index,
    )

    # The inflation rate the market expects on average over the five years that start
    # five years from now, from the 5 and 10-year breakevens compounded annually.
    breakeven_inflation["5 Year, 5 Year Forward"] = (
        (1 + breakeven_inflation["10 Year"]) ** 10
        / (1 + breakeven_inflation["5 Year"]) ** 5
    ) ** (1 / 5) - 1

    breakeven_inflation.index.name = "Date"

    return breakeven_inflation.dropna(how="all")


def get_labelled_yield_curve(
    start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame:
    """
    Retrieves the daily nominal par yield curve of US Treasuries with the maturity labels
    the government bond yield curve uses for every country, such as "1M" and "10Y".

    Args:
        start_date (str | None): The start date (YYYY-MM-DD). Defaults to None, which
            starts at the first year of the curve.
        end_date (str | None): The end date (YYYY-MM-DD). Defaults to None, which ends in
            the current year.

    Returns:
        pd.DataFrame: The yields as decimals, indexed by business day with a column per
        maturity.
    """
    curve = get_yield_curve("nominal", start_date, end_date)
    return curve.rename(columns=LABELS)[
        [label for column, label in LABELS.items() if column in curve]
    ]
