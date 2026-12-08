"""European Central Bank (ECB) Model"""

__docformat__ = "google"

import io

import numpy as np
import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import (
    COUNTRY_CODES,
    collect_cached_data,
    collect_ranged_data,
    require_columns,
)
from financetoolkit.utilities.requests_model import get_request

BASE_URL = "https://data-api.ecb.europa.eu/service/data/"

SERIES = {
    # Euro short-term rate (€STR), the overnight rate of the euro area.
    "overnight_rate": "EST/B.EU000A2X2A25.WT",
}

# The maturities of the euro area yield curve (all central government bonds), keyed by
# the ECB's code for the spot rate at that maturity.
YIELD_CURVE_MATURITIES = {
    "SR_3M": "3M",
    "SR_6M": "6M",
    "SR_1Y": "1Y",
    "SR_2Y": "2Y",
    "SR_3Y": "3Y",
    "SR_5Y": "5Y",
    "SR_7Y": "7Y",
    "SR_10Y": "10Y",
    "SR_15Y": "15Y",
    "SR_20Y": "20Y",
    "SR_30Y": "30Y",
}
YIELD_CURVE_KEY = "YC/B.U2.EUR.4F.G_N_C.SV_C_YM." + "+".join(YIELD_CURVE_MATURITIES)
# The same maturities of the curve estimated from the AAA-rated euro area central
# governments only, without the credit spreads of the others: a risk free curve.
AAA_YIELD_CURVE_KEY = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM." + "+".join(YIELD_CURVE_MATURITIES)

COUNTRY = "Euro Area"


def collect_ecb_series(
    series_key: str,
    description: str,
    start_date: str,
    end_date: str,
    columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Retrieves the days between two dates of one or more ECB Data Portal series.

    Only the days that are not cached yet are requested.

    The portal answers roughly one in five queries it has not seen before with a gateway
    timeout, while a query it has answered recently comes back at once. Every request
    therefore starts on the first day of a month and has no end date, so the same query
    is repeated all month, by every user, and is usually served from the portal's cache.
    Several series are combined into one request with "+" in the series key.

    Args:
        series_key (str): The dataset and series key, e.g. "EST/B.EU000A2X2A25.WT", with
            "+" between the values of a dimension to request several series at once.
        description (str): What is retrieved, used in the log and error messages.
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).
        columns (dict[str, str] | None): For a request of several series, the column name
            per series, keyed by the last part of the series key. Defaults to None, which
            returns a single "Euro Area" column.

    Returns:
        pd.DataFrame: The values as decimals, indexed by day.
    """

    def fetch(fetch_start: str, fetch_end: str) -> pd.DataFrame:
        month_start = pd.Timestamp(fetch_start).strftime("%Y-%m-01")

        # Without detail=dataonly every observation carries its attributes, which makes
        # the €STR request run into the portal's 30-second gateway timeout.
        response = get_request(
            f"{BASE_URL}{series_key}?format=csvdata&detail=dataonly&startPeriod={month_start}",
            timeout=120,
        )

        # A range without observations is answered with an empty body.
        if not response.text.strip():
            return pd.DataFrame()

        data = pd.read_csv(io.StringIO(response.text))
        require_columns(data, {"KEY", "TIME_PERIOD", "OBS_VALUE"}, description)

        data["DATE"] = pd.PeriodIndex(pd.to_datetime(data["TIME_PERIOD"]), freq="D")
        data["OBS_VALUE"] = pd.to_numeric(data["OBS_VALUE"], errors="coerce")

        if columns is None:
            frame = data.set_index("DATE")[["OBS_VALUE"]].rename(
                columns={"OBS_VALUE": COUNTRY}
            )
        else:
            data["COLUMN"] = data["KEY"].str.rsplit(".", n=1).str[-1].map(columns)
            frame = data.dropna(subset=["COLUMN"]).pivot(
                index="DATE", columns="COLUMN", values="OBS_VALUE"
            )
            frame = frame[
                [column for column in columns.values() if column in frame.columns]
            ]

        frame.index.name = None
        frame.columns.name = None
        frame = frame.sort_index()

        # The ECB publishes the rates in percent.
        return frame.loc[pd.Period(fetch_start, "D") : pd.Period(fetch_end, "D")] / 100

    return collect_ranged_data(
        source=policy_model.EUROPEAN_CENTRAL_BANK,
        dataset="economics_series",
        entity=series_key,
        fetch=fetch,
        start_date=start_date,
        end_date=end_date,
        description=description,
    )


def get_long_term_interest_rate(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the daily 10-year spot rate of the euro area government bond yield curve, estimated by the ECB from the
    bonds of all euro area central governments.

    It is taken from the yield curve request, so both share one query.

    The ECB's spot rates are zero-coupon rates from a Svensson model, continuously
    compounded. The 10-year rate is converted to annual compounding, $$exp(r) - 1$$, so it is
    quoted on the same per-annum basis as the other 10-year yields. It remains a
    zero-coupon rate, whereas the U.S. Treasury, the Bank of England and the Japanese
    Ministry of Finance publish par yields; on an upward sloping curve the zero-coupon
    rate lies slightly above the par yield.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The annually compounded zero-coupon yield as a decimal, indexed by
        business day.
    """
    yield_curve = get_yield_curve(start_date, end_date)

    if yield_curve.empty or "10Y" not in yield_curve.columns:
        return pd.DataFrame()

    ten_year = yield_curve[["10Y"]].rename(columns={"10Y": COUNTRY}).dropna()

    # Continuous to annual compounding: exp(r) - 1, with expm1 for precision near zero.
    return np.expm1(ten_year)


def get_overnight_rate(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieve the daily euro short-term rate (€STR): the rate at which euro area banks borrow euros overnight.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The rate as a decimal, indexed by business day.
    """
    return collect_ecb_series(
        SERIES["overnight_rate"], "euro short-term rate", start_date, end_date
    )


def get_yield_curve(
    start_date: str, end_date: str, aaa_only: bool = False
) -> pd.DataFrame:
    """
    Retrieves the daily euro area yield curve, the spot rates the ECB estimates from the
    bonds of all euro area central governments, or of the AAA-rated ones only, from 3 months
    to 30 years, since 6 September 2004.

    The spot rates are zero-coupon rates from a Svensson model with continuous
    compounding, as the ECB publishes them (not par yields). The curve of all central
    governments carries the credit spreads of the lower-rated ones; the AAA curve is the
    one without them, the euro area's risk free curve.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).
        aaa_only (bool, optional): Whether to retrieve the curve of the AAA-rated central
            governments only. Defaults to False, the curve of all central governments.

    Returns:
        pd.DataFrame: The continuously compounded spot rates as decimals, indexed by business
        day with a column per maturity ("3M" to "30Y").
    """
    return collect_ecb_series(
        AAA_YIELD_CURVE_KEY if aaa_only else YIELD_CURVE_KEY,
        "euro area AAA yield curve" if aaa_only else "euro area yield curve",
        start_date,
        end_date,
        columns=YIELD_CURVE_MATURITIES,
    )


def get_long_term_convergence_yields(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the monthly long-term interest rates for convergence purposes, the average yield of a 10-year government
    bond of every European Union member, which the ECB publishes for the Maastricht criteria.

    Only the months that are not cached yet are requested.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The yields as decimals, indexed by month with a column per country.
    """
    description = "long-term interest rates for convergence purposes"

    def fetch(fetch_start: str, fetch_end: str) -> pd.DataFrame:
        # Monthly, so a request that starts at the beginning of a year repeats all year. The
        # currency is left open, since members outside the euro area borrow in their own.
        response = get_request(
            f"{BASE_URL}IRS/M..L.L40.CI.0000..N.Z?format=csvdata&detail=dataonly"
            f"&startPeriod={fetch_start[:4]}-01",
            timeout=120,
        )

        if not response.text.strip():
            return pd.DataFrame()

        data = pd.read_csv(io.StringIO(response.text))
        require_columns(
            data,
            {"REF_AREA", "CURRENCY_TRANS", "TIME_PERIOD", "OBS_VALUE"},
            description,
        )

        # "EU" would be the euro area in the shared country names; it is not an issuer.
        data = data[
            data["REF_AREA"].isin(COUNTRY_CODES.keys()) & (data["REF_AREA"] != "EU")
        ]
        data["OBS_VALUE"] = pd.to_numeric(data["OBS_VALUE"], errors="coerce")

        # A member that adopted the euro, such as Croatia or Bulgaria, has a series in its
        # former currency next to the euro series for the months they overlap; the euro
        # series is kept, so every country is one column.
        data = data.sort_values(
            "CURRENCY_TRANS", key=lambda currency: currency != "EUR"
        ).drop_duplicates(subset=["TIME_PERIOD", "REF_AREA"], keep="first")
        yields = data.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
        yields = yields.rename(columns=COUNTRY_CODES)
        yields.index = pd.PeriodIndex(yields.index, freq="M")
        yields.index.name = None
        yields.columns.name = None
        yields = yields.sort_index()

        # The ECB publishes the yields in percent.
        return yields.loc[pd.Period(fetch_start, "M") : pd.Period(fetch_end, "M")] / 100

    return collect_ranged_data(
        source=policy_model.EUROPEAN_CENTRAL_BANK,
        dataset="convergence_yields",
        entity="IRS",
        fetch=fetch,
        start_date=start_date,
        end_date=end_date,
        description=description,
    )


# The composite cost of bank borrowing for non-financial corporations, monthly per euro
# area country, and the Composite Indicator of Systemic Stress (CISS), daily per area.
CORPORATE_BORROWING_COST_KEY = "MIR/M..B.A2I.AM.R.A.2240.EUR.N"
FINANCIAL_STRESS_KEY = "CISS/D..Z0Z.4F.EC.SS_CIN.IDX"

# The position of the area in the series keys above, after the dataset.
AREA_POSITION = 1

# The ECB's code for the euro area, named as elsewhere in the Finance Toolkit.
ECB_AREA_NAMES = {**COUNTRY_CODES, "U2": "Euro Area"}


def collect_ecb_series_by_area(
    series_key: str,
    description: str,
    start_date: str,
    end_date: str,
    frequency: str,
    in_percent: bool = True,
) -> pd.DataFrame:
    """
    Retrieves an ECB Data Portal series for every area it covers, with a column per area.

    Requests start on the first day of a month so that the same query is repeated and served from the portal's cache,
    see `collect_ecb_series`.

    Args:
        series_key (str): The dataset and series key with the area left open, e.g.
            "CISS/D..Z0Z.4F.EC.SS_CIN.IDX".
        description (str): What is retrieved, used in the log and error messages.
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).
        frequency (str): The period of the observations. Options are: "D" (daily), "M" (monthly).
        in_percent (bool): Whether the values are published in percent and so divided by
            100. Defaults to True.

    Returns:
        pd.DataFrame: The values, indexed by day or month with a column per area.
    """

    def fetch(fetch_start: str, fetch_end: str) -> pd.DataFrame:
        month_start = pd.Timestamp(fetch_start).strftime("%Y-%m")
        response = get_request(
            f"{BASE_URL}{series_key}?format=csvdata&detail=dataonly&startPeriod={month_start}",
            timeout=120,
        )

        if not response.text.strip():
            return pd.DataFrame()

        data = pd.read_csv(io.StringIO(response.text))
        require_columns(data, {"KEY", "TIME_PERIOD", "OBS_VALUE"}, description)

        data["AREA"] = (
            data["KEY"].str.split(".").str[AREA_POSITION + 1].map(ECB_AREA_NAMES)
        )
        data = data.dropna(subset=["AREA"])
        data["OBS_VALUE"] = pd.to_numeric(data["OBS_VALUE"], errors="coerce")
        values = data.pivot_table(
            index="TIME_PERIOD", columns="AREA", values="OBS_VALUE", aggfunc="last"
        )
        values.index = pd.PeriodIndex(values.index, freq=frequency)
        values.index.name = None
        values.columns.name = None
        values = values.sort_index()
        values = values.loc[
            pd.Period(fetch_start, frequency) : pd.Period(fetch_end, frequency)
        ]

        return values / 100 if in_percent else values

    return collect_ranged_data(
        source=policy_model.EUROPEAN_CENTRAL_BANK,
        dataset="economics_series",
        entity=series_key,
        fetch=fetch,
        start_date=start_date,
        end_date=end_date,
        description=description,
    )


def get_corporate_borrowing_cost(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the composite cost of borrowing for non-financial corporations, the average interest rate on new bank
    loans to companies across maturities, for the euro area and every member, monthly from 2003.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The rate as a decimal, indexed by month with a column per area.
    """
    return collect_ecb_series_by_area(
        CORPORATE_BORROWING_COST_KEY,
        "cost of borrowing for corporations",
        start_date,
        end_date,
        "M",
    )


def get_financial_stress_index(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the Composite Indicator of Systemic Stress (CISS) the ECB publishes daily for the euro area, its largest
    members, the United Kingdom, the United States and China.

    It combines stress in money, bond, equity and foreign exchange markets and among financial intermediaries into one
    number between 0 and 1.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The index, indexed by day with a column per area.
    """
    return collect_ecb_series_by_area(
        FINANCIAL_STRESS_KEY,
        "financial stress index",
        start_date,
        end_date,
        "D",
        in_percent=False,
    )


# The average point forecast of euro area HICP inflation for the longer term, five years
# ahead, in the ECB's quarterly Survey of Professional Forecasters, from 1999.
SURVEY_INFLATION_EXPECTATIONS_KEY = "SPF/Q.U2.HICP.POINT.LT.Q.AVG"


def get_survey_inflation_expectations(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the longer-term (five years ahead) euro area inflation the professional forecasters of the ECB's Survey
    of Professional Forecasters expect on average, quarterly from 1999.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: The expected inflation as a decimal, indexed by quarter with a
        "Euro Area" column.
    """
    return collect_ecb_series_by_area(
        SURVEY_INFLATION_EXPECTATIONS_KEY,
        "survey inflation expectations",
        start_date,
        end_date,
        "Q",
    )


def get_period_survey_inflation_expectations(
    start_date: str, end_date: str, period: str = "quarterly"
) -> pd.DataFrame:
    """
    Retrieves the longer-term euro area inflation the ECB's Survey of Professional
    Forecasters expects (see `get_survey_inflation_expectations`) quarterly, or monthly with
    each survey round holding until the next.

    Args:
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).
        period (str, optional): Options are: "monthly", "quarterly". Defaults to
            "quarterly".

    Returns:
        pd.DataFrame: The expected inflation as a decimal, indexed by month or quarter with
        a "5Y" column.
    """
    survey = get_survey_inflation_expectations(start_date, end_date).rename(
        columns={"Euro Area": "5Y"}
    )

    if survey.empty or period == "quarterly":
        return survey

    # A survey round holds until the next one, a quarter later.
    survey.index = survey.index.asfreq("M", how="start")
    months = pd.period_range(survey.index[0], survey.index[-1] + 2, freq="M")

    return survey.reindex(months).ffill(limit=2)


# The total assets of the Eurosystem (the ECB and the national central banks of the euro
# area) in its weekly consolidated financial statement, in millions of euros, from 1999.
BALANCE_SHEET_KEY = "ILM/W.U2.C.T000000.Z5.Z01"


def get_total_assets() -> pd.DataFrame:
    """
    Retrieves the total assets of the Eurosystem, the ECB and the national central banks of the euro area together, from
    its weekly consolidated financial statement, from 1999.

    Returns:
        pd.DataFrame: The total assets in millions of euros, indexed by the Friday each
        week's statement is drawn up on, with a single "Euro Area" column.

    Raises:
        ValueError: When the response misses the periods or values.
    """
    description = "Eurosystem total assets"

    def fetch() -> pd.DataFrame:
        response = get_request(
            f"{BASE_URL}{BALANCE_SHEET_KEY}?format=csvdata&detail=dataonly", timeout=120
        )
        data = pd.read_csv(io.StringIO(response.text))
        require_columns(data, {"TIME_PERIOD", "OBS_VALUE"}, description)

        # Weeks are written as ISO weeks (2026-W48); the statement is drawn up on their Friday.
        index = pd.PeriodIndex(
            pd.to_datetime(data["TIME_PERIOD"] + "-5", format="%G-W%V-%u"), freq="D"
        ).rename(None)

        return (
            pd.DataFrame(
                {COUNTRY: pd.to_numeric(data["OBS_VALUE"], errors="coerce").to_numpy()},
                index=index,
            )
            .dropna()
            .sort_index()
        )

    return collect_cached_data(
        source=policy_model.EUROPEAN_CENTRAL_BANK,
        dataset="balance_sheet",
        entity=BALANCE_SHEET_KEY,
        fetch=fetch,
        description=description,
    )
