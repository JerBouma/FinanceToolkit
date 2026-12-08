"""US Treasury Fiscal Data Model"""

__docformat__ = "google"

from datetime import date, datetime, timedelta
from urllib.parse import urlencode

import pandas as pd

from financetoolkit import helpers
from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.fixedincome.sources import treasurydirect_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER
from financetoolkit.utilities.requests_model import get_request

logger = logger_model.get_logger()

# The US Treasury's Fiscal Data API publishes the announcement and results of every
# Treasury auction from 1979 on, without an API key.
AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/"
    "auctions_query"
)
FIRST_YEAR = 1979
PAGE_SIZE = 1000

# The fields kept, with the names the Finance Toolkit gives them. Rates are published in
# percent and amounts in dollars.
FIELDS = {
    "auction_date": "Auction Date",
    "security_type": "Security Type",
    "security_term": "Security Term",
    "cusip": "CUSIP",
    "issue_date": "Issue Date",
    "maturity_date": "Maturity Date",
    "reopening": "Reopening",
    "int_rate": "Coupon Rate",
    "high_yield": "High Yield",
    "high_investment_rate": "High Investment Rate",
    "high_discnt_rate": "High Discount Rate",
    "bid_to_cover_ratio": "Bid-to-Cover Ratio",
    "offering_amt": "Offering Amount",
    "total_tendered": "Total Tendered",
    "total_accepted": "Total Accepted",
    "primary_dealer_accepted": "Primary Dealers Accepted",
    "direct_bidder_accepted": "Direct Bidders Accepted",
    "indirect_bidder_accepted": "Indirect Bidders Accepted",
}
PERCENT_FIELDS = [
    "Coupon Rate",
    "High Yield",
    "High Investment Rate",
    "High Discount Rate",
]
AMOUNT_FIELDS = [
    "Offering Amount",
    "Total Tendered",
    "Total Accepted",
    "Primary Dealers Accepted",
    "Direct Bidders Accepted",
    "Indirect Bidders Accepted",
]


def _security_type(record: pd.DataFrame) -> pd.Series:
    """
    The kind of security: Bill, Cash Management Bill, Note, Bond, TIPS or FRN. The Treasury
    files inflation-protected securities and floating rate notes under Note and Bond, with a
    flag for each.
    """
    security_type = record["security_type"].astype("string")
    flags = {
        "cash_management_bill_cmb": "Cash Management Bill",
        "inflation_index_security": "TIPS",
        "floating_rate": "FRN",
    }
    for field, name in flags.items():
        if field in record:
            security_type = security_type.mask(record[field].eq("Yes"), name)
    return security_type


def _format_auctions(frame: pd.DataFrame, description: str) -> pd.DataFrame:
    """
    Gives the auctions as published, with the Fiscal Data API's field names, the names,
    units and types of FIELDS: the kind of security, rates as decimals and amounts in dollars.

    Args:
        frame (pd.DataFrame): One row per auction with the fields as published, missing
            values as NA.
        description (str): What the auctions are, used when a field is missing.

    Returns:
        pd.DataFrame: One row per auction with the fields in FIELDS.
    """
    require_columns(frame, {"auction_date", "security_type", "cusip"}, description)
    frame = frame.assign(security_type=_security_type(frame))

    frame = frame.reindex(columns=list(FIELDS)).rename(columns=FIELDS)
    for column in PERCENT_FIELDS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") / 100
    for column in [*AMOUNT_FIELDS, "Bid-to-Cover Ratio"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.reset_index(drop=True)


def _get_year(year: int) -> pd.DataFrame:
    """
    Retrieves the auctions of one year. A past year no longer changes once its results are
    published, so it is cached under its own entry and only the current year is requested
    again.

    Args:
        year (int): The year to retrieve.

    Returns:
        pd.DataFrame: One row per auction with the fields in FIELDS.
    """
    description = f"{year} Treasury auction results"

    def fetch() -> pd.DataFrame:
        records: list[dict] = []
        page = 1
        while True:
            query = urlencode(
                {
                    "filter": f"auction_date:gte:{year}-01-01,auction_date:lte:{year}-12-31",
                    "sort": "auction_date",
                    "page[size]": PAGE_SIZE,
                    "page[number]": page,
                }
            )
            response = get_request(f"{AUCTIONS_URL}?{query}", timeout=60).json()
            data = response.get("data", [])
            records.extend(data)
            total_pages = int(response.get("meta", {}).get("total-pages", 1) or 1)
            if page >= total_pages or not data:
                break
            page += 1

        if not records:
            return pd.DataFrame()

        return _format_auctions(
            pd.DataFrame(records).replace("null", pd.NA), description
        )

    return collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset="auctions" if year == datetime.now().year else "auctions_year",
        entity=str(year),
        fetch=fetch,
        description=description,
        expect_empty=True,
    )


def _get_recent_auctions(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the auctions the Fiscal Data API has not published the results of yet from
    TreasuryDirect, which publishes the same results of the Treasury as soon as an auction
    closes. When TreasuryDirect cannot be reached either, that is logged as a warning that
    qualifies the answer.

    Args:
        start_date (str): The first auction date (YYYY-MM-DD).
        end_date (str): The last auction date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: One row per auction with the fields in FIELDS, empty when there is
        none or TreasuryDirect cannot be reached.
    """
    description = f"Treasury auction results from {start_date} to {end_date}"
    failures: dict[str, str] = {}

    try:
        results = treasurydirect_model.get_auction_results(
            start_date, end_date, failures
        )
    except ValueError as error:
        failures["format"] = str(error)
        results = pd.DataFrame()

    if failures:
        logger.warning(
            "No Treasury auction data is available for %s to %s: the Fiscal Data API has not "
            "published these auctions yet and TreasuryDirect could not be used (%s).",
            start_date,
            end_date,
            "; ".join(failures.values()),
            extra=QUALIFIES_ANSWER,
        )
        return pd.DataFrame(columns=list(FIELDS.values()))

    if results.empty:
        return pd.DataFrame(columns=list(FIELDS.values()))

    return _format_auctions(results, description)


def get_treasury_auctions(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Retrieves the US Treasury auctions (bills, notes, bonds, TIPS and floating rate notes)
    held between two dates from the Treasury's Fiscal Data API, one request per year.
    Auctions that are announced but not yet held have no results.

    The Fiscal Data API publishes the results some days after an auction, and at times
    stops adding them for weeks. The auctions after the last one it has results for come
    from TreasuryDirect, the Treasury's auction service the Fiscal Data API takes them from,
    with the same fields, units and spelling. An auction both have keeps the Fiscal Data
    API's row, unless only TreasuryDirect has its results.

    Args:
        start_date (str): The first auction date (YYYY-MM-DD).
        end_date (str): The last auction date (YYYY-MM-DD).

    Returns:
        pd.DataFrame: One row per auction with the fields in FIELDS, sorted by auction date;
        rates as decimals and amounts in dollars.
    """
    current_year = datetime.now().year
    years = list(
        range(
            max(FIRST_YEAR, int(start_date[:4])),
            min(current_year, int(end_date[:4])) + 1,
        )
    )
    if not years:
        return pd.DataFrame(columns=list(FIELDS.values()))

    frames = [
        frame
        for frame in helpers.run_in_parallel(_get_year, [(year,) for year in years])
        if not frame.empty
    ]

    # The auctions after the last one with results, in the years retrieved, which covers
    # both the auctions the Fiscal Data API lists without results and those it lacks.
    published = [
        frame.loc[frame["Total Accepted"].notna(), "Auction Date"].max()
        for frame in frames
        if frame["Total Accepted"].notna().any()
    ]
    recent_start = (
        max(
            start_date,
            (date.fromisoformat(max(published)) + timedelta(days=1)).isoformat(),
        )
        if published
        else start_date
    )
    if recent_start <= end_date:
        recent = _get_recent_auctions(recent_start, end_date)
        if not recent.empty:
            frames.append(recent)

    if not frames:
        return pd.DataFrame(columns=list(FIELDS.values()))

    auctions = pd.concat(frames, ignore_index=True)
    dates = auctions["Auction Date"].astype(str)
    auctions = auctions[(dates >= start_date) & (dates <= end_date)]

    # Rows with results come first, the Fiscal Data API's before TreasuryDirect's, so the
    # one kept of an auction both list is the Fiscal Data API's unless only TreasuryDirect
    # has its results.
    auctions = (
        auctions.sort_values(
            "Total Accepted", key=lambda values: values.isna(), kind="stable"
        )
        .drop_duplicates(subset=["CUSIP", "Auction Date"])
        .sort_index()
    )
    return auctions.sort_values("Auction Date", kind="stable").reset_index(drop=True)


# The operating cash balance of the Daily Treasury Statement (DTS): the Treasury's cash in
# its account at the Federal Reserve, every business day from October 2005, in millions of
# dollars. A work of the US government (public domain): https://fiscaldata.treasury.gov/about-us/
OPERATING_CASH_BALANCE_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/"
    "operating_cash_balance"
)
OPERATING_CASH_BALANCE_PAGE_SIZE = 10000

# The line of the account's closing balance, which the statement renamed twice: the
# "Federal Reserve Account" until September 2021, the "Treasury General Account (TGA)"
# until April 2022 and its "Closing Balance" since, which carries the amount in the
# opening balance field (the table lists the opening balance, deposits, withdrawals and
# closing balance as rows with one amount each).
CLOSING_BALANCE_ACCOUNTS = {
    "Federal Reserve Account": "close_today_bal",
    "Treasury General Account (TGA)": "close_today_bal",
    "Treasury General Account (TGA) Closing Balance": "open_today_bal",
}


def get_treasury_general_account() -> pd.DataFrame:
    """
    Retrieves the closing balance of the Treasury General Account (TGA), the US Treasury's
    cash account at the Federal Reserve, every business day from October 2005 from the
    Daily Treasury Statement.

    Returns:
        pd.DataFrame: The balance in millions of US dollars, indexed by day with a single
        "Treasury General Account" column.

    Raises:
        ValueError: When the statement has none of the closing balance lines, which means
            its layout changed.
    """
    description = "Treasury General Account"

    def fetch() -> pd.DataFrame:
        records: list[dict] = []
        page = 1
        while True:
            # The account names hold parentheses, which the API's "in" filter does not
            # take, so every line is requested and the closing balances kept here.
            query = urlencode(
                {
                    "fields": "record_date,account_type,close_today_bal,open_today_bal",
                    "sort": "record_date",
                    "page[size]": OPERATING_CASH_BALANCE_PAGE_SIZE,
                    "page[number]": page,
                }
            )
            response = get_request(
                f"{OPERATING_CASH_BALANCE_URL}?{query}", timeout=120
            ).json()
            data = response.get("data", [])
            records.extend(data)
            total_pages = int(response.get("meta", {}).get("total-pages", 1) or 1)
            if page >= total_pages or not data:
                break
            page += 1

        frame = pd.DataFrame(records)
        require_columns(
            frame,
            {"record_date", "account_type", "close_today_bal", "open_today_bal"},
            description,
        )
        frame = frame[frame["account_type"].isin(CLOSING_BALANCE_ACCOUNTS)]

        if frame.empty:
            raise ValueError(
                f"The Daily Treasury Statement has no closing balance line for the {description}, "
                "which means its layout changed."
            )

        in_closing_field = (
            frame["account_type"].map(CLOSING_BALANCE_ACCOUNTS).eq("close_today_bal")
        )
        balance = pd.Series(
            pd.to_numeric(
                frame["close_today_bal"].where(
                    in_closing_field, frame["open_today_bal"]
                ),
                errors="coerce",
            ).to_numpy(),
            index=pd.PeriodIndex(pd.to_datetime(frame["record_date"]), freq="D"),
        )
        balance = balance[~balance.index.duplicated(keep="last")].dropna().sort_index()
        balance.index.name = None

        return balance.to_frame(name="Treasury General Account")

    return collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset="operating_cash_balance",
        entity="treasury_general_account",
        fetch=fetch,
        description=description,
    )
