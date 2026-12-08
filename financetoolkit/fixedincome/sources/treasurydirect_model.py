"""TreasuryDirect FedInvest Price and Security Model"""

__docformat__ = "google"

import re
from datetime import date, datetime, timedelta
from html import unescape

import pandas as pd
import requests

from financetoolkit.cache import policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.error_model import check_option
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request
from financetoolkit.utilities.sources_model import record_url

logger = logger_model.get_logger()

# The Bureau of the Fiscal Service publishes a price for every marketable Treasury each
# business day on its FedInvest page, without an API key: one form per date, which answers
# with a table of the securities.
PRICES_URL = "https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate"

# The columns of the price table, with the names the Finance Toolkit gives them.
COLUMNS = [
    "CUSIP",
    "Security Type",
    "Coupon",
    "Maturity",
    "Call Date",
    "Buy",
    "Sell",
    "End of Day",
]
SECURITY_TYPES = {
    "MARKET BASED BILL": "Bill",
    "MARKET BASED NOTE": "Note",
    "MARKET BASED BOND": "Bond",
    "MARKET BASED FRN": "FRN",
    "TIPS": "TIPS",
}

# The prices of a day are published in the afternoon and completed with the end-of-day
# price the next business day, so a weekend or holiday is skipped by trying the days
# before it.
LOOKBACK_DAYS = 7

# TreasuryDirect's securities service lists every auction of a kind of security since 1979,
# reopenings included, with the terms of the security: the spread of a floating rate note,
# the reference CPI of a TIPS's dated date, the original term of a note and the high rate of
# a bill. One request answers for a kind (and term), without an API key.
SECURITIES_URL = "https://www.treasurydirect.gov/TA_WS/securities/search"

# The kinds of security the service is asked for, as it names them.
AUCTIONED_TYPES = ("Bill", "Note", "Bond", "TIPS", "FRN")

# The results of an auction, with the names the Fiscal Data API's auctions dataset gives the
# same fields, so that both sources of the Treasury's auction results read alike. The amounts
# are the competitive awards per class of bidder and the totals over every bidder, the Federal
# Reserve included, as in the auctions dataset.
AUCTION_RESULT_FIELDS = {
    "competitiveAuctionCloseDate": "auction_date",
    "securityType": "security_type",
    "securityTerm": "security_term",
    "cusip": "cusip",
    "issueDate": "issue_date",
    "maturityDate": "maturity_date",
    "reopening": "reopening",
    "interestRate": "int_rate",
    "highYield": "high_yield",
    "investmentRate": "high_investment_rate",
    "highRate": "high_discnt_rate",
    "bidToCoverRatio": "bid_to_cover_ratio",
    "offeringAmount": "offering_amt",
    "grandTotalParRecognized": "total_tendered",
    "grandTotalParAwarded": "total_accepted",
    "primaryDealersCompetitiveParAwarded": "primary_dealer_accepted",
    "directBiddersCompetitiveParAwarded": "direct_bidder_accepted",
    "indirectBiddersCompetitiveParAwarded": "indirect_bidder_accepted",
    "cashManagementBill": "cash_management_bill_cmb",
    "inflationProtected": "inflation_index_security",
    "floatingRate": "floating_rate",
}

# The search selects auctions by issue date, which follows the auction by at most 16 days
# (a bond or TIPS settled mid-month) since 1979, so the issue dates asked for run a month past
# the last auction date.
ISSUE_LAG_DAYS = 31

ROW = re.compile(r"<tr>(.*?)</tr>", re.S)
CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
TOKEN = re.compile(r'name="_csrf"\s+value="([^"]+)"')


def _parse_prices(html: str) -> pd.DataFrame:
    """
    Reads the price table of the FedInvest page.

    Args:
        html (str): The page.

    Returns:
        pd.DataFrame: One row per security with the columns in COLUMNS, empty for a day
        without prices.
    """
    rows = []
    for row in ROW.findall(html):
        cells = [
            unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in CELL.findall(row)
        ]
        if len(cells) == len(COLUMNS):
            rows.append(cells)

    if not rows:
        return pd.DataFrame(columns=COLUMNS)

    prices = pd.DataFrame(rows, columns=COLUMNS)
    require_columns(prices, set(COLUMNS), "FedInvest Treasury prices")

    prices["Security Type"] = prices["Security Type"].map(
        lambda value: SECURITY_TYPES.get(value.upper(), value.title())
    )
    prices["Coupon"] = (
        pd.to_numeric(prices["Coupon"].str.rstrip("%"), errors="coerce") / 100
    )
    for column in ["Maturity", "Call Date"]:
        prices[column] = pd.to_datetime(
            prices[column], format="%m/%d/%Y", errors="coerce"
        )
    for column in ["Buy", "Sell", "End of Day"]:
        # The page shows 0 for a price that is not (yet) published.
        prices[column] = pd.to_numeric(prices[column], errors="coerce").where(
            lambda values: values > 0
        )

    return prices


def _get_day(price_date: date) -> pd.DataFrame:
    """
    Retrieves the prices of one day. A day whose end-of-day prices are published no longer
    changes, so it is cached for good; a day still waiting for them is asked for again
    after an hour.

    Args:
        price_date (date): The day.

    Returns:
        pd.DataFrame: The prices of the day, see _parse_prices.
    """

    def fetch() -> pd.DataFrame:
        # The form carries a token tied to the session, so the page is opened first and
        # the form sent with the token, as a browser does. The Finance Toolkit names
        # itself in the User-Agent.
        with requests.Session() as session:
            page = session.get(PRICES_URL, headers=TOOLKIT_HEADERS, timeout=60)
            page.raise_for_status()
            token = TOKEN.search(page.text)
            if not token:
                raise ValueError(
                    "The FedInvest price page no longer has the form the Treasury prices are "
                    "requested with."
                )
            response = session.post(
                PRICES_URL,
                data={
                    "priceDate": price_date.isoformat(),
                    "_csrf": token.group(1),
                    "submit": "Show Prices",
                },
                headers=TOOLKIT_HEADERS,
                timeout=60,
            )
            response.raise_for_status()
            record_url(PRICES_URL)
        return _parse_prices(response.text)

    cache = get_active_cache()
    entity = price_date.isoformat()

    if cache is not None:
        final = cache.get(
            source=policy_model.US_TREASURY,
            dataset="fedinvest_prices_final",
            entity=entity,
        )
        if final is not None:
            return final

    prices = collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset="fedinvest_prices",
        entity=entity,
        fetch=fetch,
        description=f"Treasury prices of {price_date}",
        expect_empty=True,
    )

    # Once the end-of-day prices are in, the day no longer changes and is kept for good.
    if cache is not None and not prices.empty and prices["End of Day"].notna().any():
        cache.set(
            source=policy_model.US_TREASURY,
            dataset="fedinvest_prices_final",
            entity=entity,
            data=prices,
        )

    return prices


def get_treasury_prices(price_date: str | None = None) -> tuple[pd.DataFrame, date]:
    """
    Retrieves the prices of every marketable Treasury (bills, notes, bonds, TIPS and floating
    rate notes) on a day, or on the last business day before it that has prices.

    The price is the end-of-day price, or before that is published (the next business day)
    the Sell price, the bid. Both are clean prices per 100 of par; TIPS are priced per 100 of
    inflation-adjusted principal.

    Args:
        price_date (str | None): The day (YYYY-MM-DD). Defaults to None, today.

    Returns:
        tuple[pd.DataFrame, date]: One row per security with its CUSIP, Security Type,
        Coupon (decimal), Maturity, Call Date and Price, and the day the prices are from.

    Raises:
        ValueError: When no day in the week up to price_date has prices.
    """
    day = (
        datetime.strptime(price_date, "%Y-%m-%d").date()
        if price_date
        else datetime.now().date()
    )

    for offset in range(LOOKBACK_DAYS + 1):
        candidate = day - timedelta(days=offset)
        if candidate.weekday() >= 5:  # noqa: PLR2004
            continue

        prices = _get_day(candidate)
        if prices.empty:
            continue

        prices = prices.assign(Price=prices["End of Day"].fillna(prices["Sell"]))
        return (
            prices.drop(columns=["Buy", "Sell", "End of Day"]).dropna(subset=["Price"]),
            candidate,
        )

    raise ValueError(
        f"FedInvest has no Treasury prices for {day} or the {LOOKBACK_DAYS} days before it."
    )


def _date(value: str | None) -> date | None:
    """The date of a TreasuryDirect timestamp ("2026-07-31T00:00:00"), None when empty."""
    return date.fromisoformat(value[:10]) if value else None


def _number(value: str | None) -> float:
    """A number TreasuryDirect publishes as text, NaN when empty."""
    try:
        return float(value) if value not in (None, "") else float("nan")
    except ValueError:
        return float("nan")


def get_auctioned_securities(
    security_type: str, security_term: str | None = None
) -> pd.DataFrame:
    """
    Retrieves every auction of a kind of Treasury security from TreasuryDirect's securities
    service, with the terms that do not show in the daily prices: the dated date, the
    original term, the spread of a floating rate note, the reference CPI of the dated date
    of a TIPS and the high rate of a bill. The answer changes with each auction, so it is
    cached for a day.

    Args:
        security_type (str): "Bill", "Note", "Bond", "TIPS" or "FRN". The service files TIPS
            and floating rate notes apart from the other notes and bonds.
        security_term (str | None): The term of the auction as the Treasury writes it, such
            as "13-Week" or "5-Year" (an original issue; a reopening has the remaining term,
            such as "4-Year 10-Month"). Defaults to None, every term.

    Returns:
        pd.DataFrame: One row per auction with the CUSIP, Security Term, Original Security
        Term, Reopening (bool), Auction Date, Issue Date, Dated Date (the original dated date),
        Maturity Date, Days to Maturity, Interest Rate, Spread and High Rate (decimals) and
        the Reference CPI on the Dated Date, sorted by auction date.

    Raises:
        ValueError: When the security type is unknown or the answer has no auctions.
    """
    check_option("security_type", security_type, AUCTIONED_TYPES)
    query = f"?format=json&type={security_type}"
    if security_term:
        query += f"&securityTerm={security_term}"
    description = (
        f"TreasuryDirect {security_term or ''} {security_type} auctions".replace(
            "  ", " "
        )
    )

    def fetch() -> pd.DataFrame:
        records = get_request(
            f"{SECURITIES_URL}{query}", timeout=120, extra_headers=TOOLKIT_HEADERS
        ).json()
        if not isinstance(records, list) or not records:
            raise ValueError(f"The {description} came back without auctions.")
        record_url(SECURITIES_URL)

        rows = [
            {
                "CUSIP": record.get("cusip"),
                "Security Term": record.get("securityTerm"),
                "Original Security Term": record.get("originalSecurityTerm")
                or record.get("securityTerm"),
                "Reopening": record.get("reopening") == "Yes",
                # The auction date is the close of competitive bidding.
                "Auction Date": _date(record.get("competitiveAuctionCloseDate")),
                "Issue Date": _date(record.get("issueDate")),
                # A reopening carries the dated date of the original issue.
                "Dated Date": _date(record.get("originalDatedDate"))
                or _date(record.get("datedDate"))
                or _date(record.get("issueDate")),
                "Maturity Date": _date(record.get("maturityDate")),
                "Days to Maturity": _number(record.get("daysIssueToMaturity")),
                "Interest Rate": _number(record.get("interestRate")) / 100,
                "Spread": _number(record.get("spread")) / 100,
                "High Rate": _number(record.get("highRate")) / 100,
                "Reference CPI on Dated Date": _number(
                    record.get("referenceCpiOnOriginalDatedDate")
                ),
                "Cash Management Bill": record.get("cashManagementBill") == "Yes",
            }
            for record in records
        ]
        auctions = pd.DataFrame(rows)
        require_columns(auctions, {"CUSIP", "Auction Date"}, description)

        return auctions.sort_values(
            ["Auction Date", "CUSIP"], kind="stable", na_position="last"
        ).reset_index(drop=True)

    return collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset="securities",
        entity=f"{security_type}:{security_term or 'all'}",
        fetch=fetch,
        description=description,
    )


def get_auction_results(
    start_date: str, end_date: str, failures: dict[str, str] | None = None
) -> pd.DataFrame:
    """
    Retrieves the Treasury auctions held between two dates, with their results, from
    TreasuryDirect's securities service, which publishes an auction's results as soon as it
    closes. Auctions that are announced but not yet held have no results. The answer changes
    with each auction, so it is cached for a day.

    Args:
        start_date (str): The first auction date (YYYY-MM-DD).
        end_date (str): The last auction date (YYYY-MM-DD).
        failures (dict[str, str] | None): Where a failed request is recorded instead of
            logged, with its reason (such as "USTreasury answered HTTP 500"), for a caller
            that reports it with what it returns instead. Defaults to None.

    Returns:
        pd.DataFrame: One row per auction with the fields of AUCTION_RESULT_FIELDS under the
        names the Fiscal Data API gives them, as published (text, rates in percent, dates as
        YYYY-MM-DD), empty when no auction falls between the dates.

    Raises:
        ValueError: When the answer is not a list of auctions, which means the service
            changed its format.
    """
    issued_until = (
        date.fromisoformat(end_date) + timedelta(days=ISSUE_LAG_DAYS)
    ).isoformat()
    query = f"?format=json&startDate={start_date}&endDate={issued_until}"
    description = f"TreasuryDirect auction results from {start_date} to {end_date}"

    def fetch() -> pd.DataFrame:
        records = get_request(
            f"{SECURITIES_URL}{query}", timeout=120, extra_headers=TOOLKIT_HEADERS
        ).json()
        if not isinstance(records, list):
            raise ValueError(f"The {description} came back without a list of auctions.")
        if not records:
            return pd.DataFrame(columns=list(AUCTION_RESULT_FIELDS.values()))

        frame = pd.DataFrame(records)
        require_columns(frame, set(AUCTION_RESULT_FIELDS), description)
        frame = frame[list(AUCTION_RESULT_FIELDS)].rename(columns=AUCTION_RESULT_FIELDS)
        frame = frame.replace("", pd.NA)
        for column in ["auction_date", "issue_date", "maturity_date"]:
            frame[column] = frame[column].str[:10]

        auction_dates = frame["auction_date"].astype(str)
        return frame[
            (auction_dates >= start_date) & (auction_dates <= end_date)
        ].reset_index(drop=True)

    return collect_cached_data(
        source=policy_model.US_TREASURY,
        dataset="securities",
        entity=f"auctions:{start_date}:{end_date}",
        fetch=fetch,
        description=description,
        expect_empty=True,
        failures=failures,
    )
