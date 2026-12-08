"""US Treasury Fiscal Data Auction Model Tests"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import requests

from financetoolkit.cache.cache_controller import clear_active_cache
from financetoolkit.fixedincome.sources import fiscaldata_model, treasurydirect_model
from financetoolkit.mcp_server.registry.diagnostics_model import MISSING_DATA_PATTERN

DATASETS = Path(__file__).resolve().parents[1] / "datasets"


@pytest.fixture(autouse=True)
def isolate_from_the_active_cache():
    """Start every test without an active cache, so the fake responses are used."""
    clear_active_cache()
    yield
    clear_active_cache()


class FakeResponse:
    """The parts of a requests.Response the model uses."""

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def auction(date, security_type="Note", term="10-Year", **fields):
    record = {
        "auction_date": date,
        "security_type": security_type,
        "security_term": term,
        "cusip": f"CUSIP{date}",
        "issue_date": date,
        "maturity_date": "2036-08-15",
        "reopening": "No",
        "int_rate": "4.250",
        "high_yield": "4.312",
        "high_investment_rate": "null",
        "high_discnt_rate": "null",
        "bid_to_cover_ratio": "2.45",
        "offering_amt": "42000000000",
        "total_tendered": "102900000000",
        "total_accepted": "42000000000",
        "primary_dealer_accepted": "5000000000",
        "direct_bidder_accepted": "8000000000",
        "indirect_bidder_accepted": "27000000000",
        "inflation_index_security": "No",
        "floating_rate": "No",
        "cash_management_bill_cmb": "No",
    }
    record.update(fields)
    return record


def test_auctions_are_converted_and_classified(monkeypatch):
    year = datetime.now().year
    records = [
        auction(f"{year}-01-08"),
        auction(f"{year}-01-15", "Note", "10-Year", inflation_index_security="Yes"),
        auction(
            f"{year}-01-22", "Note", "2-Year", floating_rate="Yes", high_yield="null"
        ),
        auction(
            f"{year}-01-29",
            "Bill",
            "6-Week",
            cash_management_bill_cmb="Yes",
            int_rate="null",
            high_yield="null",
            high_investment_rate="4.132",
            high_discnt_rate="4.050",
        ),
        auction(f"{year}-02-05", bid_to_cover_ratio="null", total_accepted="null"),
    ]
    requests = []

    def fake_request(url, timeout):
        requests.append(url)
        page = 1 if "page%5Bnumber%5D=1" in url else 2
        data = records[:3] if page == 1 else records[3:]
        return FakeResponse({"data": data, "meta": {"total-pages": 2}})

    monkeypatch.setattr(fiscaldata_model, "get_request", fake_request)
    monkeypatch.setattr(
        treasurydirect_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse([]),
    )

    auctions = fiscaldata_model.get_treasury_auctions(f"{year}-01-01", f"{year}-01-31")

    # Two pages were requested, and the auction after the end date is left out.
    assert len(requests) == 2
    assert list(auctions["Auction Date"]) == [
        f"{year}-01-08",
        f"{year}-01-15",
        f"{year}-01-22",
        f"{year}-01-29",
    ]
    assert list(auctions["Security Type"]) == [
        "Note",
        "TIPS",
        "FRN",
        "Cash Management Bill",
    ]
    assert auctions.loc[0, "High Yield"] == pytest.approx(0.04312)
    assert auctions.loc[0, "Coupon Rate"] == pytest.approx(0.0425)
    assert auctions.loc[0, "Offering Amount"] == 42_000_000_000
    assert pd.isna(auctions.loc[2, "High Yield"])
    assert auctions.loc[3, "High Investment Rate"] == pytest.approx(0.04132)


def test_years_without_auctions(monkeypatch):
    monkeypatch.setattr(
        fiscaldata_model,
        "get_request",
        lambda url, timeout: FakeResponse({"data": [], "meta": {"total-pages": 0}}),
    )
    monkeypatch.setattr(
        treasurydirect_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse([]),
    )

    assert fiscaldata_model.get_treasury_auctions("1950-01-01", "1960-12-31").empty
    assert fiscaldata_model.get_treasury_auctions("1979-01-01", "1979-12-31").empty


# Real records of the same auctions from both sources, from September and October 2026:
# a TIPS, a floating rate note, a note, a bond reopening and two bills with their results in
# both, a 5-year TIPS the Fiscal Data API lists without results and a cash management bill
# only TreasuryDirect lists.
FISCALDATA_RECORDS = json.loads(
    (DATASETS / "treasury_auctions_fiscaldata.json").read_text()
)
TREASURYDIRECT_RECORDS = json.loads(
    (DATASETS / "treasury_auctions_treasurydirect.json").read_text()
)


def fiscaldata_answer(url, timeout):
    return FakeResponse({"data": FISCALDATA_RECORDS, "meta": {"total-pages": 1}})


def test_both_sources_give_the_same_auctions(monkeypatch):
    monkeypatch.setattr(
        treasurydirect_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse(TREASURYDIRECT_RECORDS),
    )

    fiscaldata = fiscaldata_model._format_auctions(
        pd.DataFrame(FISCALDATA_RECORDS).replace("null", pd.NA), "Fiscal Data"
    )
    fiscaldata = fiscaldata[fiscaldata["Total Accepted"].notna()]
    treasurydirect = fiscaldata_model._format_auctions(
        treasurydirect_model.get_auction_results("2026-09-01", "2026-10-31"),
        "TreasuryDirect",
    )
    treasurydirect = (
        treasurydirect.set_index(["CUSIP", "Auction Date"])
        .loc[fiscaldata.set_index(["CUSIP", "Auction Date"]).index]
        .reset_index()[fiscaldata.columns]
    )

    # Every field of the six auctions with results in both matches, in name, unit and spelling.
    assert len(fiscaldata) == 6
    assert set(fiscaldata["Security Type"]) == {"TIPS", "FRN", "Note", "Bond", "Bill"}
    pd.testing.assert_frame_equal(
        treasurydirect.reset_index(drop=True),
        fiscaldata.reset_index(drop=True),
        check_dtype=False,
    )


def test_recent_auctions_come_from_treasurydirect(monkeypatch):
    requested = []

    def treasurydirect_answer(url, timeout, extra_headers):
        requested.append(url)
        return FakeResponse(TREASURYDIRECT_RECORDS)

    monkeypatch.setattr(fiscaldata_model, "get_request", fiscaldata_answer)
    monkeypatch.setattr(treasurydirect_model, "get_request", treasurydirect_answer)

    auctions = fiscaldata_model.get_treasury_auctions("2026-09-01", "2026-10-31")

    # TreasuryDirect is asked for the auctions after the last one the Fiscal Data API has
    # results for, by issue date up to a month after the end date.
    assert len(requested) == 1
    assert "startDate=2026-10-16&endDate=2026-12-01" in requested[0]

    # Each auction once: the six of the Fiscal Data API, the 5-year TIPS with the results of
    # TreasuryDirect and the cash management bill only TreasuryDirect has.
    assert len(auctions) == 8
    assert not auctions.duplicated(["CUSIP", "Auction Date"]).any()
    assert list(auctions["Auction Date"]) == sorted(auctions["Auction Date"])
    tips = auctions[auctions["CUSIP"] == "91282CRR4"].iloc[0]
    assert tips["Security Type"] == "TIPS"
    assert tips["High Yield"] == pytest.approx(0.02367)
    assert tips["Bid-to-Cover Ratio"] == pytest.approx(2.41)
    assert tips["Total Accepted"] == 26_000_028_500
    bill = auctions[auctions["Auction Date"] == "2026-10-22"]
    assert "Cash Management Bill" in set(bill["Security Type"])


def test_the_fiscal_data_row_is_kept_when_both_have_results(monkeypatch):
    # TreasuryDirect answers with the 4-week bill of 2026-10-15 as well, with another rate.
    bill = next(
        record
        for record in FISCALDATA_RECORDS
        if record["auction_date"] == "2026-10-15"
    )
    other = {
        treasurydirect: bill[fiscaldata]
        for treasurydirect, fiscaldata in treasurydirect_model.AUCTION_RESULT_FIELDS.items()
    }
    other.update(competitiveAuctionCloseDate="2026-10-15T00:00:00", highRate="9.000")

    monkeypatch.setattr(fiscaldata_model, "get_request", fiscaldata_answer)
    monkeypatch.setattr(
        treasurydirect_model,
        "get_request",
        lambda url, timeout, extra_headers: FakeResponse([other]),
    )

    auctions = fiscaldata_model.get_treasury_auctions("2026-10-15", "2026-10-15")

    assert len(auctions) == 1
    assert auctions.loc[0, "High Discount Rate"] == pytest.approx(
        float(bill["high_discnt_rate"]) / 100
    )


def test_treasurydirect_failing_returns_the_fiscal_data_auctions(monkeypatch, caplog):
    def treasurydirect_down(url, timeout, extra_headers):
        response = requests.Response()
        response.status_code = 403
        raise requests.exceptions.HTTPError("403 Forbidden", response=response)

    monkeypatch.setattr(fiscaldata_model, "get_request", fiscaldata_answer)
    monkeypatch.setattr(treasurydirect_model, "get_request", treasurydirect_down)

    with caplog.at_level("WARNING"):
        auctions = fiscaldata_model.get_treasury_auctions("2026-09-01", "2026-10-31")

    # What the Fiscal Data API has, the 5-year TIPS without results, with a note.
    assert len(auctions) == len(FISCALDATA_RECORDS)
    assert pd.isna(
        auctions.loc[auctions["CUSIP"] == "91282CRR4", "Total Accepted"].iloc[0]
    )
    message = next(
        record.getMessage()
        for record in caplog.records
        if "TreasuryDirect" in record.getMessage()
    )
    assert message.startswith(
        "No Treasury auction data is available for 2026-10-16 to 2026-10-31"
    )
    assert "answered HTTP 403" in message
    assert MISSING_DATA_PATTERN.search(message)
