"""Damodaran Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.economics import helpers as economics_helpers
from financetoolkit.models.valuation import damodaran_model


def industry_sheet(total_label: str = "Total Market") -> pd.DataFrame:
    """An "Industry Averages" worksheet in Damodaran's layout, read without a header."""
    rows = [
        ["Date updated:", "2026-01-05", None, None, None, None, None, None],
        [
            "What is this data?",
            "Enterprise value multiples",
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        [None, None, "Only positive EBITDA firms", None, "All firms", None, None, None],
        [
            "Industry Name",
            "Number of firms",
            "EV/EBITDA ",
            "EV/EBIT",
            "EV/EBITDA",
            "Average correlation with the market",
            2023.0,
            "Average (2022-2026)",
        ],
        ["Advertising", 52, 12.0, 20.9, 15.1, 0.21, 1.1, 1.2],
        ["Semiconductor", 66, 30.5, 40.2, 31.0, 0.35, 1.4, 1.5],
        [None, None, None, None, None, None, None, None],
        [total_label, 5994, 14.0, 22.0, 16.0, 0.30, 0.9, 0.8],
    ]
    return pd.DataFrame(rows)


def test_the_industry_sheet_is_read_from_its_header_row():
    data = damodaran_model.parse_industry_sheet(industry_sheet())

    assert data.index.tolist() == ["Advertising", "Semiconductor", "Total Market"]
    assert data.loc["Semiconductor", "Number of Firms"] == 66
    assert data.loc["Advertising", "Average correlation with the market"] == 0.21


def test_columns_that_share_a_name_carry_their_group():
    data = damodaran_model.parse_industry_sheet(industry_sheet())

    assert data.loc["Semiconductor", "EV/EBITDA (Only positive EBITDA firms)"] == 30.5
    assert data.loc["Semiconductor", "EV/EBITDA (All firms)"] == 31.0
    # A name that is not shared keeps its own name.
    assert "EV/EBIT" in data.columns


def test_the_yearly_beta_history_is_left_out():
    data = damodaran_model.parse_industry_sheet(industry_sheet())

    assert "2023" not in data.columns
    assert not any(column.startswith("Average (") for column in data.columns)


def test_the_european_grand_total_is_called_the_total_market():
    data = damodaran_model.parse_industry_sheet(industry_sheet("Grand Total"))

    assert data.loc["Total Market", "EV/EBIT"] == 22.0


def test_a_sheet_without_a_header_row_means_the_layout_changed():
    sheet = pd.DataFrame([["Notes", 1.0], ["Advertising", np.nan]])

    with pytest.raises(ValueError, match="layout changed"):
        damodaran_model.parse_industry_sheet(sheet)


@pytest.mark.parametrize(
    ("dataset", "region", "file_name"),
    [
        ("betas", "United States", "betas"),
        ("betas", "Europe", "betaEurope"),
        ("cost_of_capital", "Emerging Markets", "waccemerg"),
        ("price_to_earnings", "United States", "pedata"),
        ("price_to_earnings", "Global", "peGlobal"),
        (
            "enterprise_value_multiples",
            "Australia, New Zealand and Canada",
            "vebitdaRest",
        ),
    ],
)
def test_each_dataset_and_region_has_its_own_file(dataset, region, file_name):
    assert damodaran_model.get_industry_file_name(dataset, region) == file_name


@pytest.mark.parametrize(
    ("dataset", "region"), [("wacc", "Europe"), ("betas", "Germany")]
)
def test_an_unknown_dataset_or_region_is_refused(dataset, region):
    with pytest.raises(ValueError, match="must be one of"):
        damodaran_model.get_industry_file_name(dataset, region)


def company_sheet() -> pd.DataFrame:
    """The "By company name" worksheet of Damodaran's company list, read with its header."""
    return pd.DataFrame(
        {
            "Company Name": [
                "ASML Holding N.V. (ENXTAM:ASML)",
                "Apple Inc. (NasdaqGS:AAPL)",
                "Tencent Holdings Limited (SEHK:700)",
                "Berkshire Hathaway Inc. (NYSE:BRK.A)",
            ],
            "Exchange:Ticker": [
                "ENXTAM:ASML",
                "NasdaqGS:AAPL",
                "SEHK:700",
                "NYSE:BRK.A",
            ],
            "Industry Group": [
                "Semiconductor Equip",
                "Computers/Peripherals",
                "Software (Entertainment)",
                "Diversified",
            ],
            "Primary Sector": ["IT", "IT", "Communication", "Financials"],
            "SIC Code": [3559, 3571, 7372, 6331],
            "Country": ["Netherlands", "United States", "China", "United States"],
            "Broad Group": [
                "Developed Europe",
                "United States",
                "Emerging Markets",
                "United States",
            ],
            "Sub Group": ["EU & Environs", "United States", "China", "United States"],
        }
    )


def test_the_company_list_maps_each_company_to_its_industry_region():
    companies = damodaran_model.parse_company_list(company_sheet())

    assert companies.loc["ENXTAM:ASML", "Region"] == "Europe"
    assert companies.loc["SEHK:700", "Region"] == "China"
    assert companies.loc["NasdaqGS:AAPL", "Industry"] == "Computers/Peripherals"
    assert companies.loc["ENXTAM:ASML", "Company Name"] == "asml"
    with pytest.raises(ValueError, match="layout changed"):
        damodaran_model.parse_company_list(company_sheet().drop(columns="Sub Group"))


@pytest.mark.parametrize(
    "ticker, listing",
    [
        ("ASML.AS", "ENXTAM:ASML"),
        ("0700.HK", "SEHK:700"),
        ("005930.KS", "KOSE:A005930"),
        ("BRK-B", "NYSE:BRK.B"),
        ("NOVO-B.CO", "CPSE:NOVO B"),
    ],
)
def test_tickers_become_capital_iq_listings(ticker, listing):
    assert listing in damodaran_model.get_company_listing_codes(ticker)


@pytest.mark.parametrize("ticker", ["BRK.B", "BRK/B", "brk-b"])
def test_a_share_class_has_its_listing_however_it_is_written(ticker):
    assert "NYSE:BRK.B" in damodaran_model.get_company_listing_codes(ticker)


def test_a_company_is_found_by_listing_or_unique_name():
    companies = damodaran_model.parse_company_list(company_sheet())

    assert damodaran_model.find_company("ASML.AS", None, companies)["Industry"] == (
        "Semiconductor Equip"
    )
    # The class B shares are not in the list, the company is, by its name.
    berkshire = damodaran_model.find_company(
        "BRK-B", "Berkshire Hathaway Inc.", companies
    )
    assert berkshire["Industry"] == "Diversified"
    assert damodaran_model.find_company("BRK-B", None, companies) is None
    assert damodaran_model.find_company("XYZ.ZZ", "Unknown plc", companies) is None


def betas_sheet(header: str, column: str, date: str | None) -> pd.DataFrame:
    """A betas worksheet in the layout of one of Damodaran's years, read without a header."""
    rows = [
        ["Date updated:", date] if date else ["Created by:", "Aswath Damodaran"],
        ["What is this data?", "Beta, Unlevered beta and other risk measures"],
        [header, "Number of firms", "Beta", column, "HiLo Risk"],
        ["Advertising", 52, 1.18, 0.8264, 0.69],
        ["Semiconductor", 66, 1.40, 1.3000, 0.55],
        [None, None, None, None, None],
        ["Total Market", 5994, 1.0, 0.9000, 0.60],
    ]
    return pd.DataFrame([row + [None] * (5 - len(row)) for row in rows])


@pytest.mark.parametrize(
    ("header", "column", "date", "published"),
    [
        ("Industry Name", "Unlevered beta corrected for cash", "2025-01-05", 2025.0),
        ("Industry", "Unlevered beta corrected for cash", "2015-01-05", 2015.0),
        ("Induistry Name", "Unlevered beta corrected for cash", "2019-01-05", 2019.0),
        ("Industry Name", "Unlevered Beta corrected for cash", None, np.nan),
    ],
)
def test_the_industry_betas_of_every_year_are_read(header, column, date, published):
    explanations = pd.DataFrame([["Variable", "Explanation"], ["Beta", "Average"]])
    betas = damodaran_model.parse_industry_betas(
        {
            "Explanations & FAQ": explanations,
            "Industry Averages": betas_sheet(header, column, date),
        }
    )

    assert betas.index.tolist() == ["Advertising", "Semiconductor", "Total Market"]
    assert betas.loc["Advertising", "Unlevered beta corrected for cash"] == 0.8264
    assert betas["Year Published"].iloc[0] == pytest.approx(published, nan_ok=True)


def test_a_betas_workbook_without_the_column_is_empty():
    sheet = betas_sheet("Industry Name", "Unlevered Beta", None)

    assert damodaran_model.parse_industry_betas({"Sheet1": sheet}).empty


@pytest.mark.parametrize(
    ("region", "year", "url"),
    [
        ("United States", None, "pc/datasets/betas.xls"),
        ("United States", 2025, "pc/archives/betas24.xls"),
        ("United States", 2000, "pc/archives/betas99.xls"),
        ("Europe", 2012, "pc/archives/betaEurope11.xls"),
        ("Australia, New Zealand and Canada", 2020, "pc/archives/betaRest19.xls"),
    ],
)
def test_the_betas_of_a_year_come_from_its_archive_file(monkeypatch, region, year, url):
    requested = []

    class Response:
        content = b""

    monkeypatch.setattr(
        damodaran_model,
        "get_request",
        lambda request_url, timeout: requested.append(request_url) or Response(),
    )
    monkeypatch.setattr(
        damodaran_model,
        "read_excel",
        lambda content, description, **kwargs: {
            "Sheet1": betas_sheet(
                "Industry Name", "Unlevered beta corrected for cash", None
            )
        },
    )
    # Nothing is read from a cache another test filled.
    monkeypatch.setattr(economics_helpers, "get_active_cache", lambda: None)

    betas = damodaran_model.get_industry_betas(region, year)

    assert requested == [f"https://pages.stern.nyu.edu/~adamodar/{url}"]
    # An archive file without a date counts as published in the January of the year asked for.
    assert betas["Year Published"].iloc[0] == pytest.approx(
        np.nan if year is None else year, nan_ok=True
    )


def test_years_before_the_archive_are_not_requested(monkeypatch):
    monkeypatch.setattr(
        damodaran_model,
        "get_request",
        lambda url, timeout: pytest.fail(f"{url} is requested"),
    )

    assert damodaran_model.get_industry_betas("United States", 1999).empty
    assert damodaran_model.get_industry_betas("Japan", 2011).empty
