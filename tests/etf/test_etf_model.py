"""ETF Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.etf import etf_model


def test_concentration():
    result = etf_model.get_concentration(
        pd.Series({"A": 0.3, "B": 0.2, "C": 0.5, "D": -0.1})
    )

    assert result["Number of Holdings"] == 3  # noqa: PLR2004
    assert result["Largest Holding"] == "C"
    assert result["Herfindahl-Hirschman Index"] == pytest.approx(0.38)
    assert result["Effective Number of Holdings"] == pytest.approx(1 / 0.38)


def test_overlap_counts_the_smaller_shared_weight():
    overlap = etf_model.get_overlap(
        {"X": pd.Series({"A": 0.5, "B": 0.5}), "Y": pd.Series({"A": 0.2, "C": 0.8})}
    )

    assert overlap.loc["X", "Y"] == pytest.approx(0.2)
    assert overlap.loc["X", "X"] == pytest.approx(1)


def test_look_through_valuation_uses_harmonic_means():
    weights = pd.Series({"A": 0.3, "B": 0.2, "C": 0.5})
    ratios = pd.DataFrame(
        {"Price-to-Earnings": [10, 20, 40], "Dividend Yield": [0.03, 0.02, 0.0]},
        index=["A", "B", "C"],
    )

    result = etf_model.get_look_through_valuation(weights, ratios)

    assert result["Price-to-Earnings"] == pytest.approx(
        1 / (0.3 / 10 + 0.2 / 20 + 0.5 / 40)
    )
    # A holding without a dividend counts with a yield of zero.
    assert result["Dividend Yield"] == pytest.approx(0.3 * 0.03 + 0.2 * 0.02)
    assert result["Coverage"] == pytest.approx(1)


def test_price_impact_and_tracking():
    returns = pd.Series([0.01, -0.02, 0.01])
    dollar_volume = pd.Series([1e9, 2e9, 1e9])
    assert etf_model.get_price_impact(returns, dollar_volume) == pytest.approx(
        np.mean([0.01 / 1e9, 0.02 / 2e9, 0.01 / 1e9]) * 1e8
    )

    rng = np.random.default_rng(0)
    benchmark = pd.Series(rng.normal(0.0004, 0.01, 500))
    fund = benchmark - 0.0003 / 252
    tracking = etf_model.get_tracking(fund, benchmark)
    # The difference of the annualized returns: about the yearly cost.
    assert tracking["Tracking Difference"] == pytest.approx(-0.0003, rel=0.05)
    assert tracking["Tracking Error"] == pytest.approx(0, abs=1e-12)
    assert tracking["Beta"] == pytest.approx(1)


def test_the_tracking_difference_is_the_difference_of_annualized_returns():
    benchmark = pd.Series([0.01, -0.02, 0.015, 0.005] * 63)
    fund = benchmark - 0.0001
    tracking = etf_model.get_tracking(fund, benchmark, 252)

    expected = (1 + fund).prod() - (1 + benchmark).prod()
    assert tracking["Tracking Difference"] == pytest.approx(expected)


def test_a_fund_without_weights_has_no_concentration_or_overlap():
    empty = pd.Series(dtype=float)
    assert etf_model.get_concentration(empty).drop("Largest Holding").isna().all()

    weights = {"VOO": pd.Series({"AAPL": 0.6, "MSFT": 0.4}), "NEW": empty}
    overlap = etf_model.get_overlap(weights)
    assert overlap.loc["VOO", "VOO"] == pytest.approx(1.0)
    assert overlap["NEW"].isna().all() and overlap.loc["NEW"].isna().all()


def test_active_share_is_half_the_absolute_weight_difference():
    active_share = etf_model.get_active_share(
        {
            "X": pd.Series({"A": 0.5, "B": 0.5}),
            "Y": pd.Series({"A": 0.2, "C": 0.8}),
            "Z": pd.Series({"D": 0.3}),
            "W": pd.Series(dtype=float),
        }
    )

    # |0.5 - 0.2| + |0.5 - 0| + |0 - 0.8| = 1.6, halved.
    assert active_share.loc["X", "Y"] == pytest.approx(0.8)
    assert active_share.loc["Y", "X"] == pytest.approx(0.8)
    assert active_share.loc["X", "X"] == pytest.approx(0)
    # Without a holding in common the funds differ fully; an incomplete list is scaled.
    assert active_share.loc["X", "Z"] == pytest.approx(1)
    # A fund without holdings data has no active share.
    assert np.isnan(active_share.loc["X", "W"])


def test_contribution_rolls_the_weights_back_to_the_start():
    # At the start the fund held X and Y at 0.3 each and 0.4 cash. X then doubled and Y
    # stayed flat, so the fund grew by 30%: X weighs 0.6 / 1.3 and Y 0.3 / 1.3 on the date
    # of the holdings.
    weights = pd.Series({"X": 0.6 / 1.3, "Y": 0.3 / 1.3, "Bond": 0.1})
    start = pd.Series({"X": 100.0, "Y": 100.0})
    end = pd.Series({"X": 110.0, "Y": 95.0})
    weight_date = pd.Series({"X": 200.0, "Y": 100.0})

    contribution = etf_model.get_contribution(weights, start, end, weight_date, 1.3)

    # The bond has no price, so it has no contribution of its own.
    assert list(contribution.index) == ["X", "Y"]
    assert contribution.loc["X", "Start Weight"] == pytest.approx(0.3)
    assert contribution.loc["Y", "Start Weight"] == pytest.approx(0.3)
    assert contribution.loc["Y", "Return"] == pytest.approx(-0.05)
    assert contribution["Contribution"].sum() == pytest.approx(0.3 * 0.1 + 0.3 * -0.05)


def test_a_fund_whose_holdings_earnings_cancel_out_has_no_multiple(caplog):
    weights = pd.Series({"X": 0.5, "Y": 0.3, "Z": 0.2})
    ratios = pd.DataFrame(
        {
            "Price-to-Earnings": {"X": 20.0, "Y": -10.0, "Z": 40.0},
            "Price-to-Book": {"X": 2.0, "Y": 1.0, "Z": 4.0},
        }
    )

    valuation = etf_model.get_look_through_valuation(weights, ratios)
    # The losses of Y (0.3 / -10) cancel the earnings of X and Z (0.5 / 20 + 0.2 / 40), so
    # 1 / Σ w / PE is a rounding error (about 4e17) rather than a P/E.
    assert pd.isna(valuation["Price-to-Earnings"])
    assert (
        "The earnings of the holdings add up to a loss or to about zero" in caplog.text
    )
    assert valuation["Price-to-Book"] == pytest.approx(
        1 / (0.5 / 2 + 0.3 / 1 + 0.2 / 4)
    )
    assert valuation["Coverage"] == pytest.approx(1)

    losses = etf_model.get_look_through_valuation(
        weights, ratios.assign(**{"Price-to-Earnings": [20.0, -5.0, 40.0]})
    )
    assert pd.isna(losses["Price-to-Earnings"])


def test_the_overlap_takes_the_weights_as_listed():
    incomplete = pd.Series({"X": 0.3, "Y": 0.3})
    complete = pd.Series({"X": 0.5, "Y": 0.5})

    overlap = etf_model.get_overlap({"a": incomplete, "c": complete})
    active_share = etf_model.get_active_share({"a": incomplete, "c": complete})

    # The overlap is of the listed 60%, the active share of the scaled proportions.
    assert overlap.loc["a", "a"] == pytest.approx(0.6)
    assert overlap.loc["a", "c"] == pytest.approx(0.6)
    assert active_share.loc["a", "c"] == pytest.approx(0)


def test_share_classes_merge_on_the_issuer_code_of_the_cusip():
    holdings = pd.DataFrame(
        {
            "Name": [
                "Alphabet Inc Class A",
                "Apple Inc",
                "Alphabet Inc Class C",
                "Cash",
            ],
            "CUSIP": ["02079K305", "037833100", "02079K107", None],
            "Shares": [10.0, 5.0, 8.0, np.nan],
            "Weight": [0.02586, 0.06, 0.02078, 0.001],
            "Market Value": [100.0, 300.0, 80.0, 5.0],
        },
        index=pd.Index(["GOOGL", "AAPL", "GOOG", "Cash"], name="Asset"),
    )

    merged = etf_model.merge_share_classes(holdings)

    assert list(merged.index) == ["GOOGL", "AAPL", "Cash"]
    assert merged.index.name == "Asset"
    assert merged.loc["GOOGL", "Weight"] == pytest.approx(0.04664)
    assert merged.loc["GOOGL", "Shares"] == pytest.approx(18)
    assert merged.loc["GOOGL", "Market Value"] == pytest.approx(180)
    assert merged.loc["GOOGL", "Name"] == "Alphabet Inc Class A"
    # A holding without a CUSIP stays as it is, without shares rather than zero.
    assert merged.loc["Cash", "Weight"] == pytest.approx(0.001)
    assert np.isnan(merged.loc["Cash", "Shares"])
    pd.testing.assert_frame_equal(
        etf_model.merge_share_classes(holdings.drop(columns="CUSIP")),
        holdings.drop(columns="CUSIP"),
    )


@pytest.mark.parametrize(
    ("name", "cusip"),
    [
        ("US DOLLAR", "999USDZ92"),
        ("CONTRA HOLOGIC INCORPO", None),
        ("CME E-Mini NASDAQ 100 Index Future 12/18/2026", None),
        ("CONTRA FUTURE FUTURE DEC 18 26 12/18/2026", None),
        ("USD Pending Dividends", None),
        ("CASH & EQUIVALENTS", "CASHUSD00"),
        ("CASH COLLATERAL", None),
        ("MKTLIQ 12/31/2049", None),
        ("Vanguard Market Liquidity Fund", None),
        ("EURO", None),
        ("JAPANESE YEN", None),
        ("POUND STERLING", None),
        ("USD CASH", None),
        ("Cash", None),
        ("Some line", "999999999"),
    ],
)
def test_cash_derivative_and_stub_lines_are_not_securities(name, cusip):
    holdings = pd.DataFrame({"Name": [name], "CUSIP": [cusip]})

    assert not etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    "name",
    [
        "Dollar General Corp",
        "Dollar Tree Inc",
        "Future PLC",
        "Futures First Inc",
        "CASH AMERICA INTL",
        "Euronet Worldwide Inc",
        "Contrafect Corp",
        "Apple Inc",
        "United States Treasury Note 4.25% 2030",
    ],
)
def test_companies_named_after_cash_or_currencies_are_securities(name):
    # A missing ISIN or CUSIP (Asian stocks, Treasuries) does not make a line cash.
    holdings = pd.DataFrame({"Name": [name], "ISIN": [None], "CUSIP": ["037833100"]})

    assert etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    "name",
    [
        "SPX SWAP ASSET LEG (SPXJPL)",
        "S&P 500 Index SWAP Citibank NA",
        "TRS MACQUARIE MQCP361E 07212026",
        "BNY CASH RESERVE",
        "Net Other Assets (Liabilities)",
        "Synthetic Cash",
        "Synthetic Cash - TMS USD",
        "TRS:KROGER CO USD 2027-Jan-29",
        "USD/JPY FWD 20261216",
        "S&P500 EMINI FUT EQUITY INDEX 19/MAR/2027 ESH7 INDEX",
        "TOPIX FUTR   Dec26",
        "DREYFUS GOVT CASH MAN INS",
        "DREYFUS TRSRY SECURITIES CASH MGMT",
        "GOLDMAN FINL SQ TRSRY INST 506",
        "JP MORGAN 100 US TRSY CAPITAL 3163",
        "HOLOGIC INC- CVR",
        "MSCI EmgMkt Dec26",
        "EURO STOXX 50 Dec26",
        "NASDAQ 100 E-MINI EQUITY INDEX 19/MAR/2027 NQH7 INDEX",
        "Saudi Riyal",
        "New Israeli Sheqel",
        "Czech Koruna",
        "AED CASH",
        "SAR CASH(COMMITTED)",
        "OTHER PAYABLE & RECEIVABLES",
        "ETD USD BALANCE WITH R73215",
        "CHF/USD",
    ],
)
def test_lines_that_name_no_issuer_are_not_securities(name):
    # Swap legs, total return swaps and cash lines carry no ISIN, CUSIP or ticker, so nothing
    # identifies an issuer behind them, whatever their name says.
    holdings = pd.DataFrame(
        {"Name": [name], "ISIN": [None], "CUSIP": [None]}, index=[name]
    )

    assert not etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    "name",
    [
        "Brookfield Corp",
        "TREASURY BILL, 0%, due 2027-03-16",
        "CDK STEERCO COOP 8 2029 8.00% 06/15/2029",
        "SAKS GLOBAL HLDGS LLC CLASS A PFD Prvt",
        "Physical Gold",
    ],
)
def test_holdings_listed_without_identifiers_are_securities(name):
    # Financial Modeling Prep lists some shares, bills, private bonds and metal without a
    # ticker, ISIN or CUSIP.
    holdings = pd.DataFrame(
        {"Name": [name], "ISIN": [None], "CUSIP": [None]}, index=[name]
    )

    assert etf_model.is_security(holdings).iloc[0]


def test_the_concentration_reports_the_weight_it_leaves_out():
    result = etf_model.get_concentration(pd.Series({"A": 0.6, "B": 0.39}), 0.01)

    assert result["Number of Holdings"] == 2  # noqa: PLR2004
    assert result["Cash and Derivatives Weight"] == pytest.approx(0.01)
    assert np.isnan(
        etf_model.get_concentration(pd.Series({"A": 1.0}))[
            "Cash and Derivatives Weight"
        ]
    )


@pytest.mark.parametrize(
    ("symbol", "name", "isin"),
    [
        ("IR", "INGERSOLL RAND", "US45687V1061"),
        ("IR", "Ingersoll Rand Inc", "US45687V1061"),
        ("RAND", "RAND CAPITAL", "US7521852020"),
        ("DG", "DOLLAR GENERAL", "US2566771059"),
        ("FCFS", "CASH", "US33768G1076"),
    ],
)
def test_a_line_with_a_ticker_and_an_isin_is_a_security_whatever_its_name(
    symbol, name, isin
):
    holdings = pd.DataFrame({"Name": [name], "ISIN": [isin]}, index=[symbol])

    assert etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    ("label", "name", "isin"),
    [
        # No ISIN: a currency or cash line, with or without a ticker of its own.
        ("USD", "US DOLLAR", ""),
        ("ZAR", "SOUTH AFRICAN RAND", None),
        ("", "CASH", ""),
        # An ISIN without a ticker is labelled by that ISIN, so the name decides.
        ("XS0000000009", "EURO", "XS0000000009"),
        # Not a well-formed ISIN.
        ("JPY", "JAPANESE YEN", "JPY"),
    ],
)
def test_a_currency_line_without_a_ticker_and_an_isin_stays_cash(label, name, isin):
    holdings = pd.DataFrame({"Name": [name], "ISIN": [isin]}, index=[label])

    assert not etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    "name",
    [
        "S&P500 EMINI FUT  Dec26",
        "S&P500 EMINI FUT DEC 2026",
        "MSCI EAFE FUT MAR27",
        "RUSSELL 2000 E-MINI FUTURE December 2026",
        "EURO STOXX 50 FUTURES SEP-26",
        "NASDAQ 100 E-MINI DEC26 FUT",
        "TOPIX FUT JUN 12 2026",
        "US 10YR NOTE FUT 2026-12-18",
    ],
)
def test_futures_with_their_expiry_in_any_format_are_not_securities(name):
    holdings = pd.DataFrame({"Name": [name], "ISIN": [""]}, index=[name])

    assert not etf_model.is_security(holdings).iloc[0]


@pytest.mark.parametrize(
    "name", ["FUTURE FUEL CORP", "Futu Holdings Ltd ADR", "FUTURES FIRST DECOR INC"]
)
def test_companies_named_after_futures_stay_securities(name):
    holdings = pd.DataFrame({"Name": [name], "ISIN": [""]}, index=["X"])

    assert etf_model.is_security(holdings).iloc[0]


def test_the_ticker_is_read_from_the_last_level_of_the_holdings_of_several_funds():
    holdings = pd.DataFrame(
        {
            "Name": ["INGERSOLL RAND", "US DOLLAR", "S&P500 EMINI FUT  Dec26"],
            "ISIN": ["US45687V1061", "", ""],
        },
        index=pd.MultiIndex.from_tuples(
            [("IVV", "IR"), ("IVV", "USD"), ("VOO", "S&P500 EMINI FUT  Dec26")]
        ),
    )

    assert etf_model.is_security(holdings).tolist() == [True, False, False]
