"""
Live checks of every data source the Finance Toolkit reads without an API key, run
weekly by the Live Sources workflow.

The checks cover the Economics sources (Eurostat, ONS, BLS, IBGE, the Statistics Bureau
of Japan, the OECD, the IMF and IMF PortWatch, BIS, ECB, Bank of England, Bank of Japan,
Japan's Ministry of Finance, the U.S. Treasury, the Federal Reserve Board, the New York
Fed, the Census Bureau, the BEA, the Department of Labor, Freddie Mac, the NBER, the World
Bank, Shiller, Cboe, STOXX, EEX, the Global Macro Database, the Jordà-Schularick-Taylor
Macrohistory Database, the ESRB, the NGFS, the DNB scenario set, the OFR Financial Stress
Index, the Economic Policy Uncertainty and Geopolitical Risk indices and the central bank
balance sheets), the Fixed Income
sources (the ECB policy rates and Euribor, the Bundesbank, Bank of Canada, Riksbank,
Norges Bank, the Reserve Bank of Australia, the New York Fed, the Treasury's HQM curve
and FedInvest prices, EIOPA and ESMA's CEREP), Kenneth French's factor library, Aswath
Damodaran's datasets, FINRA, the Finance Database, and Yahoo Finance (prices, exchange rates, financial
statements, statistics, option chains, the asset class proxies and the commodity futures
curves).

Each source is asked for a small, recent piece of data. Sources that update daily,
weekly, monthly or quarterly must return current data within a plausible range; sources
that publish a dataset once a year or less (the long-run histories, the stress test
scenarios and Damodaran's datasets) must be reachable and parse into the expected
columns. A failing check names its source, so the workflow opens one issue per broken
source.

The sources that need a key (FinancialModelingPrep, FRED) are checked in
test_live_keyed_sources.py. Skipped unless FINANCETOOLKIT_LIVE_SOURCES=1, since it needs
network access.
"""

import logging
import os
import re
from datetime import datetime, timedelta

import pandas as pd
import pytest

from financetoolkit import finra_model, historical_model, yfinance_model
from financetoolkit.discovery.instruments import instruments_model
from financetoolkit.discovery.sources import finance_database_model
from financetoolkit.economics.history.history_controller import ASSET_CLASS_PROXIES
from financetoolkit.economics.sources import (
    bea_model,
    bis_model,
    bls_model,
    boe_model,
    boj_model,
    cboe_model,
    census_model,
    damodaran_model as damodaran_premium_model,
    dnb_model,
    dol_model,
    ecb_model,
    eex_model,
    esrb_model,
    eurostat_model,
    fhfa_model,
    frb_model,
    freddie_mac_model,
    gmdb_model,
    ibge_model,
    ilo_model,
    imf_model,
    macrohistory_model,
    mof_model,
    nber_model,
    ngfs_model,
    nyfed_model,
    oecd_model,
    ofr_model,
    ons_model,
    portwatch_model,
    sbj_model,
    shiller_model,
    stoxx_model,
    treasury_model,
    un_sdg_model,
    uncertainty_model,
    world_bank_model,
)
from financetoolkit.fixedincome.sources import (
    boc_model,
    bundesbank_model,
    ecb_model as ecb_policy_model,
    eiopa_model,
    esma_model,
    euribor_model,
    fed_model,
    fiscaldata_model,
    hqm_model,
    norgesbank_model,
    rba_model,
    riksbank_model,
    treasurydirect_model,
)
from financetoolkit.models.valuation import damodaran_model
from financetoolkit.options import options_model
from financetoolkit.performance import factor_data_model, performance_model

pytestmark = pytest.mark.skipif(
    os.environ.get("FINANCETOOLKIT_LIVE_SOURCES") != "1",
    reason="Live source checks run only with FINANCETOOLKIT_LIVE_SOURCES=1.",
)

TODAY = datetime.now()
START = (TODAY - timedelta(days=200)).strftime("%Y-%m-%d")
END = TODAY.strftime("%Y-%m-%d")

# The yearly datasets are asked for a few years, since their latest year can be two or
# three years back (life tables, national accounts).
YEARLY_START = f"{TODAY.year - 6}-01-01"

# How old the latest observation may be: quarterly GDP is published one to three months
# after the quarter, monthly figures one to three months after the month (the UK labour
# market survey the latest) and daily rates within days. Kenneth French's daily factors
# are updated once a month, a month or two behind, so they count as monthly.
QUARTERLY_MAX_AGE_DAYS = 200
MONTHLY_MAX_AGE_DAYS = 130
DAILY_MAX_AGE_DAYS = 10
# Daily data published once a week, such as IMF PortWatch's (on Tuesdays, up to the
# Sunday before).
WEEKLY_MAX_AGE_DAYS = 16
# The EEX holds no EU allowance auctions from mid-December into January, and the RBA does
# not publish its weekly bond yield table over the holidays.
YEAR_END_BREAK_SOURCES = ("EEX carbon price index level", "RBA government bond yields")
YEAR_END_BREAK_MAX_AGE_DAYS = 40

# What a source answers when it refuses a request because of a request limit, such as the
# 25 keyless requests a day per IP address of the BLS. The runners of the workflow share
# their IP addresses, so such a refusal says nothing about the source itself.
REQUEST_LIMIT_PATTERN = re.compile(
    r"daily threshold|request limit|rate limit|too many requests|\b429\b", re.IGNORECASE
)


def fetch_or_explain(name, fetch, caplog, is_empty=lambda data: data.empty):
    """
    The data of a source, after skipping the check when the source refused the request
    because of a request limit. An empty answer otherwise fails with what the source
    logged, since the retrieval logs why it returned nothing (often at info level, when
    another source is used instead) rather than raising. is_empty says whether an answer
    is empty, for answers that are not a DataFrame.
    """
    with caplog.at_level(logging.INFO):
        data = fetch()

    if is_empty(data):
        logged = " | ".join(record.getMessage() for record in caplog.records)
        if REQUEST_LIMIT_PATTERN.search(logged):
            pytest.skip(
                f"{name} refused the request because of a request limit: {logged}"
            )
        pytest.fail(f"{name} returned no data. Logged: {logged or 'nothing'}")

    return data


# The ticker the Yahoo Finance checks ask for: liquid, listed options, a long history.
YAHOO_TICKER = "AAPL"

# Each source: a request, the column to check, how often it updates and, optionally, the
# range its latest value must fall in. Without a range, rates must be decimals between
# -5% and 50%, indices levels between 20 and 1000 and exchange rates positive.
SOURCES = {
    # Aswath Damodaran's implied equity risk premium of the S&P 500, at the start of every month.
    "Damodaran monthly implied equity risk premium": (
        lambda: damodaran_premium_model.get_implied_equity_risk_premium("monthly"),
        "Implied Equity Risk Premium",
        "monthly",
        (0.01, 0.1),
    ),
    # Eurostat, ONS, BLS, IBGE and the Statistics Bureau of Japan
    "Eurostat inflation rate": (
        lambda: eurostat_model.get_inflation_rate(START, END),
        "Euro Area",
        "monthly",
    ),
    "Eurostat consumer price index": (
        lambda: eurostat_model.get_consumer_price_index(START, END),
        "Germany",
        "monthly",
    ),
    "Eurostat unemployment rate": (
        lambda: eurostat_model.get_unemployment_rate(START, END),
        "Euro Area",
        "monthly",
    ),
    "Eurostat GDP growth": (
        lambda: eurostat_model.get_gross_domestic_product_growth(START, END),
        "Euro Area",
        "quarterly",
    ),
    "Eurostat job vacancy rate": (
        lambda: eurostat_model.get_job_vacancy_rate(YEARLY_START, END),
        "Euro Area",
        "quarterly",
    ),
    "Eurostat labour cost index": (
        lambda: eurostat_model.get_labour_cost_index(YEARLY_START, END),
        "Euro Area",
        "quarterly",
        (80, 200),
    ),
    "BLS average hourly earnings": (
        bls_model.get_average_hourly_earnings,
        "United States",
        "monthly",
        (20, 100),
    ),
    "Eurostat capacity utilisation": (
        lambda: eurostat_model.get_capacity_utilization(START, END),
        "Euro Area",
        "quarterly",
        (0.5, 1),
    ),
    "ONS inflation rate": (ons_model.get_inflation_rate, "United Kingdom", "monthly"),
    "ONS consumer price index": (
        ons_model.get_consumer_price_index,
        "United Kingdom",
        "monthly",
    ),
    "ONS unemployment rate": (
        ons_model.get_unemployment_rate,
        "United Kingdom",
        "monthly",
    ),
    "ONS GDP growth": (
        ons_model.get_gross_domestic_product_growth,
        "United Kingdom",
        "quarterly",
    ),
    "BLS unemployment rate": (
        bls_model.get_unemployment_rate,
        "United States",
        "monthly",
    ),
    "BLS job openings rate": (
        bls_model.get_job_openings_rate,
        "United States",
        "monthly",
    ),
    "IBGE unemployment rate": (ibge_model.get_unemployment_rate, "Brazil", "monthly"),
    "Statistics Bureau of Japan inflation rate": (
        sbj_model.get_inflation_rate,
        "Japan",
        "monthly",
    ),
    # OECD, one request per dataflow
    "OECD composite leading indicator": (
        lambda: oecd_model.get_composite_leading_indicator(START, END),
        "United States",
        "monthly",
        (80, 120),
    ),
    "OECD unemployment rate": (
        lambda: oecd_model.get_unemployment_rate("monthly", START, END),
        "United States",
        "monthly",
    ),
    "OECD consumer price index": (
        lambda: oecd_model.get_consumer_price_index("monthly", START, END),
        "United States",
        "monthly",
    ),
    "OECD long-term interest rate": (
        lambda: oecd_model.get_long_term_interest_rate("monthly", START, END),
        "United States",
        "monthly",
    ),
    "OECD short-term interest rate": (
        lambda: oecd_model.get_short_term_interest_rate("monthly", START, END),
        "United States",
        "monthly",
    ),
    "OECD GDP growth": (
        lambda: oecd_model.get_gross_domestic_product_growth(False, START, END),
        "United States",
        "quarterly",
        (-0.1, 0.1),
    ),
    "OECD house price index": (
        lambda: oecd_model.get_house_prices(True, True, START, END),
        "United States",
        "quarterly",
    ),
    # IMF and BIS
    "IMF consumer prices": (
        lambda: imf_model.get_inflation_rate(START, END),
        "Pakistan",
        "monthly",
    ),
    # The ratio requests the position, the end-of-period exchange rates and the GDP.
    "IMF net international investment position": (
        lambda: imf_model.get_net_international_investment_position(
            "quarterly", START, END, to_gdp=True
        ),
        "United States",
        "quarterly",
        (-2.0, 2.0),
    ),
    "BIS policy rates": (
        lambda: bis_model.get_central_bank_policy_rate(START, END),
        "United States",
        "daily",
    ),
    "BIS consumer prices": (
        lambda: bis_model.get_consumer_prices("inflation_rate", START, END),
        "United States",
        "monthly",
    ),
    "BIS daily exchange rates": (
        lambda: bis_model.get_exchange_rates("daily", START, END),
        "Japan",
        "daily",
    ),
    "BIS commercial property price index": (
        lambda: bis_model.get_commercial_property_prices(START, END),
        "United States",
        "quarterly",
    ),
    # European Central Bank
    "ECB 10-year yield": (
        lambda: ecb_model.get_long_term_interest_rate(START, END),
        "Euro Area",
        "daily",
    ),
    "ECB euro short-term rate": (
        lambda: ecb_model.get_overnight_rate(START, END),
        "Euro Area",
        "daily",
    ),
    "ECB yield curve": (
        lambda: ecb_model.get_yield_curve(START, END).rename(
            columns={"2Y": "Euro Area"}
        ),
        "Euro Area",
        "daily",
    ),
    "ECB long-term convergence yields": (
        lambda: ecb_model.get_long_term_convergence_yields(START, END),
        "France",
        "monthly",
    ),
    "ECB corporate borrowing cost": (
        lambda: ecb_model.get_corporate_borrowing_cost(START, END),
        "Euro Area",
        "monthly",
    ),
    "ECB financial stress level": (
        lambda: ecb_model.get_financial_stress_index(START, END).clip(upper=0.49),
        "Euro Area",
        "daily",
    ),
    "ECB survey inflation expectations": (
        lambda: ecb_model.get_survey_inflation_expectations(START, END),
        "Euro Area",
        "quarterly",
    ),
    "ECB main refinancing rate": (
        lambda: ecb_policy_model.get_main_refinancing_operations().to_frame(
            "Euro Area"
        ),
        "Euro Area",
        "daily",
    ),
    "ECB deposit facility rate": (
        lambda: ecb_policy_model.get_deposit_facility().to_frame("Euro Area"),
        "Euro Area",
        "daily",
    ),
    "ECB marginal lending facility rate": (
        lambda: ecb_policy_model.get_marginal_lending_facility().to_frame("Euro Area"),
        "Euro Area",
        "daily",
    ),
    "ECB Euribor": (
        lambda: euribor_model.get_euribor_rate("3M").to_frame("Euro Area"),
        "Euro Area",
        "monthly",
    ),
    "ECB real Euribor": (
        lambda: euribor_model.get_euribor_rate("3M", nominal=False).to_frame(
            "Euro Area"
        ),
        "Euro Area",
        "monthly",
        (-0.15, 0.2),
    ),
    # Bank of England
    "Bank of England gilt yield": (
        lambda: boe_model.get_long_term_interest_rate(START, END),
        "United Kingdom",
        "daily",
    ),
    "Bank of England SONIA": (
        lambda: boe_model.get_overnight_rate(START, END),
        "United Kingdom",
        "daily",
    ),
    "Bank of England gilt curve": (
        lambda: boe_model.get_yield_curve(START, END).rename(
            columns={"5Y": "United Kingdom"}
        ),
        "United Kingdom",
        "daily",
    ),
    "Bank of England nominal spot curve": (
        lambda: boe_model.get_spot_curve("nominal", START, END).rename(
            columns={"10Y": "United Kingdom"}
        ),
        "United Kingdom",
        "daily",
    ),
    "Bank of England real spot curve": (
        lambda: boe_model.get_spot_curve("real", START, END).rename(
            columns={"10Y": "United Kingdom"}
        ),
        "United Kingdom",
        "daily",
    ),
    "Bank of England implied inflation curve": (
        lambda: boe_model.get_spot_curve("inflation", START, END).rename(
            columns={"10Y": "United Kingdom"}
        ),
        "United Kingdom",
        "daily",
    ),
    # Japan
    "Bank of Japan call rate": (
        lambda: boj_model.get_overnight_rate(START, END),
        "Japan",
        "daily",
    ),
    "Ministry of Finance JGB yield": (
        mof_model.get_long_term_interest_rate,
        "Japan",
        "daily",
    ),
    # United States
    "Treasury 10-year yield": (
        lambda: treasury_model.get_long_term_interest_rate(START, END),
        "United States",
        "daily",
    ),
    "Treasury nominal yield curve": (
        lambda: treasury_model.get_yield_curve("nominal", START, END).rename(
            columns={"2 Yr": "United States"}
        ),
        "United States",
        "daily",
    ),
    "Treasury real yield curve": (
        lambda: treasury_model.get_real_yield_curve(START, END).rename(
            columns={"10 Year": "United States"}
        ),
        "United States",
        "daily",
    ),
    "Treasury breakeven inflation": (
        lambda: treasury_model.get_breakeven_inflation_expectations(START, END).rename(
            columns={"10 Year": "United States"}
        ),
        "United States",
        "daily",
    ),
    "Freddie Mac mortgage rate": (
        freddie_mac_model.get_mortgage_rate_30_year,
        "United States",
        "daily",
    ),
    "FHFA outstanding mortgage rates": (
        fhfa_model.get_outstanding_mortgage_interest_rates,
        ("United States", "All Mortgages", "Loans", "Below 3%"),
        "quarterly",
        (0, 1),
    ),
    "Federal Reserve industrial production index": (
        frb_model.get_industrial_production_index,
        "United States",
        "monthly",
    ),
    "Federal Reserve capacity utilization": (
        frb_model.get_capacity_utilization,
        "United States",
        "monthly",
        (0.5, 1),
    ),
    "Federal Reserve excess bond premium": (
        lambda: frb_model.get_excess_bond_premium().rename(
            columns={"GZ Credit Spread": "United States"}
        ),
        "United States",
        "monthly",
    ),
    "New York Fed SOFR": (
        lambda: fed_model.get_secured_overnight_financing_rate()[["Rate"]].rename(
            columns={"Rate": "United States"}
        ),
        "United States",
        "daily",
    ),
    "New York Fed effective federal funds rate": (
        lambda: fed_model.get_effective_federal_funds_rate()[["Rate"]].rename(
            columns={"Rate": "United States"}
        ),
        "United States",
        "daily",
    ),
    "New York Fed overnight bank funding rate": (
        lambda: fed_model.get_overnight_banking_funding_rate()[["Rate"]].rename(
            columns={"Rate": "United States"}
        ),
        "United States",
        "daily",
    ),
    "New York Fed tri-party general collateral rate": (
        lambda: fed_model.get_tri_party_general_collateral_rate()[["Rate"]].rename(
            columns={"Rate": "United States"}
        ),
        "United States",
        "daily",
    ),
    "New York Fed broad general collateral rate": (
        lambda: fed_model.get_broad_general_collateral_rate()[["Rate"]].rename(
            columns={"Rate": "United States"}
        ),
        "United States",
        "daily",
    ),
    # IMF PortWatch: the ships through the Suez Canal each day, published weekly.
    "IMF PortWatch chokepoint transits": (
        lambda: portwatch_model.get_chokepoint_transits("Suez Canal")[
            ["Transits Total"]
        ].rename(columns={"Transits Total": "Suez Canal"}),
        "Suez Canal",
        "weekly",
        (5, 400),
    ),
    # The Census Bureau, the BEA, the Department of Labor and the New York Fed, which the
    # US series read when there is no FRED API key.
    "Census Bureau retail sales": (
        census_model.get_retail_sales,
        "United States",
        "monthly",
        (200_000, 2_000_000),
    ),
    "Census Bureau housing starts": (
        census_model.get_housing_starts,
        "United States",
        "monthly",
        (300, 3_000),
    ),
    "BEA real personal income": (
        bea_model.get_real_personal_income,
        "United States",
        "monthly",
        (5_000, 50_000),
    ),
    # The claims report adds the latest weeks some weeks after FRED does, so it is held
    # to the age of monthly data.
    "Department of Labor initial jobless claims": (
        dol_model.get_initial_jobless_claims,
        "United States",
        "monthly",
        (50_000, 5_000_000),
    ),
    "Department of Labor continuing jobless claims": (
        dol_model.get_continuing_jobless_claims,
        "United States",
        "monthly",
        (500_000, 30_000_000),
    ),
    "Department of Labor insured unemployment rate": (
        dol_model.get_insured_unemployment_rate,
        "United States",
        "monthly",
        (0.003, 0.2),
    ),
    "New York Fed term premium": (
        lambda: nyfed_model.get_term_premium()["Term Premium"][["10Y"]].rename(
            columns={"10Y": "United States"}
        ),
        "United States",
        "daily",
    ),
    # The Federal Reserve Board's fitted curves and Kim-Wright term premia, updated weekly.
    "Federal Reserve Board nominal yield curve": (
        lambda: frb_model.get_gsw_yield_curve("nominal")[["10Y"]].rename(
            columns={"10Y": "United States"}
        ),
        "United States",
        "weekly",
        (-0.01, 0.2),
    ),
    "Federal Reserve Board TIPS yield curve": (
        lambda: frb_model.get_gsw_yield_curve("real")[["10Y"]].rename(
            columns={"10Y": "United States"}
        ),
        "United States",
        "weekly",
        (-0.05, 0.1),
    ),
    "Federal Reserve Board Kim-Wright term premium": (
        lambda: frb_model.get_kim_wright_term_premium()["Term Premium"][["10Y"]].rename(
            columns={"10Y": "United States"}
        ),
        "United States",
        "weekly",
    ),
    "New York Fed supply chain pressure index": (
        nyfed_model.get_supply_chain_pressure_index,
        "World",
        "monthly",
        (-5, 10),
    ),
    # The World Bank's commodity prices and the Treasury's HQM corporate bond curve
    "World Bank commodity prices": (
        lambda: world_bank_model.get_commodity_prices()[["Gold"]],
        "Gold",
        "monthly",
        (200, 20_000),
    ),
    "Treasury HQM corporate bond par yields": (
        lambda: hqm_model.get_hqm_par_yields().rename(columns={"10Y": "United States"}),
        "United States",
        "monthly",
    ),
    "Shiller stock market data": (
        lambda: shiller_model.get_stock_market_data().rename(
            columns={"Long Interest Rate": "United States"}
        ),
        "United States",
        "monthly",
    ),
    # Bundesbank and the other central banks' yield curves
    "Bundesbank yield curve": (
        lambda: bundesbank_model.get_yield_curve(START, END).rename(
            columns={"2Y": "Germany"}
        ),
        "Germany",
        "daily",
    ),
    "Bundesbank German breakeven inflation": (
        lambda: bundesbank_model.get_breakeven_inflation(START, END).rename(
            columns={"10Y": "Germany"}
        ),
        "Germany",
        "daily",
    ),
    "Bundesbank survey inflation expectations": (
        lambda: bundesbank_model.get_survey_inflation_expectations(START, END).rename(
            columns={"10Y": "Germany"}
        ),
        "Germany",
        "monthly",
    ),
    "Bundesbank corporate bond yield": (
        lambda: bundesbank_model.get_corporate_bond_yield(START, END)[
            ["Corporate"]
        ].rename(columns={"Corporate": "Germany"}),
        "Germany",
        "monthly",
    ),
    "Bundesbank real yield curve": (
        lambda: bundesbank_model.get_real_yield_curve(START, END).rename(
            columns={"10Y": "Germany"}
        ),
        "Germany",
        "daily",
    ),
    "Bundesbank inflation-linked bond yields": (
        # The bonds come and go as they are issued and mature, so their average is checked.
        lambda: bundesbank_model.get_inflation_linked_yields(START, END)
        .mean(axis=1)
        .to_frame("Germany"),
        "Germany",
        "daily",
        (-0.1, 0.2),
    ),
    "Bundesbank expected real rates": (
        lambda: bundesbank_model.get_expected_real_rates(START, END).rename(
            columns={"10Y": "Germany"}
        ),
        "Germany",
        "monthly",
    ),
    "Bank of Canada yield curve": (
        lambda: boc_model.get_yield_curve(START, END).rename(columns={"10Y": "Canada"}),
        "Canada",
        "daily",
    ),
    "Riksbank yield curve": (
        lambda: riksbank_model.get_yield_curve(START, END).rename(
            columns={"10Y": "Sweden"}
        ),
        "Sweden",
        "daily",
    ),
    "Norges Bank yield curve": (
        lambda: norgesbank_model.get_yield_curve(START, END).rename(
            columns={"10Y": "Norway"}
        ),
        "Norway",
        "daily",
    ),
    "RBA corporate bond yields": (
        lambda: rba_model.get_corporate_bond_yields()[["BBB 10Y"]].rename(
            columns={"BBB 10Y": "Australia"}
        ),
        "Australia",
        "monthly",
    ),
    "RBA government bond yields": (
        lambda: rba_model.get_yield_curve()[["10Y"]].rename(
            columns={"10Y": "Australia"}
        ),
        "Australia",
        "daily",
    ),
    # EIOPA
    "EIOPA risk-free rates": (
        lambda: eiopa_model.get_risk_free_rate_term_structures(
            "spot_no_va", START, END
        ).xs("10Y", axis=1, level=1),
        "Euro Area",
        "monthly",
    ),
    "EIOPA symmetric adjustment": (
        lambda: eiopa_model.get_symmetric_adjustment()[["Symmetric Adjustment"]].rename(
            columns={"Symmetric Adjustment": "Euro Area"}
        ),
        "Euro Area",
        "monthly",
    ),
    # Financial stress and uncertainty: the OFR (daily, two business days behind), and the
    # Economic Policy Uncertainty and Geopolitical Risk indices (monthly, around 100).
    "OFR Financial Stress Index": (
        lambda: ofr_model.get_financial_stress_index()[
            ["Financial Stress Index"]
        ].rename(columns={"Financial Stress Index": "World"}),
        "World",
        "daily",
        (-10, 40),
    ),
    "Economic Policy Uncertainty index": (
        uncertainty_model.get_economic_policy_uncertainty,
        "United States",
        "monthly",
        (10, 2000),
    ),
    "Geopolitical Risk index": (
        lambda: uncertainty_model.get_geopolitical_risk()["Index"],
        "World",
        "monthly",
        (10, 2000),
    ),
    # US liquidity: the Treasury General Account (the Daily Treasury Statement, a business
    # day behind) and the overnight reverse repo (the same afternoon), in millions of dollars.
    "Daily Treasury Statement Treasury General Account": (
        fiscaldata_model.get_treasury_general_account,
        "Treasury General Account",
        "daily",
        (1_000, 3_000_000),
    ),
    "New York Fed overnight reverse repo": (
        fed_model.get_overnight_reverse_repo,
        "Amount Accepted",
        "daily",
        (0, 3_000_000),
    ),
    # Central bank total assets in millions of local currency: weekly for the Federal
    # Reserve, the Eurosystem, the Bank of Canada and the RBA, monthly for the Bank of Japan.
    "Federal Reserve H.4.1 total assets": (
        frb_model.get_total_assets,
        "United States",
        "weekly",
        (1_000_000, 20_000_000),
    ),
    "Eurosystem total assets": (
        ecb_model.get_total_assets,
        "Euro Area",
        "weekly",
        (1_000_000, 20_000_000),
    ),
    "Bank of Japan total assets": (
        boj_model.get_total_assets,
        "Japan",
        "monthly",
        (100_000_000, 2_000_000_000),
    ),
    "Bank of Canada total assets": (
        boc_model.get_total_assets,
        "Canada",
        "weekly",
        (50_000, 1_000_000),
    ),
    "Reserve Bank of Australia total assets": (
        rba_model.get_total_assets,
        "Australia",
        "weekly",
        (50_000, 1_500_000),
    ),
    # The New York Fed's natural rate estimates (quarterly, a quarter or two behind) and the
    # Survey of Consumer Expectations (monthly, about a week after the month).
    "New York Fed Holston-Laubach-Williams natural rate": (
        lambda: nyfed_model.get_natural_rate_of_interest("holston_laubach_williams").xs(
            "Natural Rate", axis=1, level="Component"
        ),
        "United States",
        "quarterly",
    ),
    "New York Fed Laubach-Williams natural rate": (
        lambda: nyfed_model.get_natural_rate_of_interest("laubach_williams").xs(
            "Natural Rate", axis=1, level="Component"
        ),
        "United States",
        "quarterly",
    ),
    "New York Fed Survey of Consumer Expectations": (
        lambda: nyfed_model.get_consumer_inflation_expectations()["Median"].rename(
            columns={"1Y": "United States"}
        ),
        "United States",
        "monthly",
    ),
    # Market data: STOXX, EEX and Yahoo Finance (Cboe follows below)
    "STOXX VSTOXX implied volatility": (
        lambda: stoxx_model.get_vstoxx_term_structure()[["1M"]].rename(
            columns={"1M": "Euro Area"}
        )
        / 100,
        "Euro Area",
        "daily",
        (0.03, 3),
    ),
    "EEX carbon price index level": (
        lambda: eex_model.get_carbon_price(START, END),
        "European Union",
        "daily",
    ),
    "Yahoo Finance daily prices": (
        lambda: yfinance_model.get_historical_data(YAHOO_TICKER, START, END)[
            ["Adj Close"]
        ].rename(columns={"Adj Close": YAHOO_TICKER}),
        YAHOO_TICKER,
        "daily",
        (1, 100_000),
    ),
    "Yahoo Finance exchange rate": (
        lambda: yfinance_model.get_historical_data("EURUSD=X", START, END)[
            ["Close"]
        ].rename(columns={"Close": "EURUSD"}),
        "EURUSD",
        "daily",
        (0.5, 2.5),
    ),
    # Kenneth French's data library: daily returns, published monthly
    "Kenneth French five factors": (
        performance_model.obtain_fama_and_french_dataset,
        "Mkt-RF",
        "monthly",
        (-0.25, 0.25),
    ),
    "Kenneth French three factors": (
        performance_model.obtain_fama_and_french_three_factor_dataset,
        "Mkt-RF",
        "monthly",
        (-0.25, 0.25),
    ),
    # The broker-dealer balance sheet of the Financial Accounts (Z.1), about ten weeks after each quarter.
    "Federal Reserve Financial Accounts broker-dealer leverage": (
        lambda: factor_data_model.obtain_broker_dealer_balance_sheet()
        .pipe(
            lambda sheet: factor_data_model.get_broker_dealer_leverage(
                sheet["Total Financial Assets"], sheet["Total Liabilities"]
            )
        )
        .to_frame(),
        "Leverage",
        "quarterly",
        (2, 100),
    ),
    "Kenneth French momentum factor": (
        performance_model.obtain_carhart_momentum_dataset,
        "Mom",
        "monthly",
        (-0.25, 0.25),
    ),
    # The regional factor files of the same library, one per region.
    **{
        f"Kenneth French {region} five factors": (
            lambda region=region: performance_model.obtain_fama_and_french_dataset(
                region=region
            ),
            "Mkt-RF",
            "monthly",
            (-0.25, 0.25),
        )
        for region in performance_model.FACTOR_REGIONS
        if region != "United States"
    },
    # The regional momentum factors, named MOM in the factor returns of every region.
    **{
        f"Kenneth French {region} momentum factor": (
            lambda region=region: performance_model.obtain_factor_returns_dataset(
                region
            ),
            "MOM",
            "monthly",
            (-0.25, 0.25),
        )
        for region in performance_model.FACTOR_REGIONS
        if region != "United States"
    },
    # The monthly factor files of every region, the source of the monthly and coarser factor
    # returns.
    **{
        f"Kenneth French {region} monthly factors": (
            lambda region=region: performance_model.obtain_factor_returns_dataset(
                region, monthly=True
            ),
            "MOM",
            "monthly",
            (-0.6, 0.6),
        )
        for region in performance_model.FACTOR_REGIONS
    },
    # The portfolio files of the library, each in its value-weighted and equal-weighted block.
    **{
        f"Kenneth French {portfolios} {weighting}-weighted portfolios": (
            lambda portfolios=portfolios, weighting=weighting: (
                performance_model.obtain_fama_and_french_portfolios(
                    portfolios, weighting
                )
            ),
            column,
            "monthly",
            (-0.5, 0.5),
        )
        for portfolios, column in [
            ("industries_49", "Food"),
            ("size_book_to_market_6", "SMALL LoBM"),
            ("size_momentum_6", "BIG HiPRIOR"),
        ]
        for weighting in performance_model.PORTFOLIO_WEIGHTINGS
    },
}

# The Cboe volatility indices behind the implied volatility term structures, in percent.
CBOE_VOLATILITY_INDICES = [
    "VIX",
    "VIX9D",
    "VIX3M",
    "VIX6M",
    "VIX1Y",
    "VXEEM",
    "VVIX",
    "VXTLT",
    "OVX",
    "GVZ",
]

for _symbol in CBOE_VOLATILITY_INDICES:
    SOURCES[f"Cboe {_symbol} implied volatility"] = (
        lambda symbol=_symbol: (cboe_model.get_index(symbol) / 100).to_frame(
            "United States"
        ),
        "United States",
        "daily",
        (0.03, 3),
    )

# Datasets published once a year or less: each must be reachable and parse into the
# expected column, whose latest value must lie in the given range; their age is not
# checked. Each source: a request, the column to check and the range.
STATIC_SOURCES = {
    # Eurostat's yearly environment and energy statistics, which publish once a year.
    "Eurostat greenhouse gas emissions": (
        lambda: eurostat_model.get_greenhouse_gas_emissions(YEARLY_START, END),
        "Germany",
        (300, 1000),
    ),
    "Eurostat municipal waste": (
        lambda: eurostat_model.get_municipal_waste(YEARLY_START, END),
        "Germany",
        (400, 800),
    ),
    "Eurostat municipal recycling rate": (
        lambda: eurostat_model.get_municipal_recycling_rate(YEARLY_START, END),
        "Germany",
        (0.3, 0.9),
    ),
    "Eurostat circular material use rate": (
        lambda: eurostat_model.get_circular_material_use_rate(YEARLY_START, END),
        "Germany",
        (0.05, 0.3),
    ),
    "Eurostat environmental taxes": (
        lambda: eurostat_model.get_environmental_taxes(YEARLY_START, END),
        "Germany",
        (0.005, 0.05),
    ),
    "Eurostat energy intensity": (
        lambda: eurostat_model.get_energy_intensity(YEARLY_START, END),
        "Germany",
        (30, 150),
    ),
    "Eurostat energy import dependency": (
        lambda: eurostat_model.get_energy_import_dependency(YEARLY_START, END),
        "Germany",
        (0.4, 0.9),
    ),
    # The Global SDG Indicators Database of the United Nations, requested for one country.
    "United Nations under-five mortality rate": (
        lambda: un_sdg_model.get_under_five_mortality_rate(["Germany"]),
        "Germany",
        (1, 10),
    ),
    "United Nations maternal mortality ratio": (
        lambda: un_sdg_model.get_maternal_mortality_ratio(["Germany"]),
        "Germany",
        (1, 15),
    ),
    "United Nations women in parliament": (
        lambda: un_sdg_model.get_women_in_parliament(["Germany"]),
        "Germany",
        (0.1, 0.6),
    ),
    "United Nations internet usage": (
        lambda: un_sdg_model.get_internet_usage(["Germany"]),
        "Germany",
        (0.5, 1.0),
    ),
    "United Nations homicide rate": (
        lambda: un_sdg_model.get_homicide_rate(["Germany"]),
        "Germany",
        (0.1, 3),
    ),
    "United Nations education completion rate": (
        lambda: un_sdg_model.get_education_completion_rate(["United States"]),
        "United States",
        (0.5, 1.0),
    ),
    "United Nations electricity access": (
        lambda: un_sdg_model.get_electricity_access(["Germany"]),
        "Germany",
        (0.99, 1.0),
    ),
    "United Nations safe drinking water": (
        lambda: un_sdg_model.get_safe_drinking_water(["Germany"]),
        "Germany",
        (0.9, 1.0),
    ),
    "United Nations air pollution": (
        lambda: un_sdg_model.get_air_pollution(["Germany"]),
        "Germany",
        (3, 20),
    ),
    "United Nations water stress": (
        lambda: un_sdg_model.get_water_stress(["Germany"]),
        "Germany",
        (0.05, 0.8),
    ),
    # Aswath Damodaran's industry averages and rating table, updated every January.
    "Damodaran industry statistics": (
        lambda: damodaran_model.get_industry_statistics(
            "cost_of_capital", "United States"
        ),
        "Beta",
        (0.5, 1.5),
    ),
    # The industry betas Damodaran published in January 2025, from his archive (betas24.xls).
    "Damodaran archived industry betas": (
        lambda: damodaran_model.get_industry_betas("United States", 2025),
        damodaran_model.UNLEVERED_BETA_COLUMN,
        (0.3, 2.0),
    ),
    # The implied equity risk premium of the S&P 500, of every year since 1960.
    "Damodaran yearly implied equity risk premium": (
        lambda: damodaran_premium_model.get_implied_equity_risk_premium("yearly"),
        "Implied Equity Risk Premium",
        (0.01, 0.1),
    ),
    # The premium of a mature market and up, per country.
    "Damodaran country equity risk premiums": (
        damodaran_premium_model.get_market_risk_premium,
        "Total Equity Risk Premium",
        (0.02, 0.5),
    ),
    "Damodaran synthetic rating table": (
        damodaran_model.get_synthetic_rating_table,
        "Default Spread",
        (0, 0.5),
    ),
    # The companies per region of the company list; the last region is the United States.
    "Damodaran company list": (
        lambda: damodaran_model.get_company_industries()
        .groupby("Region")
        .size()
        .to_frame("Companies"),
        "Companies",
        (1000, 30000),
    ),
    "Eurostat life tables": (
        lambda: eurostat_model.get_life_table(
            "life_expectancy", "total", YEARLY_START, END, ["DE"]
        ),
        ("Germany", 0),
        (60, 100),
    ),
    "OECD unit labour costs": (
        lambda: oecd_model.get_unit_labour_costs(YEARLY_START, END),
        "United States",
        (50, 500),
    ),
    "World Bank total reserves": (
        lambda: world_bank_model.get_indicator("FI.RES.TOTL.CD", "total reserves"),
        "United States",
        (1e10, 1e13),
    ),
    "World Bank labour force participation rate": (
        lambda: world_bank_model.get_indicator(
            "SL.TLF.CACT.ZS", "labour force participation rate"
        ),
        "United States",
        (40, 80),
    ),
    "ILO labour income share": (
        ilo_model.get_labour_income_share,
        "United States",
        (0.3, 0.8),
    ),
    "World Bank reserves in months of imports": (
        lambda: world_bank_model.get_indicator(
            "FI.RES.TOTL.MO", "total reserves in months of imports"
        ),
        "Japan",
        (1, 50),
    ),
    "OECD household savings rate": (
        lambda: oecd_model.get_household_savings_rate(False, YEARLY_START, END),
        "United States",
        (-0.2, 0.5),
    ),
    "OECD annual GDP": (
        lambda: oecd_model.get_annual_gross_domestic_product(YEARLY_START, END),
        "United States",
        (1_000, 1_000_000),
    ),
    "OECD output gap": (
        lambda: oecd_model.get_output_gap(YEARLY_START, END),
        "United States",
        (-0.2, 0.2),
    ),
    "OECD population": (
        lambda: oecd_model.get_population(None, YEARLY_START, END),
        "United States",
        (100_000_000, 1_000_000_000),
    ),
    "Bank of England millennium of macroeconomic data": (
        boe_model.get_millennium_data,
        "Bank Rate",
        (0, 0.25),
    ),
    "JST Macrohistory Database": (
        lambda: macrohistory_model.get_asset_returns("bills", False),
        "United States",
        (-0.05, 0.25),
    ),
    "Global Macro Database": (
        lambda: gmdb_model.get_inflation_rate(
            gmdb_model.collect_global_macro_database_dataset()
        ),
        "United States",
        (-0.05, 0.5),
    ),
    "ESRB macro-financial scenario": (
        lambda: esrb_model.get_macro_financial_scenario("adverse"),
        ("United States", "Unemployment rate"),
        (0, 0.3),
    ),
    "Federal Reserve supervisory scenario": (
        lambda: frb_model.get_supervisory_scenario("adverse"),
        ("United States", "Unemployment rate"),
        (0, 0.3),
    ),
    # The Bank of England publishes its balance sheet about five quarters after the quarter.
    "Bank of England total assets": (
        boe_model.get_total_assets,
        "United Kingdom",
        (100_000, 3_000_000),
    ),
    "NGFS carbon price scenario": (
        lambda: ngfs_model.get_carbon_price("Net Zero 2050", "REMIND-MAgPIE"),
        "World",
        (1, 100_000),
    ),
    # The q-factors of Hou, Xue and Zhang, daily, republished once a year through December.
    "global-q.org q-factors": (
        factor_data_model.obtain_q_factor_dataset,
        "ROE",
        (-0.1, 0.1),
    ),
    # The Pastor-Stambaugh liquidity factors, monthly, republished about once a year.
    "Pastor-Stambaugh liquidity factors": (
        factor_data_model.obtain_liquidity_factor_dataset,
        "Innovation",
        (-0.5, 0.5),
    ),
}


@pytest.mark.parametrize("name", SOURCES)
def test_source_is_current_and_plausible(name, caplog):
    fetch, country, frequency, *bounds = SOURCES[name]

    data = fetch_or_explain(name, fetch, caplog)

    assert country in data.columns, f"{name} has no {country} column"

    series = data[country].dropna()
    assert not series.empty, f"{name} has no values for {country}"

    latest = series.index[-1].to_timestamp(how="end")
    max_age = {
        "quarterly": QUARTERLY_MAX_AGE_DAYS,
        "monthly": MONTHLY_MAX_AGE_DAYS,
        "weekly": WEEKLY_MAX_AGE_DAYS,
        "daily": DAILY_MAX_AGE_DAYS,
    }[frequency]
    if name in YEAR_END_BREAK_SOURCES and not (1, 20) < (TODAY.month, TODAY.day) < (
        12,
        15,
    ):
        max_age = YEAR_END_BREAK_MAX_AGE_DAYS

    assert latest >= pd.Timestamp(
        TODAY - timedelta(days=max_age)
    ), f"{name} is not current: the latest observation is {series.index[-1]}"

    # Rates are decimals and indices are levels; both must stay in a plausible range.
    if bounds:
        low, high = bounds[0]
        assert (
            low < series.iloc[-1] < high
        ), f"{name} has an implausible value {series.iloc[-1]}"
    elif "exchange" in name:
        assert (
            0 < series.iloc[-1] < 1_000_000
        ), f"{name} has an implausible rate {series.iloc[-1]}"
    elif "index" in name:
        assert (
            20 < series.iloc[-1] < 1000
        ), f"{name} has an implausible level {series.iloc[-1]}"
    else:
        assert (
            -0.05 < series.iloc[-1] < 0.5
        ), f"{name} has an implausible rate {series.iloc[-1]}"


@pytest.mark.parametrize("name", STATIC_SOURCES)
def test_source_is_reachable_and_parses(name, caplog):
    fetch, column, (low, high) = STATIC_SOURCES[name]

    data = fetch_or_explain(name, fetch, caplog)

    assert column in data.columns, f"{name} has no {column} column"

    series = data[column].dropna()
    assert not series.empty, f"{name} has no values for {column}"
    assert (
        low <= series.iloc[-1] <= high
    ), f"{name} has an implausible value {series.iloc[-1]}"


# The checks below need more than one column or request. Each is parametrized by the
# name of its source, which the workflow uses as the title of the issue it opens.


@pytest.mark.parametrize("name", ["NBER recession indicator"])
def test_recession_indicator_covers_the_current_month(name, caplog):
    data = fetch_or_explain(name, nber_model.get_recession_indicator, caplog)
    indicator = data["United States"]

    assert indicator.index[-1].strftime("%Y-%m") == TODAY.strftime("%Y-%m")
    assert set(indicator.unique()) <= {0, 1}
    # The 2020 recession, as the NBER dated it.
    assert indicator.loc["2020-03-01":"2020-04-01"].tolist() == [1, 1]


@pytest.mark.parametrize("name", ["IMF country list"])
def test_imf_country_list(name):
    countries = imf_model.get_countries()

    assert len(countries) > 150, f"{name} lists only {len(countries)} countries"
    assert "United States" in countries["Country"].tolist()


# The DNB scenario set is a workbook of 20,000 scenarios per variable, which takes a
# minute or two to download and read.
@pytest.mark.timeout(900)
@pytest.mark.parametrize("name", ["DNB scenario set"])
def test_dnb_scenario_set(name):
    link, quarter = dnb_model.get_scenario_set_link("market_consistent")
    assert link.startswith("https://"), f"{name} has no market-consistent set"
    pd.Period(quarter, freq="Q")

    scenarios = dnb_model.get_scenario_set("real_world")

    assert "Nominal rate 1Y" in scenarios.columns.get_level_values(0)
    one_year_rates = scenarios["Nominal rate 1Y"].loc[1]
    assert (
        -0.1 < one_year_rates.median() < 0.2
    ), f"{name} has an implausible median one-year rate {one_year_rates.median()}"


@pytest.mark.parametrize("name", ["ESMA CEREP rating statistics"])
def test_esma_rating_statistics(name):
    # CEREP publishes a year in the first half of the next, so two years back is final.
    year = TODAY.year - 2
    agency = esma_model.resolve_agency("S&P")
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")

    default_rates = esma_model.get_default_rates(agency, "corporate", start, end)

    assert not default_rates.empty, f"{name} returned no default rates for {year}"
    assert {"AAA", "BBB", "CCC"} <= set(default_rates.index)
    assert default_rates["Default Rate"].dropna().between(0, 1).all()

    transition_matrix = esma_model.get_transition_matrix(
        agency, "corporate", start, end
    )

    assert not transition_matrix.empty, f"{name} returned no transitions for {year}"


# Each statement with an item it must report.
YAHOO_STATEMENTS = {
    "Yahoo Finance income statement": ("income", "TotalRevenue"),
    "Yahoo Finance balance sheet": ("balance", "TotalAssets"),
    "Yahoo Finance cash flow statement": ("cashflow", "OperatingCashFlow"),
}


@pytest.mark.parametrize("name", YAHOO_STATEMENTS)
def test_yahoo_finance_financial_statement(name):
    statement, item = YAHOO_STATEMENTS[name]

    # Annual statements are filed within months of the fiscal year, quarterly ones within
    # weeks of the quarter.
    for quarter, max_age in [(False, 550), (True, QUARTERLY_MAX_AGE_DAYS)]:
        data = yfinance_model.get_financial_statement(
            YAHOO_TICKER, statement, quarter=quarter
        )

        assert not data.empty, f"{name} returned no data (quarter={quarter})"
        assert item in data.index, f"{name} has no {item} (quarter={quarter})"

        latest = max(data.columns)
        assert latest.to_timestamp(how="end") >= pd.Timestamp(
            TODAY - timedelta(days=max_age)
        ), f"{name} is not current: the latest period is {latest} (quarter={quarter})"
        assert (
            data.loc[item, latest] > 0
        ), f"{name} has an implausible {item} {data.loc[item, latest]}"


@pytest.mark.parametrize(
    "asset_class",
    list(finance_database_model.ASSET_CLASSES),
    ids="Finance Database {}".format,
)
def test_finance_database(asset_class):
    """Every file has the columns that the lists, filters and searches use."""
    columns = finance_database_model.get_columns(asset_class)

    assert {
        *instruments_model.LIST_COLUMNS[asset_class],
        *instruments_model.CATEGORIES[asset_class],
        "summary",
    } <= set(columns), f"The Finance Database {asset_class} miss columns: {columns}"
    assert (
        len(instruments_model.get_instruments(asset_class)) > 1000  # noqa: PLR2004
    ), f"The Finance Database has few {asset_class}"


@pytest.mark.parametrize("name", ["Yahoo Finance commodity futures"])
def test_every_listed_commodity_has_a_price_history(name):
    without_history = [
        symbol
        for symbol in instruments_model.get_commodity_list().index
        if len(yfinance_model.get_historical_data(symbol, START, END))
        < 5  # noqa: PLR2004
    ]

    assert not without_history, f"{name} without prices: {without_history}"


@pytest.mark.parametrize("name", ["Yahoo Finance statistics"])
def test_yahoo_finance_statistics(name):
    statistics = yfinance_model.get_historical_statistics(YAHOO_TICKER)

    assert statistics.get("Currency") == "USD", f"{name} has no USD trading currency"
    information = yfinance_model.get_company_information(YAHOO_TICKER)
    assert information["financialCurrency"] == "USD"
    assert pd.Timestamp(information["lastFiscalYearEnd"]) <= pd.Timestamp(TODAY)

    # The quote summary gives BRL for Petrobras, which reports in USD.
    reported = yfinance_model.get_reported_currencies("PBR")
    assert set(reported) == {"annual", "quarterly"}
    assert {code for dates in reported.values() for code in dates.values()} == {"USD"}

    periods = pd.PeriodIndex([str(TODAY.year - 1)], freq="Y")
    statement = yfinance_model.get_statistics_statement(YAHOO_TICKER, periods)

    assert statement.loc["financialCurrency"].eq("USD").all()


@pytest.mark.parametrize("ranking", ["gainers", "losers", "most_active"])
def test_yahoo_finance_market_movers(ranking, caplog):
    movers = fetch_or_explain(
        f"Yahoo Finance {ranking}",
        lambda: yfinance_model.get_market_movers(ranking),
        caplog,
    )

    assert not movers.empty
    assert movers[["Price", "Change %"]].notna().all(axis=None)


@pytest.mark.parametrize("name", ["Yahoo Finance option chain"])
def test_yahoo_finance_option_chain(name):
    expiry_dates = options_model.get_option_expiry_dates(YAHOO_TICKER)

    assert expiry_dates, f"{name} has no expiry dates"
    assert pd.Timestamp(expiry_dates[-1]) > pd.Timestamp(TODAY)

    chain = options_model.get_option_chains([YAHOO_TICKER], expiry_dates[0])

    assert not chain.empty, f"{name} returned no options for {expiry_dates[0]}"
    assert {"Bid", "Ask", "Implied Volatility"} <= set(chain.columns)
    assert chain.index.get_level_values("Strike Price").min() > 0


@pytest.mark.parametrize("name", ["Yahoo Finance asset class proxies"])
def test_asset_class_proxies(name):
    tickers = list(ASSET_CLASS_PROXIES.values())

    # Without an API key, the historical data comes from Yahoo Finance.
    historical_data, _ = historical_model.get_historical_data(
        tickers,
        enforce_source="YahooFinance",
        start=START,
        end=END,
        fill_nan=False,
        show_ticker_separation=False,
    )

    assert not historical_data.empty, f"{name} returned no data"
    prices = historical_data["Adj Close"]

    for asset_class, ticker in ASSET_CLASS_PROXIES.items():
        assert ticker in prices.columns, f"{name} has no {ticker} ({asset_class})"
        series = prices[ticker].dropna()
        assert not series.empty, f"{name} has no prices for {ticker} ({asset_class})"
        assert series.index[-1].to_timestamp(how="end") >= pd.Timestamp(
            TODAY - timedelta(days=DAILY_MAX_AGE_DAYS)
        ), f"{name} is not current for {ticker}: the latest is {series.index[-1]}"
        assert series.iloc[-1] > 0


@pytest.mark.parametrize(
    "name",
    [
        f"Yahoo Finance {commodity} forward curve"
        for commodity in yfinance_model.COMMODITY_TICKERS
    ],
)
def test_commodity_forward_curve(name):
    commodity = name.removeprefix("Yahoo Finance ").removesuffix(" forward curve")

    # A year of contracts: the front month may have expired, and grains trade only five
    # delivery months a year.
    curve = yfinance_model.get_commodity_forward_curve(
        commodity, START, END, contracts=12
    )

    assert not curve.empty, f"{name} returned no contracts"
    latest = curve.iloc[-1].dropna()
    assert (
        len(latest) >= 3
    ), f"{name} has only {len(latest)} contracts with a current price"
    assert curve.index[-1].to_timestamp(how="end") >= pd.Timestamp(
        TODAY - timedelta(days=DAILY_MAX_AGE_DAYS)
    ), f"{name} is not current: the latest observation is {curve.index[-1]}"
    assert (latest > 0).all(), f"{name} has non-positive prices"


@pytest.mark.parametrize("name", ["TreasuryDirect Treasury prices"])
def test_treasury_prices(name):
    # The FedInvest prices of every marketable Treasury on the latest business day.
    prices, price_date = treasurydirect_model.get_treasury_prices()

    assert not prices.empty, f"{name} returned no prices"
    assert pd.Timestamp(price_date) >= pd.Timestamp(
        TODAY - timedelta(days=DAILY_MAX_AGE_DAYS)
    ), f"{name} is not current: the prices are of {price_date}"
    assert set(prices["Security Type"]) >= {
        "Bill",
        "Note",
        "Bond",
    }, f"{name} lacks bills, notes or bonds"
    price = pd.to_numeric(prices["Price"], errors="coerce").dropna()
    assert (
        (price > 20) & (price < 200)
    ).all(), f"{name} has an implausible price per 100 of par"


@pytest.mark.parametrize("name", ["FiscalData Treasury auctions"])
def test_treasury_auctions(name):
    # The Treasury auctions bills every week, so the last six weeks hold many auctions.
    auctions = fiscaldata_model.get_treasury_auctions(
        (TODAY - timedelta(days=42)).strftime("%Y-%m-%d"), TODAY.strftime("%Y-%m-%d")
    )

    assert not auctions.empty, f"{name} returned no auctions"
    for column in ("Auction Date", "Security Type", "High Yield", "Bid-to-Cover Ratio"):
        assert column in auctions.columns, f"{name} has no {column} column"
    assert set(auctions["Security Type"]) & {
        "Bill",
        "Note",
        "Bond",
    }, f"{name} has no bill, note or bond auctions"
    bid_to_cover = pd.to_numeric(
        auctions["Bid-to-Cover Ratio"], errors="coerce"
    ).dropna()
    assert (
        (bid_to_cover > 1) & (bid_to_cover < 10)
    ).all(), f"{name} has an implausible bid-to-cover ratio"


@pytest.mark.parametrize("name", ["TreasuryDirect auction results"])
def test_treasurydirect_auction_results(name):
    # The recent auctions the Fiscal Data API has not published yet come from here.
    results = treasurydirect_model.get_auction_results(
        (TODAY - timedelta(days=42)).strftime("%Y-%m-%d"), TODAY.strftime("%Y-%m-%d")
    )

    assert not results.empty, f"{name} returned no auctions"
    for column in treasurydirect_model.AUCTION_RESULT_FIELDS.values():
        assert column in results.columns, f"{name} has no {column} field"
    bid_to_cover = pd.to_numeric(
        results["bid_to_cover_ratio"], errors="coerce"
    ).dropna()
    assert not bid_to_cover.empty, f"{name} has no auction with results"
    assert (
        (bid_to_cover > 1) & (bid_to_cover < 10)
    ).all(), f"{name} has an implausible bid-to-cover ratio"


@pytest.mark.parametrize("name", ["FINRA short sale volume"])
def test_finra_short_sale_volume(name):
    # FINRA publishes a file every trading day, so the last two weeks hold several.
    volumes = finra_model.collect_short_volume(
        ["AAPL"],
        (TODAY - timedelta(days=14)).strftime("%Y-%m-%d"),
        TODAY.strftime("%Y-%m-%d"),
    )["AAPL"]

    assert not volumes.empty, f"{name} returned no days for AAPL"

    latest = volumes.index[-1].to_timestamp()
    assert latest >= pd.Timestamp(
        TODAY - timedelta(days=DAILY_MAX_AGE_DAYS)
    ), f"{name} is not current: the latest day is {volumes.index[-1]}"

    ratio = volumes["Short Volume"] / volumes["Total Volume"]
    assert ratio.between(0.05, 0.95).all(), f"{name} has an implausible short ratio"
