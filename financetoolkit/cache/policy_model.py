"""Policy Module"""

__docformat__ = "google"

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

DAY = 86400

# Spelled exactly as `enforce_source` spells them, so one word works in both.
FINANCIAL_MODELING_PREP = "FinancialModelingPrep"
YAHOO_FINANCE = "YahooFinance"
FRED = "FRED"
OECD = "OECD"
GLOBAL_MACRO_DATABASE = "GlobalMacroDatabase"
EUROPEAN_CENTRAL_BANK = "EuropeanCentralBank"
FEDERAL_RESERVE = "FederalReserve"
KEN_FRENCH = "KenFrench"
GLOBAL_Q = "GlobalQ"
PASTOR = "Pastor"
MCP = "MCP"
EUROSTAT = "Eurostat"
BANK_FOR_INTERNATIONAL_SETTLEMENTS = "BIS"
BANK_OF_ENGLAND = "BankOfEngland"
BANK_OF_JAPAN = "BankOfJapan"
JAPAN_MINISTRY_OF_FINANCE = "JapanMinistryOfFinance"
OFFICE_FOR_NATIONAL_STATISTICS = "ONS"
STATISTICS_BUREAU_OF_JAPAN = "StatisticsBureauOfJapan"
US_TREASURY = "USTreasury"
BUREAU_OF_LABOR_STATISTICS = "BLS"
FREDDIE_MAC = "FreddieMac"
DEPARTMENT_OF_LABOR = "DepartmentOfLabor"
CENSUS_BUREAU = "CensusBureau"
BUREAU_OF_ECONOMIC_ANALYSIS = "BEA"
FEDERAL_RESERVE_BOARD = "FederalReserveBoard"
# Named in the sources of the Cleveland Fed inflation measures, which are retrieved (and cached) through FRED.
CLEVELAND_FED = "ClevelandFed"
NATIONAL_BUREAU_OF_ECONOMIC_RESEARCH = "NBER"
IBGE = "IBGE"
BUNDESBANK = "Bundesbank"
BANK_OF_CANADA = "BankOfCanada"
RIKSBANK = "Riksbank"
NORGES_BANK = "NorgesBank"
EIOPA = "EIOPA"
INTERNATIONAL_MONETARY_FUND = "IMF"
SHILLER = "Shiller"
WORLD_BANK = "WorldBank"
# Named in the sources of the Global SDG Indicators Database of the United Nations Statistics Division.
UNITED_NATIONS = "UnitedNations"
INTERNATIONAL_LABOUR_ORGANIZATION = "ILO"
IMF_PORTWATCH = "IMFPortWatch"
CBOE = "Cboe"
STOXX = "STOXX"
RESERVE_BANK_OF_AUSTRALIA = "ReserveBankOfAustralia"
EEX = "EEX"
ESMA = "ESMA"
DTCC = "DTCC"
FINANCE_DATABASE = "FinanceDatabase"
NGFS = "NGFS"
MACROHISTORY = "Macrohistory"
DE_NEDERLANDSCHE_BANK = "DeNederlandscheBank"
EUROPEAN_SYSTEMIC_RISK_BOARD = "ESRB"
DAMODARAN = "Damodaran"
FINRA = "FINRA"
FEDERAL_HOUSING_FINANCE_AGENCY = "FHFA"
OFFICE_OF_FINANCIAL_RESEARCH = "OFR"
ECONOMIC_POLICY_UNCERTAINTY = "EconomicPolicyUncertainty"
GEOPOLITICAL_RISK = "GeopoliticalRisk"
# Named in the sources of the Chicago Fed indices, which are retrieved (and cached) through FRED.
CHICAGO_FED = "ChicagoFed"
# Named in the sources of the GDPNow nowcast, which is retrieved (and cached) through FRED.
ATLANTA_FED = "AtlantaFed"
# Named beside the New York Fed in the sources of its Survey of Consumer Expectations, whose
# licence asks every presentation of the data to name the survey.
CONSUMER_EXPECTATIONS_SURVEY = "SurveyOfConsumerExpectations"

# The market risk premium is published per country, so it is one cache entry. The name
# marks the premiums as decimals, so an entry holding percentages under another name is
# never read back as decimals.
MARKET_RISK_PREMIUM_ENTITY = "global_decimals"


@dataclass(frozen=True)
class CachePolicy:
    """
    Freshness rules for a single dataset.

    Two independent knobs are needed because financial time series age in two
    different ways. Observations far in the past are effectively immutable, so
    re-requesting them wastes API credits; the observations near the end of the
    series are not, because the current bar is unfinished, statistical agencies
    revise their releases for months, and issuers restate their filings.

    The two settings answer different questions. The time-to-live decides *whether*
    a stored range is refreshed at all, so repeated runs inside that window make no
    external calls whatsoever. The revision window decides *how much* is re-requested
    once it is refreshed, so a daily rerun asks for the volatile tail rather than
    the entire history again.

    Attributes:
        ttl_seconds (int): How long a stored range is served without contacting the
            source at all.
        revision_days (int): How many days back from today are re-requested once the
            stored range has gone stale; a stored range that ends before them is not. Zero means the whole
            stale range is requested again, which is the right behaviour for sources
            that cannot be queried by date range anyway.
        settles_at_close (bool): Whether the data holds a bar per trading day. The bar
            of a session that is still trading changes until the close, so such a day
            is only recorded as covered once every session has closed (see
            `get_last_closed_session`) and is requested again until then.
    """

    ttl_seconds: int
    revision_days: int = 0
    settles_at_close: bool = False


# The last major exchanges to close (New York, Toronto) close at 16:00 New York time; the
# half hour after it leaves time for the end-of-day bar to be published.
SESSION_CLOSE = time(16, 30)
SESSION_ZONE = ZoneInfo("America/New_York")


def get_last_closed_session(now: datetime | None = None) -> date:
    """
    The last day whose trading sessions have all closed, everywhere.

    A daily bar fetched during the session is a snapshot of the latest price, not the
    close, so a day only counts as final from 16:30 New York time, half an hour after the
    last major exchanges have closed. Exchanges further east close earlier on the same
    date.

    Args:
        now (datetime | None): The moment to judge, with a time zone. Defaults to None,
            which uses the current time; mainly useful for testing.

    Returns:
        date: The last date whose daily bars are final.
    """
    local = (now or datetime.now(SESSION_ZONE)).astimezone(SESSION_ZONE)

    return (
        local.date()
        if local.time() >= SESSION_CLOSE
        else local.date() - timedelta(days=1)
    )


# Point-in-time data has no date range, so only the TTL applies.
DEFAULT_POLICY = CachePolicy(ttl_seconds=DAY)

POLICIES: dict[str, CachePolicy] = {
    # Splits and dividends restate recent bars, so only the last week is re-requested.
    f"{FINANCIAL_MODELING_PREP}.historical": CachePolicy(
        ttl_seconds=DAY, revision_days=7, settles_at_close=True
    ),
    f"{YAHOO_FINANCE}.historical": CachePolicy(
        ttl_seconds=DAY, revision_days=7, settles_at_close=True
    ),
    # Intraday bars move continuously. Those of Yahoo Finance are not cached: it keeps them for a
    # short time, so what is stored would soon have gaps.
    f"{FINANCIAL_MODELING_PREP}.intraday": CachePolicy(
        ttl_seconds=900, revision_days=2
    ),
    # Filings are restated and take no date range, so a refresh asks for everything.
    f"{FINANCIAL_MODELING_PREP}.statements": CachePolicy(ttl_seconds=DAY),
    f"{YAHOO_FINANCE}.statements": CachePolicy(ttl_seconds=DAY),
    f"{YAHOO_FINANCE}.reported_currencies": CachePolicy(ttl_seconds=DAY),
    # Company descriptors barely move.
    f"{FINANCIAL_MODELING_PREP}.profile": CachePolicy(ttl_seconds=30 * DAY),
    # The statement currency and fiscal year end, Yahoo Finance's part of the profile.
    f"{YAHOO_FINANCE}.company_information": CachePolicy(ttl_seconds=30 * DAY),
    f"{FINANCIAL_MODELING_PREP}.rating": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.quote": CachePolicy(ttl_seconds=60),
    f"{FINANCIAL_MODELING_PREP}.analyst_estimates": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.earnings_calendar": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.dividend_calendar": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.esg_scores": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.esg_ratings": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.revenue_geographic_segmentation": CachePolicy(
        ttl_seconds=7 * DAY
    ),
    f"{FINANCIAL_MODELING_PREP}.revenue_product_segmentation": CachePolicy(
        ttl_seconds=7 * DAY
    ),
    f"{FINANCIAL_MODELING_PREP}.market_risk_premium": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.commitment_of_traders": CachePolicy(ttl_seconds=DAY),
    # Leadership, listed notes and filings-based figures change a few times a year at most.
    f"{FINANCIAL_MODELING_PREP}.executives": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.executive_compensation": CachePolicy(
        ttl_seconds=7 * DAY
    ),
    f"{FINANCIAL_MODELING_PREP}.company_notes": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.employee_count": CachePolicy(ttl_seconds=7 * DAY),
    f"{FINANCIAL_MODELING_PREP}.mergers_acquisitions": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.stock_splits": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.shares_float": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.insider_trade_statistics": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.institutional_ownership": CachePolicy(ttl_seconds=DAY),
    # Disclosed within days (13D/13G) to weeks (STOCK Act trades, N-PORT holdings).
    f"{FINANCIAL_MODELING_PREP}.congressional_trades": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.beneficial_ownership": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.mutual_fund_holders": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.stock_grades": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.price_targets": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.price_target_history": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.analyst_recommendations": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.analyst_consensus": CachePolicy(ttl_seconds=DAY),
    # Fund holdings and allocations are republished daily by most issuers.
    f"{FINANCIAL_MODELING_PREP}.etf_holdings": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.etf_holders": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.etf_information": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.etf_country_weightings": CachePolicy(ttl_seconds=DAY),
    f"{FINANCIAL_MODELING_PREP}.etf_sector_weightings": CachePolicy(ttl_seconds=DAY),
    # A published transcript never changes, so each one is kept for a year; which
    # transcripts make up the latest selection does change with every new call.
    f"{FINANCIAL_MODELING_PREP}.earnings_call_transcripts": CachePolicy(
        ttl_seconds=365 * DAY
    ),
    f"{FINANCIAL_MODELING_PREP}.earnings_call_transcripts_selection": CachePolicy(
        ttl_seconds=DAY
    ),
    f"{FINANCIAL_MODELING_PREP}.treasury_rates": CachePolicy(
        ttl_seconds=DAY, revision_days=7
    ),
    # Short lived because several are intraday movers rather than static lists.
    f"{FINANCIAL_MODELING_PREP}.discovery": CachePolicy(ttl_seconds=3600),
    # Whether an exchange is open changes with the clock.
    f"{FINANCIAL_MODELING_PREP}.market_hours": CachePolicy(ttl_seconds=60),
    # Sector averages of a fiscal year, which change once a year at most.
    f"{FINANCIAL_MODELING_PREP}.esg_benchmark": CachePolicy(ttl_seconds=7 * DAY),
    # Probed on every construction, so a short lifetime removes almost all the calls.
    f"{FINANCIAL_MODELING_PREP}.subscription_plan": CachePolicy(ttl_seconds=3600),
    # Describes the instrument rather than its price, so it barely changes.
    f"{YAHOO_FINANCE}.historical_statistics": CachePolicy(ttl_seconds=30 * DAY),
    # Chains move continuously while open; the expiry list is stable far longer.
    f"{YAHOO_FINANCE}.option_chain": CachePolicy(ttl_seconds=900),
    f"{YAHOO_FINANCE}.option_expiries": CachePolicy(ttl_seconds=DAY),
    # A forward curve fetches one contract per delivery month, so cache per contract.
    f"{YAHOO_FINANCE}.futures": CachePolicy(
        ttl_seconds=DAY, revision_days=7, settles_at_close=True
    ),
    # Macro sources revise heavily and publish on a lag, so the tail stays long.
    f"{FRED}.series": CachePolicy(ttl_seconds=DAY, revision_days=365),
    # A first release never changes, but a month or quarter is first published up to a year
    # after it (GDP, the quarterly series), so the last year is asked for again once a day.
    f"{FRED}.first_release": CachePolicy(ttl_seconds=DAY, revision_days=365),
    f"{OECD}.query": CachePolicy(ttl_seconds=DAY, revision_days=1095),
    f"{GLOBAL_MACRO_DATABASE}.dataset": CachePolicy(ttl_seconds=7 * DAY),
    # Full history per series and no date range accepted, so only a TTL applies.
    f"{EUROPEAN_CENTRAL_BANK}.series": CachePolicy(ttl_seconds=DAY),
    f"{FEDERAL_RESERVE}.rate": CachePolicy(ttl_seconds=DAY),
    f"{FEDERAL_RESERVE}.series": CachePolicy(ttl_seconds=DAY),
    # Statistical offices and central banks that publish a series whole and revise its
    # recent past; most release daily or monthly, so a day keeps the data current.
    # A rerun only asks for the revision window: a year of monthly releases for Eurostat,
    # a month of daily rates for the central banks.
    f"{EUROSTAT}.dataset": CachePolicy(ttl_seconds=DAY, revision_days=365),
    # A yearly dataset is first published one to two years after its year and revised
    # back as long, so its window is that of the OECD's yearly figures.
    f"{EUROSTAT}.yearly_dataset": CachePolicy(ttl_seconds=DAY, revision_days=1095),
    f"{BANK_FOR_INTERNATIONAL_SETTLEMENTS}.dataset": CachePolicy(
        ttl_seconds=DAY, revision_days=31
    ),
    f"{BANK_FOR_INTERNATIONAL_SETTLEMENTS}.consumer_prices": CachePolicy(
        ttl_seconds=DAY, revision_days=365
    ),
    f"{BANK_FOR_INTERNATIONAL_SETTLEMENTS}.exchange_rates": CachePolicy(
        ttl_seconds=DAY, revision_days=31
    ),
    f"{BANK_FOR_INTERNATIONAL_SETTLEMENTS}.commercial_property": CachePolicy(
        ttl_seconds=7 * DAY, revision_days=731
    ),
    # Quarterly credit statistics, published about three months after the quarter and
    # revised back years when GDP or the credit series are revised.
    f"{BANK_FOR_INTERNATIONAL_SETTLEMENTS}.credit": CachePolicy(
        ttl_seconds=7 * DAY, revision_days=731
    ),
    f"{BANK_OF_ENGLAND}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    # A workbook of a closed span of years no longer changes; the one running to the
    # present is republished monthly and the current month daily.
    f"{BANK_OF_ENGLAND}.curve_workbook": CachePolicy(ttl_seconds=365 * DAY),
    f"{BANK_OF_ENGLAND}.curve_workbook_current": CachePolicy(ttl_seconds=7 * DAY),
    f"{BANK_OF_ENGLAND}.curve_listing": CachePolicy(ttl_seconds=30 * DAY),
    # The millennium dataset is not updated anymore.
    f"{BANK_OF_ENGLAND}.millennium": CachePolicy(ttl_seconds=365 * DAY),
    f"{BANK_OF_ENGLAND}.curve_current_month": CachePolicy(ttl_seconds=DAY),
    f"{BANK_OF_JAPAN}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    f"{BANK_OF_JAPAN}.price_index": CachePolicy(ttl_seconds=DAY),
    f"{EUROPEAN_CENTRAL_BANK}.economics_series": CachePolicy(
        ttl_seconds=DAY, revision_days=31
    ),
    f"{JAPAN_MINISTRY_OF_FINANCE}.yields": CachePolicy(ttl_seconds=DAY),
    f"{OFFICE_FOR_NATIONAL_STATISTICS}.series": CachePolicy(ttl_seconds=DAY),
    f"{STATISTICS_BUREAU_OF_JAPAN}.series": CachePolicy(ttl_seconds=DAY),
    # The keyless BLS API allows 25 requests a day, so the latest releases are fetched once.
    f"{BUREAU_OF_LABOR_STATISTICS}.series": CachePolicy(ttl_seconds=DAY),
    # The consumer prices are one request for every measure, kept for six hours so the
    # month a release publishes appears the same day.
    f"{BUREAU_OF_LABOR_STATISTICS}.consumer_prices": CachePolicy(ttl_seconds=DAY // 4),
    # A past year or archived period of the Treasury yield curve is final; only the current
    # year changes.
    # The swap trades DTCC disseminated on a day, published once the day is over.
    # Kept as a local database of its own, whose time of the last check the days count from.
    f"{FINANCE_DATABASE}.instruments": CachePolicy(ttl_seconds=DAY),
    f"{DTCC}.swap_trades": CachePolicy(ttl_seconds=365 * DAY),
    f"{US_TREASURY}.par_yield_curve": CachePolicy(ttl_seconds=DAY),
    f"{US_TREASURY}.par_yield_curve_year": CachePolicy(ttl_seconds=30 * DAY),
    f"{US_TREASURY}.par_yield_curve_real": CachePolicy(ttl_seconds=DAY),
    f"{US_TREASURY}.par_yield_curve_real_year": CachePolicy(ttl_seconds=30 * DAY),
    # Auctions are added several times a week; a past year's results are final.
    f"{US_TREASURY}.auctions": CachePolicy(ttl_seconds=DAY),
    f"{US_TREASURY}.auctions_year": CachePolicy(ttl_seconds=30 * DAY),
    # TreasuryDirect's auctions of a kind of security (FRN spreads, TIPS reference CPIs, the
    # 13-week bill rates that index the FRNs) change with each auction.
    f"{US_TREASURY}.securities": CachePolicy(ttl_seconds=DAY),
    # The FedInvest prices of a day are completed with the end-of-day price the next
    # business day; a day that has them is final.
    f"{US_TREASURY}.fedinvest_prices": CachePolicy(ttl_seconds=3600),
    f"{US_TREASURY}.fedinvest_prices_final": CachePolicy(ttl_seconds=365 * DAY),
    f"{FREDDIE_MAC}.series": CachePolicy(ttl_seconds=DAY),
    f"{DEPARTMENT_OF_LABOR}.series": CachePolicy(ttl_seconds=DAY),
    f"{CENSUS_BUREAU}.series": CachePolicy(ttl_seconds=DAY),
    f"{BUREAU_OF_ECONOMIC_ANALYSIS}.series": CachePolicy(ttl_seconds=DAY),
    # The HQM curve is published monthly in files of five years; a past file is final.
    f"{US_TREASURY}.hqm": CachePolicy(ttl_seconds=DAY),
    f"{US_TREASURY}.hqm_years": CachePolicy(ttl_seconds=30 * DAY),
    f"{IBGE}.series": CachePolicy(ttl_seconds=DAY),
    # Daily bond yields; a rerun only asks for the last month, since yields are not revised
    # but a holiday or late publication can leave the latest days open.
    f"{BUNDESBANK}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    f"{BUNDESBANK}.linker_listing": CachePolicy(ttl_seconds=7 * DAY),
    f"{BANK_OF_CANADA}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    f"{RIKSBANK}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    f"{NORGES_BANK}.series": CachePolicy(ttl_seconds=DAY, revision_days=31),
    # A published EIOPA release never changes; which releases exist does, monthly.
    f"{EIOPA}.release": CachePolicy(ttl_seconds=365 * DAY),
    f"{EIOPA}.releases": CachePolicy(ttl_seconds=DAY),
    # Republished monthly with the full daily history.
    f"{EIOPA}.symmetric_adjustment": CachePolicy(ttl_seconds=7 * DAY),
    f"{INTERNATIONAL_MONETARY_FUND}.codelist_raw": CachePolicy(ttl_seconds=30 * DAY),
    # Updated about once a month.
    f"{SHILLER}.stock_market_data": CachePolicy(ttl_seconds=7 * DAY),
    # The Pink Sheet is updated in the first days of every month.
    f"{WORLD_BANK}.commodity_prices": CachePolicy(ttl_seconds=7 * DAY),
    # The World Development Indicators are yearly, updated a few times a year, and the list
    # of economies and aggregates rarely changes.
    f"{WORLD_BANK}.indicator": CachePolicy(ttl_seconds=7 * DAY),
    f"{WORLD_BANK}.economies": CachePolicy(ttl_seconds=30 * DAY),
    # The Global SDG Indicators Database is released a few times a year, each series whole.
    f"{UNITED_NATIONS}.series": CachePolicy(ttl_seconds=7 * DAY),
    f"{UNITED_NATIONS}.areas": CachePolicy(ttl_seconds=30 * DAY),
    # The ILO modelled estimates are yearly, re-estimated a few times a year.
    f"{INTERNATIONAL_LABOUR_ORGANIZATION}.indicator": CachePolicy(ttl_seconds=7 * DAY),
    # PortWatch adds the latest days once a week, on Tuesdays, and the chokepoints rarely.
    f"{IMF_PORTWATCH}.chokepoint_transits": CachePolicy(ttl_seconds=DAY),
    f"{IMF_PORTWATCH}.chokepoints": CachePolicy(ttl_seconds=30 * DAY),
    # Index histories published whole, one file per index, updated after every close.
    f"{CBOE}.index": CachePolicy(ttl_seconds=DAY),
    f"{STOXX}.index": CachePolicy(ttl_seconds=DAY),
    f"{RESERVE_BANK_OF_AUSTRALIA}.table": CachePolicy(ttl_seconds=DAY),
    # One workbook per year of EU carbon allowance auctions; past years do not change.
    f"{EEX}.auction_year": CachePolicy(ttl_seconds=365 * DAY),
    f"{EEX}.auction_current_year": CachePolicy(ttl_seconds=DAY),
    # Rating statistics are published twice a year.
    f"{ESMA}.statistics": CachePolicy(ttl_seconds=30 * DAY),
    # Scenario vintages are fixed once published; a new phase is a new database.
    f"{NGFS}.runs": CachePolicy(ttl_seconds=30 * DAY),
    f"{NGFS}.timeseries": CachePolicy(ttl_seconds=30 * DAY),
    f"{MACROHISTORY}.dataset": CachePolicy(ttl_seconds=90 * DAY),
    f"{DE_NEDERLANDSCHE_BANK}.scenario_set": CachePolicy(ttl_seconds=30 * DAY),
    f"{DE_NEDERLANDSCHE_BANK}.listing": CachePolicy(ttl_seconds=7 * DAY),
    f"{EUROPEAN_SYSTEMIC_RISK_BOARD}.scenario": CachePolicy(ttl_seconds=30 * DAY),
    f"{EUROPEAN_SYSTEMIC_RISK_BOARD}.listing": CachePolicy(ttl_seconds=7 * DAY),
    # The default spreads of the synthetic rating table are updated once a year.
    f"{DAMODARAN}.synthetic_ratings": CachePolicy(ttl_seconds=30 * DAY),
    # The industry datasets are updated every January.
    f"{DAMODARAN}.industry_statistics": CachePolicy(ttl_seconds=30 * DAY),
    f"{DAMODARAN}.industry_betas": CachePolicy(ttl_seconds=30 * DAY),
    # An archived year of the industry datasets is never changed again.
    f"{DAMODARAN}.industry_beta_archive": CachePolicy(ttl_seconds=365 * DAY),
    # The company list is updated with the industry datasets, every January, and is 22 MB.
    f"{DAMODARAN}.company_industries": CachePolicy(ttl_seconds=30 * DAY),
    # The implied equity risk premium is updated at the start of every month.
    f"{DAMODARAN}.implied_equity_risk_premium": CachePolicy(ttl_seconds=DAY),
    # Every January, with the occasional correction in the weeks after.
    f"{DAMODARAN}.country_risk_premiums": CachePolicy(ttl_seconds=7 * DAY),
    f"{FEDERAL_RESERVE_BOARD}.scenario": CachePolicy(ttl_seconds=30 * DAY),
    # The fitted Treasury curves and the Kim-Wright term premia are updated every week, as one
    # file per curve with the full daily history.
    f"{FEDERAL_RESERVE_BOARD}.yield_curve": CachePolicy(ttl_seconds=DAY),
    # A published day of short sale volume does not change, but FINRA publishes the file of
    # a day in the evening, so once a day has passed the last week is asked for again.
    f"{FINRA}.short_volume": CachePolicy(ttl_seconds=DAY, revision_days=7),
    # FINRA publishes a settlement date of short interest about a week and a half after it and
    # revises the cycle before it, so once a day has passed the last month is asked for again.
    f"{FINRA}.short_interest": CachePolicy(ttl_seconds=DAY, revision_days=31),
    # The National Mortgage Database statistics are published once a quarter, about three
    # months after the quarter ends, as one file with the full history.
    f"{FEDERAL_HOUSING_FINANCE_AGENCY}.outstanding_mortgages": CachePolicy(
        ttl_seconds=7 * DAY
    ),
    f"{INTERNATIONAL_MONETARY_FUND}.consumer_prices_by_code": CachePolicy(
        ttl_seconds=DAY, revision_days=365
    ),
    # Government finance, national accounts, the international investment position and
    # end-of-period exchange rates, published quarterly or yearly and revised back years
    # when a country revises its national accounts or balance of payments. Stored
    # by IMF code under a name of its own, so that no entry stored under "government_finance",
    # read while a series without observations (<Series .../>) took the observations of the
    # series after it, is ever served: its revision window would never reach the older
    # misread years.
    f"{INTERNATIONAL_MONETARY_FUND}.series_by_code": CachePolicy(
        ttl_seconds=7 * DAY, revision_days=1095
    ),
    f"{EUROPEAN_CENTRAL_BANK}.convergence_yields": CachePolicy(
        ttl_seconds=DAY, revision_days=93
    ),
    f"{FEDERAL_RESERVE_BOARD}.series": CachePolicy(ttl_seconds=DAY),
    # The NBER dates a turning point months after the fact, a few times a decade.
    f"{NATIONAL_BUREAU_OF_ECONOMIC_RESEARCH}.business_cycle_dates": CachePolicy(
        ttl_seconds=7 * DAY
    ),
    # The Ken French factor files are published monthly as a single zip archive; named "factors_decimal" because the loaders were corrected to divide the published percentages by 100, and the rename is what stops a cache warmed by an older release from serving percent-scaled factors against decimal returns, so the policy has to follow that rename or the archive falls back to the one day default and is re-downloaded every day.  # noqa: E501
    f"{KEN_FRENCH}.factors_decimal": CachePolicy(ttl_seconds=7 * DAY),
    # The portfolio files are republished monthly with the factor files.
    f"{KEN_FRENCH}.portfolios_decimal": CachePolicy(ttl_seconds=7 * DAY),
    # The q-factors are republished once a year and the Pastor-Stambaugh liquidity factor a few times a year;
    # the Financial Accounts every quarter, revising earlier quarters.
    f"{GLOBAL_Q}.factors": CachePolicy(ttl_seconds=7 * DAY),
    f"{PASTOR}.liquidity": CachePolicy(ttl_seconds=7 * DAY),
    f"{FEDERAL_RESERVE_BOARD}.financial_accounts": CachePolicy(ttl_seconds=7 * DAY),
    # The OFR Financial Stress Index is republished whole every business day, two days behind.
    f"{OFFICE_OF_FINANCIAL_RESEARCH}.financial_stress_index": CachePolicy(
        ttl_seconds=DAY
    ),
    # The Economic Policy Uncertainty and Geopolitical Risk files are monthly, republished
    # whole at the start of every month (the US news-based index a few days into it).
    f"{ECONOMIC_POLICY_UNCERTAINTY}.index": CachePolicy(ttl_seconds=DAY),
    f"{GEOPOLITICAL_RISK}.index": CachePolicy(ttl_seconds=DAY),
    # The Daily Treasury Statement adds a business day every afternoon, a day behind.
    f"{US_TREASURY}.operating_cash_balance": CachePolicy(ttl_seconds=DAY),
    # Central bank balance sheets, republished whole: weekly for the Federal Reserve (H.4.1,
    # Thursday), the Eurosystem (Tuesday), the Bank of Canada and the RBA, monthly for the
    # Bank of Japan and quarterly, about five quarters late, for the Bank of England.
    f"{FEDERAL_RESERVE_BOARD}.balance_sheet": CachePolicy(ttl_seconds=DAY),
    f"{EUROPEAN_CENTRAL_BANK}.balance_sheet": CachePolicy(ttl_seconds=DAY),
    f"{BANK_OF_JAPAN}.balance_sheet": CachePolicy(ttl_seconds=DAY),
    f"{BANK_OF_ENGLAND}.balance_sheet": CachePolicy(ttl_seconds=7 * DAY),
    f"{BANK_OF_CANADA}.balance_sheet": CachePolicy(ttl_seconds=DAY),
    # The New York Fed re-estimates the natural rate of interest once a quarter and
    # publishes the Survey of Consumer Expectations once a month.
    f"{FEDERAL_RESERVE}.natural_rate": CachePolicy(ttl_seconds=7 * DAY),
    f"{FEDERAL_RESERVE}.consumer_expectations": CachePolicy(ttl_seconds=DAY),
    # Computed MCP tool responses layered on top of the source caches.
    f"{MCP}.tool": CachePolicy(ttl_seconds=DAY),
    f"{MCP}.tool_messages": CachePolicy(ttl_seconds=DAY),
}


def get_policy(source: str, dataset: str) -> CachePolicy:
    """
    Look up the freshness policy for a source and dataset combination.

    Args:
        source (str): The external data source, e.g. "fmp".
        dataset (str): The dataset within that source, e.g. "historical".

    Returns:
        CachePolicy: The registered policy, or a conservative default when the
            combination is not registered.
    """
    return POLICIES.get(f"{source}.{dataset}", DEFAULT_POLICY)


def register_policy(source: str, dataset: str, policy: CachePolicy) -> None:
    """
    Register or override the freshness policy for a source and dataset.

    Args:
        source (str): The external data source.
        dataset (str): The dataset within that source.
        policy (CachePolicy): The policy to apply.
    """
    POLICIES[f"{source}.{dataset}"] = policy
