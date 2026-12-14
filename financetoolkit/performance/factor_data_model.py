"""Factor Data Model (q-factors, the Pastor-Stambaugh liquidity factor and broker-dealer leverage)"""

__docformat__ = "google"

import io
import re

import numpy as np
import pandas as pd

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request

# The q-factor data library of Hou, Xue and Zhang (https://global-q.org/factors.html). The
# files carry the last year they cover in their names (q5_factors_daily_2025.csv), so the
# current file is looked up on the factors page. The library is published for research with
# a citation of the papers it comes from and states no further terms.
GLOBAL_Q_FACTORS_PAGE = "https://global-q.org/factors.html"
GLOBAL_Q_FILE_PATTERN = re.compile(r'href="([^"]*q5_factors_daily_\d{4}\.csv)"')

# The columns of the q-factor files: the one-month Treasury bill rate and the market, size,
# investment, return on equity and expected growth factors, in percent.
Q_FACTOR_COLUMNS = {
    "R_F": "RF",
    "R_MKT": "MKT",
    "R_ME": "ME",
    "R_IA": "IA",
    "R_ROE": "ROE",
    "R_EG": "EG",
}

# The factors of each model: the q-factor model of Hou, Xue and Zhang (2015) and the q5
# model of Hou, Mo, Xue and Zhang (2021), which adds expected growth.
Q_FACTOR_MODELS = {
    "q": ["MKT", "ME", "IA", "ROE"],
    "q5": ["MKT", "ME", "IA", "ROE", "EG"],
}

# Lubos Pastor's data page at Chicago Booth, which links the liquidity factors of Pastor and
# Stambaugh (2003) in a file named after the years it covers (liq_data_1962_2025.txt). The
# page publishes the data for public use and states no further terms.
PASTOR_DATA_PAGE = "https://faculty.chicagobooth.edu/lubos-pastor/data"
PASTOR_FILE_PATTERN = re.compile(r'href="([^"]*liq_data_\d{4}_\d{4}\.txt)"')
PASTOR_HOST = "https://faculty.chicagobooth.edu"
PASTOR_COLUMNS = ["Level", "Innovation", "Traded"]

# Pastor marks a month without a value with -99 (the traded factor starts in 1968).
PASTOR_MISSING_VALUE = -99

# The quarterly balance sheet of security brokers and dealers in the Financial Accounts of the
# United States (Z.1, table S.125s3, formerly L.129 and L.130), as the Federal Reserve Board's
# Data Download Program publishes it. Data of the Board is in the public domain
# (https://www.federalreserve.gov/disclaimer.htm).
BROKER_DEALER_URL = (
    "https://www.federalreserve.gov/datadownload/Output.aspx?rel=Z1"
    "&series=ce67beb8168e2063c9532985d7eb1ab1&lastobs=&from=&to=&filetype=csv"
    "&label=include&layout=seriescolumn&type=package"
)
BROKER_DEALER_SERIES = {
    "FL664090005.Q": "Total Financial Assets",
    "FL664190005.Q": "Total Liabilities",
}


def find_linked_file(page_url: str, pattern: re.Pattern, host: str = "") -> str:
    """
    Find the URL of a data file on the page that links it, for a publisher that names its
    files after the years they cover.

    Args:
        page_url (str): The page that links the file.
        pattern (re.Pattern): The pattern of the link, with the link as its first group.
        host (str, optional): Put in front of a link relative to the site. Defaults to "",
            which puts the scheme and host of `page_url` in front of it.

    Returns:
        str: The URL of the file.

    Raises:
        ValueError: When the page does not link the file, which means it changed its layout.
    """
    page = get_request(page_url, timeout=30, extra_headers=TOOLKIT_HEADERS).text
    match = pattern.search(page)

    if match is None:
        raise ValueError(
            f"{page_url} does not link the data file any more, which means the page changed "
            "its layout."
        )

    link = match.group(1)

    if link.startswith("http"):
        return link

    return (host or re.match(r"https?://[^/]+", page_url).group(0)) + link


def read_q_factor_file(text: str) -> pd.DataFrame:
    """
    Read the daily q-factor file of Hou, Xue and Zhang into daily factor returns as decimals.

    Args:
        text (str): The CSV file, with a date column (YYYY-MM-DD) and the factors in percent.

    Returns:
        pd.DataFrame: The RF, MKT, ME, IA, ROE and EG columns as decimals, indexed by day.

    Raises:
        ValueError: When the file misses one of the expected columns.
    """
    data = pd.read_csv(io.StringIO(text))
    require_columns(data, {"date", *Q_FACTOR_COLUMNS}, "q-factors")

    factors = data[list(Q_FACTOR_COLUMNS)].rename(columns=Q_FACTOR_COLUMNS)
    factors = factors.apply(pd.to_numeric, errors="coerce")
    factors.index = pd.PeriodIndex(pd.to_datetime(data["date"].astype(str)), freq="D")
    factors.index.name = "Date"

    # The library publishes the factors in percent while returns are decimals.
    return factors.dropna(how="all").sort_index() / 100


def fetch_q_factor_dataset() -> pd.DataFrame:
    """
    Download the daily q-factor file named on the factors page of global-q.org.

    Returns:
        pd.DataFrame: The daily factors as decimals.
    """
    url = find_linked_file(GLOBAL_Q_FACTORS_PAGE, GLOBAL_Q_FILE_PATTERN)

    return read_q_factor_file(
        get_request(url, timeout=60, extra_headers=TOOLKIT_HEADERS).text
    )


def obtain_q_factor_dataset() -> pd.DataFrame:
    """
    Obtain the q-factors of Hou, Xue and Zhang: the daily returns of the market, size,
    investment, return on equity and expected growth factors and the risk-free rate, of US stocks.

    The q-factor model explains expected returns with the investment and profitability of firms,
    from the investment-based asset pricing theory. Hou, Mo, Xue and Zhang (2021) add the expected
    growth factor for the q5 model. The factors are:

        - Market (MKT): The excess return of the value-weighted market.
        - Size (ME): Small companies minus big companies.
        - Investment (IA): Companies with a low investment-to-assets ratio minus high.
        - Return on Equity (ROE): Companies with a high quarterly return on equity minus low.
        - Expected Growth (EG): Companies with high expected investment-to-assets growth minus low.

    The risk-free rate (RF) is the one-month Treasury bill rate. The library is updated once a
    year, through December of the year before, so the most recent months are missing.

    For more information, see the following papers:

    - Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach."
    Review of Financial Studies, 28(3), 650-705.
    - Hou, K., Mo, H., Xue, C. and Zhang, L. (2021). "An Augmented q-Factor Model with Expected
    Growth." Review of Finance, 25(1), 1-41.

    Returns:
        pd.DataFrame: The RF, MKT, ME, IA, ROE and EG columns as decimals, indexed by day, or an
        empty DataFrame when global-q.org cannot be reached and nothing is cached.

    Raises:
        ValueError: When the factors page or the file changed its layout.
    """
    return collect_cached_data(
        source=policy_model.GLOBAL_Q,
        dataset="factors",
        entity="q5_daily",
        fetch=fetch_q_factor_dataset,
        description="q-factors of Hou, Xue and Zhang",
    )


def read_liquidity_factor_file(text: str) -> pd.DataFrame:
    """
    Read the liquidity factor file of Pastor and Stambaugh into monthly series.

    Args:
        text (str): The text file: notes starting with "%" and then a row per month with the
            month (YYYYMM), the level of aggregate liquidity, its innovation and the traded factor.

    Returns:
        pd.DataFrame: The Level, Innovation and Traded columns, indexed by month, NaN where
        the file has no value.

    Raises:
        ValueError: When the file holds no monthly rows, which means it changed its layout.
    """
    rows = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("%")
    ]
    rows = [row for row in rows if len(row) == len(PASTOR_COLUMNS) + 1]

    if not rows or not all(re.fullmatch(r"\d{6}", row[0]) for row in rows):
        raise ValueError(
            "The liquidity factor file of Pastor and Stambaugh has no rows of a month and three "
            "values, which means it changed its layout."
        )

    factors = pd.DataFrame(
        [row[1:] for row in rows],
        columns=PASTOR_COLUMNS,
        index=pd.PeriodIndex([f"{row[0][:4]}-{row[0][4:]}" for row in rows], freq="M"),
    ).apply(pd.to_numeric, errors="coerce")
    factors.index.name = "Date"

    return factors.mask(factors == PASTOR_MISSING_VALUE).sort_index()


def fetch_liquidity_factor_dataset() -> pd.DataFrame:
    """
    Download the liquidity factor file linked on Lubos Pastor's data page.

    Returns:
        pd.DataFrame: The monthly liquidity series.
    """
    url = find_linked_file(PASTOR_DATA_PAGE, PASTOR_FILE_PATTERN, PASTOR_HOST)

    return read_liquidity_factor_file(
        get_request(url, timeout=60, extra_headers=TOOLKIT_HEADERS).text
    )


def obtain_liquidity_factor_dataset() -> pd.DataFrame:
    """
    Obtain the aggregate liquidity factors of Pastor and Stambaugh (2003): the monthly level of
    US stock market liquidity, its innovations and the traded liquidity factor.

    The level is the average of the stocks' order flow reversal γ (how much of a day's
    volume-signed return reverses the next day), scaled by the market's size; it falls sharply in
    crises (1987, 1998, 2008, March 2020). The innovations are the residuals of an AR(2) model of
    its changes, the non-traded factor the paper's liquidity betas are estimated on. The traded
    factor is the value-weighted return of the decile of stocks with the highest historical
    liquidity betas minus the lowest, from 1968.

    For more information, see the following paper:

    - Pastor, L. and Stambaugh, R. F. (2003). "Liquidity Risk and Expected Stock Returns."
    Journal of Political Economy, 111(3), 642-685.

    Returns:
        pd.DataFrame: The Level, Innovation and Traded (a decimal return) columns, indexed by
        month, or an empty DataFrame when the page cannot be reached and nothing is cached.

    Raises:
        ValueError: When the data page or the file changed its layout.
    """
    return collect_cached_data(
        source=policy_model.PASTOR,
        dataset="liquidity",
        entity="liq_data",
        fetch=fetch_liquidity_factor_dataset,
        description="liquidity factors of Pastor and Stambaugh",
    )


def read_broker_dealer_file(text: str) -> pd.DataFrame:
    """
    Read the Data Download Program file of the broker-dealer balance sheet into quarterly series.

    Args:
        text (str): The CSV file: description rows (the series description, unit, multiplier,
            currency and identifier), a header row starting with "Time Period" that holds the
            series codes and a row per quarter (YYYYQn).

    Returns:
        pd.DataFrame: The Total Financial Assets and Total Liabilities in millions of US dollars,
        indexed by quarter.

    Raises:
        ValueError: When the file is empty or misses one of the series or its header row.
    """
    if not text.strip():
        raise ValueError(
            "The Federal Reserve Board answered with an empty file for the broker-dealer "
            "balance sheet. Try again later."
        )

    lines = text.splitlines()
    header = next(
        (
            number
            for number, line in enumerate(lines)
            if line.strip('"').startswith("Time Period")
        ),
        None,
    )

    if header is None:
        raise ValueError(
            "The Financial Accounts file of the broker-dealer balance sheet has no Time Period "
            "row, which means it changed its layout."
        )

    data = pd.read_csv(io.StringIO("\n".join(lines[header:])), dtype=str)
    require_columns(
        data, {"Time Period", *BROKER_DEALER_SERIES}, "broker-dealer balance sheet"
    )

    balance_sheet = (
        data[list(BROKER_DEALER_SERIES)]
        .rename(columns=BROKER_DEALER_SERIES)
        .apply(pd.to_numeric, errors="coerce")
    )
    balance_sheet.index = pd.PeriodIndex(data["Time Period"], freq="Q")
    balance_sheet.index.name = "Date"

    return balance_sheet.dropna(how="all").sort_index()


def fetch_broker_dealer_balance_sheet() -> pd.DataFrame:
    """
    Download the broker-dealer balance sheet from the Federal Reserve Board.

    Returns:
        pd.DataFrame: The quarterly total financial assets and total liabilities.
    """
    return read_broker_dealer_file(
        get_request(BROKER_DEALER_URL, timeout=60, extra_headers=TOOLKIT_HEADERS).text
    )


def obtain_broker_dealer_balance_sheet() -> pd.DataFrame:
    """
    Obtain the total financial assets and total liabilities of US security brokers and dealers
    per quarter, from the Financial Accounts of the United States (Z.1) of the Federal Reserve.

    Adrian, Etula and Muir (2014) build their broker-dealer leverage from these two series. The
    Financial Accounts are published about ten weeks after each quarter and revise earlier
    quarters.

    Returns:
        pd.DataFrame: The Total Financial Assets and Total Liabilities in millions of US dollars,
        not seasonally adjusted, indexed by quarter, or an empty DataFrame when the Federal
        Reserve Board cannot be reached and nothing is cached.

    Raises:
        ValueError: When the file changed its layout.
    """
    return collect_cached_data(
        source=policy_model.FEDERAL_RESERVE_BOARD,
        dataset="financial_accounts",
        entity="broker_dealers",
        fetch=fetch_broker_dealer_balance_sheet,
        description="broker-dealer balance sheet of the Financial Accounts",
    )


def get_broker_dealer_leverage(
    total_financial_assets: pd.Series, total_liabilities: pd.Series
) -> pd.Series:
    """
    Calculate the leverage of broker-dealers: their total financial assets over their equity, the
    assets minus the liabilities.

    The formula is as follows:

        - Leverage = Total Financial Assets / (Total Financial Assets - Total Liabilities)

    Args:
        total_financial_assets (pd.Series): The total financial assets per quarter.
        total_liabilities (pd.Series): The total liabilities on the same quarters.

    Returns:
        pd.Series: The leverage per quarter, NaN where the equity is not positive (as it was
        in the 1950s, which is why Adrian, Etula and Muir start in 1968).
    """
    equity = total_financial_assets - total_liabilities

    return (total_financial_assets / equity.where(equity > 0)).rename("Leverage")


def get_leverage_factor(
    leverage: pd.Series, start: str | None = "1968Q1", minimum_observations: int = 2
) -> pd.Series:
    """
    Calculate the leverage factor of Adrian, Etula and Muir (2014): the log change in broker-dealer
    leverage per quarter, seasonally adjusted in real time.

    The formula is as follows:

    - Delta Log Leverage_t = ln(Leverage_t) - ln(Leverage(t-1))
    - Leverage Factor_t = Delta Log Leverage_t - mean(Delta Log Leverage_s)

    Where the mean runs over the quarters $$s <= t$$ in the same quarter of the year.

    The seasonal adjustment is the residual of a regression of the log changes on quarterly
    dummies, estimated at each quarter on the data up to that quarter (an expanding window), as in
    the paper, so every value only uses data known at the time. A regression on four quarterly
    dummies fits the average log change of each quarter of the year, so the residual is the
    change minus that average.

    For more information, see the following paper:

    - Adrian, T., Etula, E. and Muir, T. (2014). "Financial Intermediaries and the Cross-Section
    of Asset Returns." Journal of Finance, 69(6), 2557-2596.

    Args:
        leverage (pd.Series): The broker-dealer leverage per quarter, with a quarterly
            PeriodIndex.
        start (str | None, optional): The first quarter of the log changes. Defaults to "1968Q1",
            where the paper starts, as the equity of broker-dealers was negative or very small
            before. None uses every quarter.
        minimum_observations (int, optional): The fewest log changes of a quarter of the year
            the seasonal mean is taken over; earlier quarters are NaN. Defaults to 2.

    Returns:
        pd.Series: The leverage factor per quarter.
    """
    log_changes = np.log(leverage).diff()

    if start is not None:
        log_changes = log_changes.loc[pd.Period(start, freq="Q") :]

    log_changes = log_changes.dropna()
    quarters = log_changes.index.quarter
    grouped = log_changes.groupby(quarters)
    seasonal_mean = grouped.cumsum() / grouped.cumcount().add(1)
    seasonal_mean = seasonal_mean.where(grouped.cumcount() + 1 >= minimum_observations)

    return (log_changes - seasonal_mean).rename("Leverage Factor")
