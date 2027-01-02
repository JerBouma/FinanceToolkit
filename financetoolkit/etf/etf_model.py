"""ETF Analysis Model"""

__docformat__ = "google"

import re

import numpy as np
import pandas as pd

from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.statistics_model import has_variation

logger = get_logger()

# The valuation multiples of the look-through valuation, averaged as weighted harmonic means
# (the multiple of the fund as a whole), and the yields and returns, averaged arithmetically.
MULTIPLES = (
    "Price-to-Earnings",
    "Price-to-Book",
    "Price-to-Sales",
    "Price-to-Free-Cash-Flow",
)
# What the price of every multiple is divided by.
MULTIPLE_BASES = {
    "Price-to-Earnings": "earnings",
    "Price-to-Book": "book values",
    "Price-to-Sales": "sales",
    "Price-to-Free-Cash-Flow": "free cash flows",
}
YIELDS = ("Dividend Yield", "Net Profit Margin")
TOP_HOLDINGS = 10
# The share of the holdings' gross earnings yield (profits and losses alike) below which their
# net earnings yield counts as zero: profits and losses that cancel out leave a multiple that is
# a rounding error rather than a valuation.
CANCELLED_EARNINGS = 1e-9

# A month, abbreviated or in full, as it appears in the expiry of a future.
MONTH = (
    r"(?:JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|AUG(?:UST)?"
    r"|SEP(?:T(?:EMBER)?)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
)
# The expiry of a future: a date ("12/18/2026", "2026-12-18") or a month with or without its
# day and year, apart or attached ("DEC 18 26", "Dec26", "DEC2026", "December 2026").
EXPIRY = rf"(?:\d|{MONTH}(?:[\s-]*\d{{1,4}})*\b)"
# The names of the lines of a fund's holdings that are not a security: cash, collateral,
# pending dividends, margin, the contra lines that offset a future or stand in for a
# contingent value right, futures with an expiry after or before the word (so "Future plc"
# stays a stock) and cash sweep funds (Vanguard's MKTLIQ).
NOT_A_SECURITY = re.compile(
    r"\b(?:COLLATERAL|PENDING|CONTRA|MARGIN|MKTLIQ)\b|\bLIQUIDITY\s+FUND\b"
    rf"|\bFUT(?:URES?)?\b\s+{EXPIRY}|\b{MONTH}[\s-]*\d{{2,4}}\s+FUT(?:URES?)?\b",
    re.IGNORECASE,
)
# What a line without any identifier is named when it is a swap or total return swap, a currency
# forward, a future, a CVR, net other assets, a cash line or a money market sweep. Lines with an
# issuer are never matched against these, so a company with such a word in its name stays.
UNIDENTIFIED_NOT_A_SECURITY = re.compile(
    r"\b(?:SWAPS?|TRS|FWD|FUTR?|FUTURES?|CVR|COLLATERAL|TRSY|TRSRY)\b|\bNET\s+OTHER\s+ASSETS\b"
    r"|\b(?:SYNTHETIC\s+CASH|CASH\s+(?:RESERVE|MAN|MGMT|MANAGEMENT))\b|\bSECURITIES\s+LENDING\b"
    # A future named by its expiry ("Dec26") or as an E-mini, a cash line of a currency code and
    # payables and receivables.
    rf"|\b{MONTH}\d{{2}}\b|\bE-?MINI\b|^\s*[A-Z]{{3}}\s+CASH\b|\bPAYABLES?\b.*\bRECEIVABLES?\b"
    # A margin balance at a broker and a currency pair.
    r"|\bBALANCE\s+WITH\b|^\s*[A-Z]{3}/[A-Z]{3}\s*$",
    re.IGNORECASE,
)
# The format of an ISIN (ISO 6166): a country code, nine characters and a check digit.
ISIN_FORMAT = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}\d$")
# A currency named in full ("US DOLLAR", "JAPANESE YEN", "POUND STERLING") or by its code.
CURRENCY = (
    r"(?:(?:[A-Z.]+\s+){0,2}(?:DOLLARS?|EUROS?|YEN|POUNDS?(?:\s+STERLING)?|STERLING|FRANCS?"
    r"|KRON[AEOR]R?|YUAN|RENMINBI|WON|RUPEES?|PESOS?|REAL|RAND|SHEKELS?|ZLOTY|FORINT|RINGGIT"
    r"|BAHT|LIRA|RUPIAH|RIYAL|SHEQEL|KORUNA|DIRHAM)|USD|EUR|JPY|GBP|CHF|CAD|AUD|HKD|SGD|NZD|SEK|NOK|DKK|CNY|CNH|KRW|INR|MXN"
    r"|BRL|ZAR|TWD|ILS|PLN|HUF|MYR|THB|TRY|IDR)"
)
# A name that is only a currency, or cash with at most a currency and "& Equivalents", so a
# company named after cash ("Cash America") stays a stock.
CASH_OR_CURRENCY = re.compile(
    rf"^\s*(?:{CURRENCY}|(?:{CURRENCY}\s+)?CASH(?:\s+{CURRENCY})?"
    r"(?:\s*(?:&|AND)\s*(?:CASH\s+)?EQUIVALENTS?)?)\s*$",
    re.IGNORECASE,
)


def get_concentration(
    weights: pd.Series, cash_and_derivatives_weight: float = np.nan
) -> pd.Series:
    """
    Calculate how concentrated a fund is in its largest holdings.

    Calculate how concentrated a fund is from the weights of its holdings: the number of holdings, the weight of the
    largest holding and of the ten largest (shares of the fund), the Herfindahl-Hirschman index (the sum of the
    squared weights, after scaling the weights of the holdings to sum to one) and the effective number of holdings
    (one over that index). A fund of 500 holdings whose ten largest make up 40% of it behaves like a fund of far fewer
    stocks; the effective number says how many equally weighted holdings would give the same concentration.

    The weights are those of the securities; the weight of the fund's cash, derivative and
    stub lines (see `is_security`) is passed separately and reported as it is, so what the
    measures leave out stays visible.

    Args:
        weights (pd.Series): The weight of every holding, as decimals.
        cash_and_derivatives_weight (float, optional): The signed sum of the weights of the
            fund's cash, derivative and stub lines, as a decimal. Defaults to NaN (unknown).

    Returns:
        pd.Series: The Number of Holdings, Largest Holding, Largest Weight, Top 10 Weight,
        Herfindahl-Hirschman Index, Effective Number of Holdings and Cash and Derivatives
        Weight.
    """
    weights = weights.dropna()
    weights = weights[weights > 0].sort_values(ascending=False)
    if weights.empty:
        # A fund without weighted holdings has no concentration; the other funds still do.
        return pd.Series(
            {
                "Number of Holdings": np.nan,
                "Largest Holding": None,
                "Largest Weight": np.nan,
                "Top 10 Weight": np.nan,
                "Herfindahl-Hirschman Index": np.nan,
                "Effective Number of Holdings": np.nan,
                "Cash and Derivatives Weight": cash_and_derivatives_weight,
            }
        )

    # The weights are scaled to the part of the fund the holdings cover, so cash and
    # holdings without a weight do not dilute the index.
    shares = weights / weights.sum()
    herfindahl = float((shares**2).sum())
    return pd.Series(
        {
            "Number of Holdings": float(len(weights)),
            "Largest Holding": weights.index[0],
            "Largest Weight": float(weights.iloc[0]),
            "Top 10 Weight": float(weights.iloc[:TOP_HOLDINGS].sum()),
            "Herfindahl-Hirschman Index": herfindahl,
            "Effective Number of Holdings": 1 / herfindahl,
            "Cash and Derivatives Weight": cash_and_derivatives_weight,
        }
    )


def is_security(holdings: pd.DataFrame) -> pd.Series:
    """
    Flag which lines of a fund's holdings are securities rather than cash, derivatives or stubs.

    Flag the lines of a fund's holdings that are securities (stocks, bonds, funds) and not cash, collateral, pending
    dividends, margin, futures or the contra lines that offset a future or stand in for a contingent value right,
    from their Name and CUSIP. The rules are deliberately narrow, so a company whose name contains such a word stays
    a security:

    - The words Collateral, Pending, Contra, Margin and MKTLIQ (Vanguard's cash sweep), or Liquidity Fund.
    - Future, Futures or Fut followed by a number or a month (an expiry such as "12/18/2026" or "DEC 18 26"), so
      "Future plc" is a stock.
    - A name that is only a currency ("US DOLLAR", "EURO", "JAPANESE YEN", "POUND STERLING", "USD"), or only cash
      with at most a currency and "& Equivalents" ("CASH", "USD CASH", "CASH & EQUIVALENTS"), so "Cash America
      International" and "Dollar General Corp" are stocks.
    - A CUSIP starting with 999 or CASH, which fund administrators use for cash lines.
    - On a line with no ticker, no ISIN and no CUSIP also: swap legs and total return swaps (Swap, TRS), currency
      forwards (FWD), futures (also named by their expiry, such as Dec26, or as an E-mini), payables and receivables,
      margin balances, currency pairs, CVRs, net other assets, synthetic cash, cash reserves, securities lending and money
      market sweeps (Cash Management, TRSY, TRSRY). Such a line with any other name stays a security, as Financial
      Modeling Prep lists some shares, Treasury bills, private bonds and physical metal without an identifier.

    The identifiers come before the names: a line with a ticker (its label, other than its ISIN or name) and an ISIN
    is a security whatever its name says, as cash, collateral, margin and futures lines carry no issuer's ISIN. So
    "INGERSOLL RAND", which ends in the name of a currency, is a stock. A missing ISIN is not a sign of cash:
    Financial Modeling Prep lists Asian stocks and Treasuries without one. The holdings carry no asset class per
    line, so a money market fund the fund holds as cash (such as a securities lending cash fund with its own ISIN)
    counts as a security.

    Args:
        holdings (pd.DataFrame): The holdings of one or more funds, with the Name and CUSIP
            columns where the source has them.

    Returns:
        pd.Series: True for every security and False for the cash, derivative and stub lines,
        with the index of the holdings.
    """
    empty = pd.Series("", index=holdings.index)
    names = holdings["Name"].fillna("").astype(str) if "Name" in holdings else empty
    isins = (
        holdings["ISIN"].fillna("").astype(str).str.strip().str.upper()
        if "ISIN" in holdings
        else empty
    )
    cusips = (
        holdings["CUSIP"].fillna("").astype(str).str.strip().str.upper()
        if "CUSIP" in holdings
        else empty
    )
    labels = pd.Series(
        holdings.index.get_level_values(-1).astype(str).str.strip(),
        index=holdings.index,
    )
    # A ticker is a label of its own: not the ISIN or the name the label falls back to.
    tickers = (
        ~labels.isin(["", "nan", "None"])
        & labels.ne(isins)
        & labels.ne(names.str.strip())
    )
    valid_isins = isins.str.fullmatch(ISIN_FORMAT)
    # A CUSIP of 999 or CASH is one fund administrators use for cash lines, not an issuer.
    cash_cusips = cusips.str.startswith(("999", "CASH"))
    valid_cusips = cusips.ne("") & ~cash_cusips

    flagged = names.str.contains(NOT_A_SECURITY) | names.str.fullmatch(CASH_OR_CURRENCY)
    # A name says less than the identifiers of the issuer the line carries.
    flagged &= ~(tickers & valid_isins)
    flagged |= cash_cusips
    unidentified = ~(tickers | isins.ne("") | valid_cusips)
    flagged |= unidentified & names.str.contains(UNIDENTIFIED_NOT_A_SECURITY)
    return ~flagged


def merge_share_classes(holdings: pd.DataFrame) -> pd.DataFrame:
    """
    Merge the share classes of one issuer in a fund's holdings into a single holding.

    Merge the holdings of one issuer (e.g. Alphabet's GOOGL and GOOG) into a single holding: the first six
    characters of a CUSIP are the issuer code (CUSIP Global Services), so holdings that share them are securities
    of one issuer. Their Weight, Shares and Market Value are summed and the merged holding keeps the label, Name,
    ISIN and CUSIP of the first of them in the fund's order. Holdings without a CUSIP stay as they are.

    The issuer code is the first six characters of the CUSIP. The formula is as follows, with $$Weight_i$$ the weights of
    the $$N_k$$ holdings of issuer code k:

    - Merged Weight_k = sum(i=1..N_k, Weight_i)

    Args:
        holdings (pd.DataFrame): The holdings of one fund, indexed by their label, with a CUSIP
            column and the Weight, Shares and Market Value columns where the source has them.

    Returns:
        pd.DataFrame: The holdings with one row per issuer, in the order of each issuer's first
        holding. Without a CUSIP column the holdings are returned as they are.

    Notes:
    - The issuer code covers every security of the issuer, so in a fund that holds a company's
      shares and its bonds those are merged as well.
    """
    if "CUSIP" not in holdings:
        return holdings

    cusips = holdings["CUSIP"].fillna("").astype(str).str.strip()
    has_issuer = cusips.str.len() >= 6  # noqa: PLR2004
    # A holding without a CUSIP is a group of its own, keyed on its position.
    keys = np.where(
        has_issuer,
        "issuer " + cusips.str[:6],
        "row " + pd.Series(range(len(holdings)), index=holdings.index).astype(str),
    )

    label = holdings.index.name or "Asset"
    rows = holdings.reset_index(names=label)
    grouped = rows.groupby(keys, sort=False)
    merged = grouped.first(skipna=False)
    for column in ("Weight", "Shares", "Market Value"):
        if column in rows:
            merged[column] = (
                rows[column]
                .pipe(pd.to_numeric, errors="coerce")
                .groupby(keys, sort=False)
                .sum(min_count=1)
            )
    merged = merged.set_index(label)
    merged.index.name = holdings.index.name
    return merged


def get_overlap(weights: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Calculate the overlap between every pair of funds: the sum, over the holdings they share, of the smaller of the
    two weights.

    Two funds with an overlap of 0.8 hold 80% of the same portfolio, so holding both adds little diversification.

    The weights are taken as listed, not scaled to add up to one, so the overlap of a fund
    whose list of holdings is incomplete is at most the weight that list covers (on the
    diagonal too). One minus the overlap equals the active share (see `get_active_share`, which
    does scale the weights) only for funds whose listed weights each add up to one.

    Args:
        weights (dict[str, pd.Series]): The weights of every fund's holdings, as decimals.

    Returns:
        pd.DataFrame: The overlap of every pair of funds, as decimals (on the diagonal, the
        sum of a fund's weights: 1 for a complete list of holdings).
    """
    funds = list(weights)
    overlap = pd.DataFrame(np.nan, index=funds, columns=funds)
    for first in funds:
        for second in funds:
            # A fund without holdings data has an unknown overlap, not none.
            if weights[first].empty or weights[second].empty:
                continue
            common = weights[first].index.intersection(weights[second].index)
            overlap.loc[first, second] = float(
                np.minimum(weights[first][common], weights[second][common])
                .clip(lower=0)
                .sum()
            )
    return overlap


def get_active_share(weights: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Calculate the active share between every pair of funds: half the sum, over all holdings of either fund, of the
    absolute difference between their weights.

    It is the share of a fund's portfolio that differs from the other's, 0 for identical holdings and 1 for funds
    without a holding in common.

    The formula is as follows, over the N holdings of either fund:

    - Active Share = 1 / 2 * sum(i=1..N, abs(Weight Fund_i - Weight Benchmark_i))

    For more information, see the following paper:

    - Cremers, K.J.M., & Petajisto, A. (2009). "How Active Is Your Fund Manager? A New
      Measure That Predicts Performance." Review of Financial Studies, 22(9), 3329-3365.

    Args:
        weights (dict[str, pd.Series]): The weights of every fund's holdings, as decimals.

    Returns:
        pd.DataFrame: The active share of every fund (rows) against every other fund
        (columns), as decimals. The weights of each fund are scaled to add up to one, so an
        incomplete list of holdings is compared by its proportions.
    """
    funds = list(weights)
    active_share = pd.DataFrame(np.nan, index=funds, columns=funds)
    for first in funds:
        for second in funds:
            first_total = weights[first].sum()
            second_total = weights[second].sum()
            # A fund without holdings data has an unknown active share, not none.
            if first_total <= 0 or second_total <= 0:
                continue
            first_weights, second_weights = (weights[first] / first_total).align(
                weights[second] / second_total, fill_value=0
            )
            active_share.loc[first, second] = float(
                (first_weights - second_weights).abs().sum() / 2
            )
    return active_share


def get_look_through_valuation(weights: pd.Series, ratios: pd.DataFrame) -> pd.Series:
    """
    Calculate the valuation of a fund from the valuation of its holdings, weighted by their weight in the fund.

    The multiples (price-to-earnings, price-to-book, price-to-sales and price-to-free-cash-flow) are weighted harmonic
    means, 1 / Σ w / multiple, which is the multiple of the fund as a whole (its price over its share of the holdings'
    earnings) and does not let one holding with a very high multiple dominate; holdings with negative earnings count
    with their negative earnings, as in the fund's own earnings. The dividend yield and net profit margin are weighted
    arithmetic means. The coverage is the share of the fund's weight whose holdings have a usable, non-zero
    price-to-earnings ratio (or, without price-to-earnings ratios, the first multiple there is). When the holdings'
    earnings (or book value, sales or free cash flow) add up to a loss or to about zero, the fund has no meaningful
    multiple, so it is NaN with a logged warning rather than a negative or near infinite number.

    The formula is as follows, with the weights $$Weight_i$$ of the N holdings with a value scaled to add up to one:

    - Multiple = 1 / sum(i=1..N, Weight_i / Multiple_i)
    - Yield = sum(i=1..N, Weight_i * Yield_i)

    Args:
        weights (pd.Series): The weight of every holding, as decimals.
        ratios (pd.DataFrame): The ratios of the holdings, a row per holding and a column per
            ratio (see MULTIPLES and YIELDS).

    Returns:
        pd.Series: Every ratio of the fund, and its Coverage.
    """
    common = weights.index.intersection(ratios.index)
    weights = weights[common]
    result: dict[str, float] = {}
    coverage = np.nan
    for ratio in [*MULTIPLES, *YIELDS]:
        if ratio not in ratios:
            continue
        values = pd.to_numeric(ratios.loc[common, ratio], errors="coerce")
        # A multiple of zero cannot be inverted; a yield of zero (no dividend) counts.
        valid = values.notna() & ((values != 0) if ratio in MULTIPLES else True)
        covered = weights[valid]
        # The coverage is that of the first multiple available.
        if ratio in MULTIPLES and np.isnan(coverage) and weights.sum():
            coverage = float(covered.sum())
        if covered.sum() <= 0:
            result[ratio] = np.nan
            continue
        shares = covered / covered.sum()
        if ratio in MULTIPLES:
            # The fund's earnings (or book value, ...) per unit of price: the weighted sum of
            # the earnings yields, losses included.
            yields = shares / values[valid]
            inverse = float(yields.sum())
            if inverse <= CANCELLED_EARNINGS * float(yields.abs().sum()):
                logger.warning(
                    "The %s of the holdings add up to a loss or to about zero, so the fund "
                    "has no %s ratio.",
                    MULTIPLE_BASES[ratio],
                    ratio,
                )
                result[ratio] = np.nan
            else:
                result[ratio] = 1 / inverse
        else:
            result[ratio] = float((shares * values[valid]).sum())
    result["Coverage"] = coverage
    return pd.Series(result)


def get_price_impact(
    returns: pd.Series, dollar_volume: pd.Series, amount: float = 1e8
) -> float:
    """
    Calculate the price impact of trading an amount of a fund, from the Amihud (2002) illiquidity.

    The Amihud (2002) illiquidity, scaled to an amount traded: the average absolute daily return per dollar traded,
    times the amount, so the average price move that trading that amount in a day goes with. The lower, the more
    liquid.

    For more information, see the following paper:

    - Amihud, Y. (2002). "Illiquidity and Stock Returns: Cross-Section and Time-Series
      Effects." Journal of Financial Markets, 5(1), 31-56.

    Args:
        returns (pd.Series): The daily returns.
        dollar_volume (pd.Series): The daily dollar volume.
        amount (float, optional): The amount traded. Defaults to 100 million.

    Returns:
        float: The price impact as a decimal.
    """
    ratio = returns.abs() / dollar_volume.where(dollar_volume > 0)
    return float(ratio.mean() * amount)


def get_tracking(
    returns: pd.Series, benchmark_returns: pd.Series, periods_per_year: int = 252
) -> pd.Series:
    """
    Calculate how closely a fund tracks a benchmark (its index).

    Calculate how closely a fund tracks a benchmark (its index): the tracking difference (the annualized return of the
    fund minus the annualized return of the benchmark over the period, which for an index fund should be about minus
    its expense ratio), the annualized tracking error (the volatility of the per-period return difference), the
    correlation, the beta and the R Squared.

    Args:
        returns (pd.Series): The fund's returns.
        benchmark_returns (pd.Series): The benchmark's returns.
        periods_per_year (int, optional): The returns per year. Defaults to 252.

    Returns:
        pd.Series: The Tracking Difference, Tracking Error, Correlation, Beta and R Squared, the last
            three NaN for a benchmark whose returns never change.
    """
    data = pd.concat([returns, benchmark_returns], axis=1).dropna()
    if len(data) < 2:  # noqa: PLR2004
        raise ValueError("At least two common returns are needed to measure tracking.")
    fund, benchmark = data.iloc[:, 0], data.iloc[:, 1]
    difference = fund - benchmark
    benchmark_varies = has_variation(benchmark.to_numpy(dtype=float))
    correlation = (
        float(fund.corr(benchmark))
        if benchmark_varies and has_variation(fund.to_numpy(dtype=float))
        else np.nan
    )
    return pd.Series(
        {
            "Tracking Difference": float(
                (1 + fund).prod() ** (periods_per_year / len(data))
                - (1 + benchmark).prod() ** (periods_per_year / len(data))
            ),
            "Tracking Error": float(difference.std(ddof=1) * np.sqrt(periods_per_year)),
            "Correlation": correlation,
            "Beta": (
                float(fund.cov(benchmark) / benchmark.var())
                if benchmark_varies
                else np.nan
            ),
            "R Squared": correlation**2,
        }
    )


def get_last_prices(
    prices: pd.DataFrame, before: pd.Timestamp, inclusive: bool = True
) -> pd.Series:
    """
    The last close up to a date, per ticker: a holding that did not trade on the date (a
    holiday on its exchange) keeps its last close.

    Args:
        prices (pd.DataFrame): The closes, a column per ticker, with a DatetimeIndex.
        before (pd.Timestamp): The date.
        inclusive (bool, optional): Whether the close of the date itself counts. Defaults
            to True.

    Returns:
        pd.Series: The last close per ticker, NaN for every ticker when there is no close
        up to the date.
    """
    rows = prices.loc[prices.index <= before if inclusive else prices.index < before]
    if rows.empty:
        return pd.Series(float("nan"), index=prices.columns)
    return rows.ffill().iloc[-1]


def get_contribution(
    weights: pd.Series,
    start_prices: pd.Series,
    end_prices: pd.Series,
    weight_date_prices: pd.Series,
    fund_change: float,
) -> pd.DataFrame:
    """
    Calculate how much every holding added to or took off a fund's return over a period.

    Calculate the contribution of every holding to a fund's return over a period: its weight at the start of the
    period times its return over the period, so the contributions add up to the return of the part of the fund the
    holdings cover.

    The weights are those of a later date (a fund publishes only its current holdings). They
    are rolled back to the start of the period with every holding's own price change between
    the two dates, relative to the fund's: $$w_start = w * (P_start / P_weights) * (F_weights / F_start)$$,
    with P the holding's price and F the fund's price. That is exact for a fund that kept the same number of
    shares of each holding (and the same cash), as a market capitalization weighted index does
    between its rebalancings.

    Args:
        weights (pd.Series): The weight of every holding on the date of the holdings, as decimals.
        start_prices (pd.Series): The price of every holding at the start of the period.
        end_prices (pd.Series): The price of every holding at the end of the period.
        weight_date_prices (pd.Series): The price of every holding on the date of the holdings.
        fund_change (float): The fund's price on the date of the holdings over its price at the
            start of the period, F_weights / F_start.

    Returns:
        pd.DataFrame: The Start Weight, Return and Contribution of every holding with a price on
        all three dates, as decimals.
    """
    prices = pd.concat(
        [start_prices, end_prices, weight_date_prices],
        axis=1,
        keys=["start", "end", "weights"],
    ).reindex(weights.index)
    priced = prices.notna().all(axis=1) & (prices > 0).all(axis=1)
    weights, prices = weights[priced], prices[priced]

    start_weights = weights * prices["start"] / prices["weights"] * fund_change
    returns = prices["end"] / prices["start"] - 1

    return pd.DataFrame(
        {
            "Start Weight": start_weights,
            "Return": returns,
            "Contribution": start_weights * returns,
        }
    )
