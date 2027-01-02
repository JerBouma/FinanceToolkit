"""Currencies Module"""

__docformat__ = "google"


import re

import pandas as pd

from financetoolkit.utilities import logger_model

logger = logger_model.get_logger()


# LSE (GBp), JSE (ZAc), TASE (ILA) quote in a fractional unit; most providers only publish the major-unit rate.
MINOR_CURRENCY_UNITS: dict[str, tuple[str, int]] = {
    "GBp": ("GBP", 100),
    "ZAc": ("ZAR", 100),  # codespell:ignore zar
    "ILA": ("ILS", 100),
}

# GBp resolves via the generic "=X" construction; ZAc needs this native FMP symbol; ILA has no listing on either provider.
NATIVE_MINOR_UNIT_TICKERS: dict[tuple[str, str], str] = {
    ("USD", "ZAc"): "USDZAC",
}


CURRENCY_CODE_LENGTH = 3

# The active ISO 4217 currency codes, used to recognise a forex pair such as EURUSD or
# EURUSD=X. Crypto tickers such as BTCUSD are not matched because BTC is not one of them.
CURRENCY_CODES: frozenset[str] = frozenset(
    [
        "AED",
        "AFN",
        "ALL",
        "AMD",
        "ANG",
        "AOA",
        "ARS",
        "AUD",
        "AWG",
        "AZN",
        "BAM",
        "BBD",
        "BDT",
        "BGN",
        "BHD",
        "BIF",
        "BMD",
        "BND",
        "BOB",
        "BRL",
        "BSD",
        "BTN",
        "BWP",
        "BYN",
        "BZD",
        "CAD",
        "CDF",
        "CHF",
        "CLP",
        "CNH",
        "CNY",
        "COP",
        "CRC",
        "CUP",
        "CVE",
        "CZK",
        "DJF",
        "DKK",
        "DOP",
        "DZD",
        "EGP",
        "ERN",
        "ETB",
        "EUR",
        "FJD",
        "FKP",
        "GBP",
        "GEL",
        "GHS",
        "GIP",
        "GMD",
        "GNF",
        "GTQ",
        "GYD",
        "HKD",
        "HNL",
        "HTG",
        "HUF",
        "IDR",
        "ILS",
        "INR",
        "IQD",
        "IRR",
        "ISK",
        "JMD",
        "JOD",
        "JPY",
        "KES",
        "KGS",
        "KHR",
        "KMF",
        "KPW",
        "KRW",
        "KWD",
        "KYD",
        "KZT",
        "LAK",
        "LBP",
        "LKR",
        "LRD",
        "LSL",
        "LYD",
        "MAD",
        "MDL",
        "MGA",
        "MKD",
        "MMK",
        "MNT",
        "MOP",
        "MRU",
        "MUR",
        "MVR",
        "MWK",
        "MXN",
        "MYR",
        "MZN",
        "NAD",
        "NGN",
        "NIO",
        "NOK",
        "NPR",
        "NZD",
        "OMR",
        "PAB",
        "PEN",
        "PGK",
        "PHP",
        "PKR",
        "PLN",
        "PYG",
        "QAR",
        "RON",
        "RSD",
        "RUB",
        "RWF",
        "SAR",
        "SBD",
        "SCR",
        "SDG",
        "SEK",
        "SGD",
        "SHP",
        "SLE",
        "SOS",
        "SRD",
        "SSP",
        "STN",
        "SYP",
        "SZL",
        "THB",
        "TJS",
        "TMT",
        "TND",
        "TOP",
        "TRY",
        "TTD",
        "TWD",
        "TZS",
        "UAH",
        "UGX",
        "USD",
        "UYU",
        "UZS",
        "VES",
        "VND",
        "VUV",
        "WST",
        "XAF",
        "XCD",
        "XOF",
        "XPF",
        "YER",
        "ZAR",
        "ZMW",
        "ZWL",
    ]
)  # codespell:ignore zar


# How old the last published rate may be on a period end before the period has no rate.
# Sparse or exotic pairs can go a few weeks without a quote, so only a rate older than a
# month marks a series that ended before the period did.
STALE_RATE_DAYS = pd.Timedelta(days=31)


def is_currency_pair(ticker: str) -> bool:
    """
    Returns whether a ticker is a forex pair: six letters, optionally followed by "=X" as
    Yahoo Finance writes them, of which both halves are currency codes. A stock (TSLA,
    MSFT.AS) or crypto ticker (BTCUSD) is not a currency pair.

    Args:
        ticker (str): The ticker to check, e.g. "EURUSD" or "EURUSD=X".

    Returns:
        bool: Whether the ticker is a currency pair.
    """
    pair = ticker.upper().removesuffix("=X")

    base, quote = pair[:CURRENCY_CODE_LENGTH], pair[CURRENCY_CODE_LENGTH:]

    return (
        len(pair) == 2 * CURRENCY_CODE_LENGTH
        and base in CURRENCY_CODES
        and quote in CURRENCY_CODES
    )


# The quote currencies of crypto pairs besides the fiat currencies, as in ETH-BTC.
CRYPTO_QUOTE_CURRENCIES = {"USDT", "USDC", "BTC", "ETH"}


# A US ticker with its share class after a dot or a slash, as brokers write it. No exchange
# has the suffix .A or .B; other single letters are one (VOD.L in London, 7203.T in Tokyo).
SHARE_CLASS = re.compile(r"\s*([A-Z]{1,5})[./]([AB])\s*", re.IGNORECASE)


def write_share_class(symbol: str) -> str:
    """
    Writes the share class of a US company with a dash, as FinancialModelingPrep and Yahoo
    Finance do: BRK.B and BRK/B become BRK-B. Any other symbol is returned unchanged.

    Args:
        symbol (str): The symbol, e.g. "BRK.B".

    Returns:
        str: The symbol with its share class after a dash.
    """
    share_class = SHARE_CLASS.fullmatch(symbol)

    return "-".join(share_class.groups()).upper() if share_class else symbol


def unify_share_classes(tickers: list[str]) -> list[str]:
    """
    Gives a share class that is written in several ways (BRK.B and BRK-B) one name, the
    first one used, so that it is not taken for several companies.

    Args:
        tickers (list[str]): The tickers, which may occur more than once.

    Returns:
        list[str]: The tickers in the same order, with one name per share class.
    """
    names: dict[str, str] = {}

    return [names.setdefault(write_share_class(ticker), ticker) for ticker in tickers]


def to_financial_modeling_prep_symbol(symbol: str) -> str:
    """
    Writes a Yahoo Finance currency or crypto symbol as FinancialModelingPrep writes it,
    so either form can be passed: EURUSD=X becomes EURUSD and BTC-USD becomes BTCUSD.
    A share class gets a dash (BRK.B becomes BRK-B). Any other symbol is returned unchanged.

    Args:
        symbol (str): The symbol, e.g. "EURUSD=X" or "BTC-USD".

    Returns:
        str: The symbol as FinancialModelingPrep writes it.
    """
    upper = symbol.strip().upper()

    if upper.endswith("=X") and is_currency_pair(upper):
        return upper.removesuffix("=X")

    base, separator, quote = upper.partition("-")

    if (
        separator
        and len(base) > 1
        and base.isalnum()
        and (quote in CURRENCY_CODES or quote in CRYPTO_QUOTE_CURRENCIES)
    ):
        return f"{base}{quote}"

    return write_share_class(symbol)


def get_quote_currency(symbol: str) -> str | None:
    """
    Returns the currency the prices of a currency pair or crypto pair are quoted in, read from
    the symbol itself: EURUSD and EURUSD=X are quoted in USD, BTCUSD and BTC-USD in USD and
    ETHEUR in EUR. FinancialModelingPrep's commodity symbols (and the Yahoo Finance futures
    they stand for) are quoted in their unit: GCUSD and GC=F in USD, the grains, softs and
    livestock such as CTUSX in US cents (USX). This serves tickers a data provider has no profile for, such as most crypto
    pairs on FinancialModelingPrep. A crypto pair is recognised by a base of at least three
    letters followed by a currency code, so a share ticker of up to five letters (ADAEUR is a
    pair, SMALL is not) and any ticker with an exchange suffix (ABC.L) has no quote currency.
    A pair quoted in another cryptocurrency or a stablecoin (ETHBTC, BTCUSDT) has none either,
    as no exchange rate is published for it.

    Args:
        symbol (str): The symbol, e.g. "BTCUSD", "BTC-USD" or "EURUSD=X".

    Returns:
        str | None: The currency code the prices are quoted in, or None when the symbol is
        not a currency or crypto pair quoted in a currency.
    """
    # Imported when first used: fmp_model imports this module.
    from financetoolkit.fmp_model import FUTURES_SYMBOLS  # noqa: PLC0415

    pair = to_financial_modeling_prep_symbol(symbol).strip().upper().removesuffix("=X")
    commodity = FUTURES_SYMBOLS.get(pair, pair)

    # FinancialModelingPrep's commodity symbols (GCUSD, CTUSX) end in their unit, USD or US
    # cents (USX), after a base too short to read as a pair; they are named rather than read
    # from five letters, as a share ticker of five letters can end in a currency code too.
    if commodity in FUTURES_SYMBOLS.values():
        return commodity[-CURRENCY_CODE_LENGTH:]

    if (
        pair.isalnum()
        and len(pair) >= 2 * CURRENCY_CODE_LENGTH
        and pair[-CURRENCY_CODE_LENGTH:] in CURRENCY_CODES
    ):
        return pair[-CURRENCY_CODE_LENGTH:]

    return None


def is_index_or_pair(symbol: str) -> bool:
    """
    Returns whether a symbol is an index (^GSPC), currency pair (EURUSD), coin (BTC-USD) or
    commodity (GCUSD) rather than a share or fund, so it pays no dividends.

    Args:
        symbol (str): The symbol, as FinancialModelingPrep or Yahoo Finance writes it.

    Returns:
        bool: Whether the symbol is an index, currency pair, coin or commodity.
    """
    return symbol.startswith("^") or get_quote_currency(symbol) is not None


# The spot price of a precious metal (XAUUSD) is no coin, although Yahoo Finance lists tokens
# under these names (XAU-USD); it has the futures only (GC=F).
PRECIOUS_METAL_CODES = ("XAU", "XAG", "XPT", "XPD")

# The coins Yahoo Finance lists under another symbol, as their own names another token there
# (ARB-USD is ARbit, not Arbitrum) or nothing at all.
YAHOO_FINANCE_COINS = {
    "APT": "APT21794",
    "ARB": "ARB11841",
    "COMP": "COMP5692",
    "GRT": "GRT6719",
    "HYPE": "HYPE32196",
    "IMX": "IMX10603",
    "JUP": "JUP29210",
    "MNT": "MNT27075",
    "PEPE": "PEPE24478",
    "POL": "POL28321",
    "STX": "STX4847",
    "SUI": "SUI20947",
    "TAO": "TAO22974",
    "TON": "TON11419",
    "TRUMP": "TRUMP35336",
    "UNI": "UNI7083",
}


def to_yahoo_finance_symbol(symbol: str) -> str:
    """
    Writes a FinancialModelingPrep currency pair, coin or commodity as Yahoo Finance writes
    it: EURUSD becomes EURUSD=X, BTCUSD becomes BTC-USD and CLUSD becomes CL=F. A share
    class gets a dash (BRK.B becomes BRK-B). Any other symbol is returned unchanged.

    Args:
        symbol (str): The symbol, e.g. "EURUSD".

    Returns:
        str: The symbol as Yahoo Finance writes it.
    """
    # Imported when first used: fmp_model imports this module.
    from financetoolkit.fmp_model import FUTURES_SYMBOLS  # noqa: PLC0415

    upper = symbol.strip().upper()

    if "=" in upper:
        return symbol

    if is_currency_pair(upper):
        return f"{upper}=X"

    for future, commodity in FUTURES_SYMBOLS.items():
        if commodity == upper:
            return future

    quote_currency = get_quote_currency(upper)

    if quote_currency is None:
        return write_share_class(symbol)

    pair = to_financial_modeling_prep_symbol(upper)
    coin = pair.removesuffix(quote_currency)

    if coin in PRECIOUS_METAL_CODES:
        return pair

    return f"{YAHOO_FINANCE_COINS.get(coin, coin)}-{quote_currency}"


def get_fx_ticker(base_currency: str, quote_currency: str) -> str:
    """
    Returns the ticker to request historical exchange rate data for from a data
    provider, for a given currency pair.

    This is usually the generic BASE+QUOTE+"=X" convention (e.g. "USDGBp=X"), but a
    handful of pairs are only listed under a provider-specific symbol instead, see
    `NATIVE_MINOR_UNIT_TICKERS`.

    Args:
        base_currency (str): the currency the value being converted is expressed in.
        quote_currency (str): the currency the value is being converted to.

    Returns:
        str: the ticker symbol to request historical exchange rate data for.
    """
    return NATIVE_MINOR_UNIT_TICKERS.get(
        (base_currency, quote_currency), f"{base_currency}{quote_currency}=X"
    )


def get_minor_unit_factor(base_currency: str, quote_currency: str) -> float:
    """
    Returns the factor an exchange rate has to be multiplied by to express it in the
    fractional units the quote currency is quoted in.

    An exchange rate is only ever published between major units, so converting USD
    reported statements onto a price quoted in pence needs the USD/GBP rate multiplied
    by the 100 pence in a pound. Pairs with a native minor-unit listing (see
    `NATIVE_MINOR_UNIT_TICKERS`) are the exception: the retrieved rate is already
    expressed in the fractional unit, so no further scaling is applied.

    Args:
        base_currency (str): the currency the value being converted is expressed in.
        quote_currency (str): the currency the value is being converted to.

    Returns:
        float: the factor to multiply the exchange rate by. 1.0 when neither side of
        the pair is quoted in a fractional unit, or when the pair is already natively
        quoted in it.
    """
    if (base_currency, quote_currency) in NATIVE_MINOR_UNIT_TICKERS:
        return 1.0

    base_factor = MINOR_CURRENCY_UNITS.get(base_currency, ("", 1))[1]
    quote_factor = MINOR_CURRENCY_UNITS.get(quote_currency, ("", 1))[1]

    return quote_factor / base_factor


def get_major_currency(currency: str) -> str:
    """
    Maps a currency code onto the major unit it belongs to, so that GBp resolves to GBP.
    Exchange rates only exist between major units, so this is the code an exchange rate
    can actually be requested for.

    Args:
        currency (str): the currency code, possibly a fractional unit such as GBp.

    Returns:
        str: the major unit currency code.
    """
    return MINOR_CURRENCY_UNITS.get(currency, (currency, 1))[0]


def is_same_currency(base_currency: str, quote_currency: str) -> bool:
    """
    Reports whether two currency codes describe the same currency in the same unit,
    so that no conversion is needed at all. GBP and GBp are the same currency but not
    the same unit, so they are not the same for this purpose.

    Args:
        base_currency (str): the first currency code.
        quote_currency (str): the second currency code.

    Returns:
        bool: whether the two codes are the same currency in the same unit.
    """
    return base_currency == quote_currency


def determine_currencies(
    statement_currencies: pd.DataFrame, historical_currencies: pd.DataFrame
):
    """
    Based on the statement currencies and the historical currencies, determine the
    currencies that are used in the financial statements and the historical datasets.

    This is relevant to prevent mismatches between the perceived price of the instrument
    and the numbers as found in the financial statements. If there is a mismatch, then
    the currency conversion needs to be applied.

    A company can change the currency it reports in (from GBP to USD, for example). Each
    period is then translated from the currency it was reported in (IAS 21.39), so the
    currency pair of every period is kept in the attrs of the returned Series under "pairs"
    (see `get_period_currencies`), and the change is reported with a warning. A period without
    a reported currency takes the currency of the next period, or the previous one for the
    latest periods.

    Args:
        statement_currencies (pd.DataFrame): The reported currency per ticker (index) and
            period (columns).
        historical_currencies (pd.Series): The currency of the historical data per ticker.

    Returns:
        pd.Series, list: a Series containing the currency pair of the latest period per
        ticker, with the pair of every period in its attrs["pairs"] (tickers as index,
        periods as columns), and a list containing the currency pairs of all periods.
    """
    currencies = []
    reported = statement_currencies.copy()
    pairs = statement_currencies.copy()

    for period in pairs.columns:
        pairs.loc[:, period] = reported[period] + historical_currencies + "=X"

        for currency in pairs[period].unique():
            # Skip currencies already listed and NaN (the currency == currency check).
            if currency not in currencies and currency == currency:  # noqa
                currencies.append(currency)

    pairs = pairs.bfill(axis=1).ffill(axis=1)

    changes = []

    for ticker in reported.index:
        known = reported.loc[ticker].dropna()
        # The first period of each currency the ticker reported in.
        starts = known[known != known.shift()]

        if len(starts) > 1:
            changes.append(
                f"{ticker} ("
                + ", ".join(
                    f"{currency} from {period}" for period, currency in starts.items()
                )
                + ")"
            )

    if changes:
        logger.warning(
            "The reporting currency changes within the periods for %s: each period is "
            "translated from the currency it was reported in.",
            ", ".join(changes),
        )

    latest_pairs = pairs[pairs.columns[-1]].copy()
    latest_pairs.attrs["pairs"] = pairs

    return latest_pairs, currencies


def get_period_currencies(
    statement_currencies: pd.Series, ticker: str, periods: pd.Index
) -> pd.Series:
    """
    Returns the currency pair of each period of a ticker, so that every period is
    translated from the currency it was reported in.

    The pairs per period are those in `statement_currencies.attrs`["pairs"], as set by
    `determine_currencies`. A period that is not among them takes the pair of the next period,
    or of the previous one for the latest periods, and a ticker without them the pair in
    `statement_currencies` for every period.

    Args:
        statement_currencies (pd.Series): The currency pair per ticker (e.g. EURUSD=X), as
            returned by determine_currencies.
        ticker (str): The ticker to return the pairs for.
        periods (pd.Index): The periods to return the pairs for.

    Returns:
        pd.Series: The currency pair per period, NaN when the ticker has none.
    """
    pairs = statement_currencies.attrs.get("pairs")
    latest = statement_currencies.get(ticker, float("nan"))

    if isinstance(pairs, pd.DataFrame) and ticker in pairs.index:
        period_pairs = pairs.loc[ticker].reindex(periods).bfill().ffill()

        return period_pairs.fillna(latest).astype(object)

    return pd.Series(latest, index=periods, dtype=object)


def get_statement_exchange_rates(
    daily_exchange_rates: pd.DataFrame,
    period_end_dates: pd.DataFrame,
    statement_currencies: pd.Series,
    quarter: bool,
    rate: str = "closing",
    reported_periods: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Determines the exchange rate of every statement period per ticker from the daily
    exchange rates, using the fiscal period of the ticker rather than the calendar period
    its label refers to.

    IAS 21.39 translates assets and liabilities at the closing rate, the rate on the last
    day of the fiscal period, and income, expenses and cash flows at the rates on the dates
    of the transactions, for which the average rate over the fiscal period is the usual
    approximation (IAS 21.40, IAS 7.25-27). A company with a June fiscal year end therefore
    takes the rate on 30 June and the average from July to June, not the rate on 31
    December and the calendar year average.

    The rates are:

        - closing: the rate on the period end date, or the last rate before it when no rate
          was published on that day (a weekend or holiday).
        - average: the average of the daily rates after the end of the previous period the
          ticker reported up to and including the period end date. The first period of a
          ticker has no previous period, so its window starts one reporting period before its
          end date: the usual time between the ticker's reported period ends (six months for
          a company that reports half-yearly), or a year (or a quarter) when it reported only
          once. A window that starts before the daily rates do is averaged over the rates
          available.
        - opening: the closing rate of the previous period, i.e. the rate on the day the
          period starts from, used for balances at the beginning of the period. For the first
          period it is the rate one reporting period before its end date, which is NaN when
          the daily rates do not reach back that far.

    In a table of several tickers a half-yearly reporter has columns for the quarters it did
    not report, dated at the end of their quarter. Its periods start from its own previous
    period end rather than from such a column, so a half-year is averaged over its six months
    whichever other tickers are in the table.

    Args:
        daily_exchange_rates (pd.DataFrame): The daily exchange rates with a daily index and
            the currency pairs (e.g. EURUSD=X) as columns. These should not be rounded, since
            a rate such as KRWUSD needs many decimals.
        period_end_dates (pd.DataFrame): The last day of the fiscal period behind each
            statement period, with the tickers as index and the periods as columns.
        statement_currencies (pd.Series): The currency pair per ticker, with the pair of
            every period in its attrs (see get_period_currencies), so a period takes the
            rates of the currency it was reported in.
        quarter (bool): Whether the periods are quarters. Years when False.
        rate (str, optional): The rate to determine: "closing", "average" or "opening".
            Defaults to "closing".
        reported_periods (pd.DataFrame | None, optional): Whether the ticker reported each
            period, with the tickers as index and the periods as columns. Defaults to None,
            which takes every period as reported.

    Returns:
        pd.DataFrame: The exchange rate per period (index) and ticker (columns), from the
        currency pair of each period. Tickers without any of their currency pairs in the
        daily exchange rates are left out.
    """
    if rate not in ["closing", "average", "opening"]:
        raise ValueError("Please choose closing, average or opening as rate.")

    daily = daily_exchange_rates.copy()
    daily.index = (
        daily.index.to_timestamp()
        if isinstance(daily.index, pd.PeriodIndex)
        else pd.DatetimeIndex(daily.index)
    ).normalize()
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()

    period_length = pd.DateOffset(months=3) if quarter else pd.DateOffset(years=1)

    rates = {}

    for ticker in period_end_dates.index:
        end_dates = pd.Series(
            pd.DatetimeIndex(period_end_dates.loc[ticker]),
            index=period_end_dates.columns,
        ).sort_values()
        pairs = get_period_currencies(statement_currencies, ticker, end_dates.index)
        available = [pair for pair in pairs.dropna().unique() if pair in daily.columns]

        if not available:
            continue

        # The previous period's end the ticker reported (or one of its reporting periods
        # earlier for the first one) is the day the period starts from; a column of a period
        # it did not report, there for another ticker in the table, is no period of its own.
        reported = (
            reported_periods.loc[ticker]
            .reindex(end_dates.index)
            .fillna(False)
            .astype(bool)
            if reported_periods is not None and ticker in reported_periods.index
            else pd.Series(True, index=end_dates.index)
        )
        reported_ends = end_dates[reported.to_numpy()]
        own_length = period_length
        if len(reported_ends) > 1:
            months = round(reported_ends.diff().dropna().dt.days.median() / 30.44)
            own_length = pd.DateOffset(months=max(int(months), 1))
        start_dates = end_dates.where(reported).ffill().shift(1)
        start_dates = start_dates.fillna(end_dates - own_length)

        ticker_rates = pd.Series(float("nan"), index=end_dates.index, dtype="float64")

        # Each period takes the rates of the pair of the currency it was reported in.
        for currency in available:
            currency_rates = daily[currency].dropna()

            if rate == "average":
                values = [
                    currency_rates.loc[
                        (currency_rates.index > start) & (currency_rates.index <= end)
                    ].mean()
                    for start, end in zip(start_dates, end_dates, strict=True)
                ]
            else:
                dates = end_dates if rate == "closing" else start_dates
                # The last published rate on or before each date, unless that rate is more than
                # a month old: a period ending after the rates do has no rate yet.
                positions = currency_rates.index.searchsorted(dates, side="right") - 1
                values = [
                    (
                        currency_rates.iloc[position]
                        if position >= 0
                        and date - currency_rates.index[position] <= STALE_RATE_DAYS
                        else float("nan")
                    )
                    for position, date in zip(positions, dates, strict=True)
                ]

            ticker_rates = ticker_rates.where(
                pairs != currency,
                pd.Series(values, index=end_dates.index, dtype="float64"),
            )

        rates[ticker] = ticker_rates

    return pd.DataFrame(rates, index=period_end_dates.columns)


CASH_BALANCE_ITEMS = {"Cash Beginning of Period", "Cash End of Period"}


FOREX_CHANGES_ON_CASH = "Forex Changes on Cash"


def get_cash_flows_excluding_forex(
    cash_flow_statement: pd.DataFrame, ticker: str
) -> pd.Series | None:
    """
    Determines the operating, investing and financing cash flows of each period together,
    without the effect of exchange rate changes on the cash held.

    The sources report Net Change in Cash in two ways. FinancialModelingPrep includes the
    effect of exchange rate changes (Cash End of Period - Cash Beginning of Period = Net Change
    in Cash), Yahoo Finance excludes it (Cash End of Period - Cash Beginning of Period = Net
    Change in Cash + Forex Changes on Cash). Which of the two applies is determined per period
    from the cash balances: the convention under which the balances reconcile best is used.
    Without a reported Forex Changes on Cash, Net Change in Cash is taken as the cash flows.

    Args:
        cash_flow_statement (pd.DataFrame): The cash flow statement in its reporting currency
            with a (ticker, item) index and the periods as columns.
        ticker (str): The ticker to determine the cash flows for.

    Returns:
        pd.Series | None: The cash flows per period, or None when Net Change in Cash, Cash
        Beginning of Period or Cash End of Period is not in the statement.
    """
    required = ["Cash Beginning of Period", "Cash End of Period", "Net Change in Cash"]

    if not all((ticker, item) in cash_flow_statement.index for item in required):
        return None

    beginning, end, net_change = (
        cash_flow_statement.loc[(ticker, item), :].astype(float) for item in required
    )
    forex_changes = (
        cash_flow_statement.loc[(ticker, FOREX_CHANGES_ON_CASH), :].astype(float)
        if (ticker, FOREX_CHANGES_ON_CASH) in cash_flow_statement.index
        else pd.Series(float("nan"), index=cash_flow_statement.columns)
    )

    # The part of the change in cash that Net Change in Cash does not explain: zero when it
    # includes the exchange rate effect, the exchange rate effect itself when it does not.
    residual = end - beginning - net_change
    excludes_forex = forex_changes.notna() & (
        (residual - forex_changes).abs() < residual.abs()
    )

    return (net_change - forex_changes.fillna(0)).where(~excludes_forex, net_change)


def reconcile_cash_translation(
    cash_flow_statement: pd.DataFrame,
    ticker: str,
    cash_flows: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Restores the reconciliation of the cash at the beginning and the end of a period after
    a translation in which the cash flows are converted at the average rate of the period
    and the cash balances at closing rates.

    Translated at different rates, the cash flows no longer add up to the change in the
    translated cash balances. IAS 7.28 reports that difference, the effect of exchange rate
    changes on the cash held, as a separate item. Net Change in Cash therefore becomes the
    change in the translated cash balances (so it includes the exchange rate effect, whatever
    the convention of the source) and Forex Changes on Cash takes up the difference with the
    translated operating, investing and financing cash flows. The Forex Changes on Cash row
    is added when the statement does not have it. A period for which one of the items is
    missing is left as it is, which includes the first period when the opening rate of its
    Cash Beginning of Period is not available.

    Args:
        cash_flow_statement (pd.DataFrame): The translated cash flow statement with a
            (ticker, item) index and the periods as columns.
        ticker (str): The ticker to reconcile.
        cash_flows (pd.Series | None, optional): The translated operating, investing and
            financing cash flows per period, as determined with get_cash_flows_excluding_forex
            before the translation and converted at the average rate. Defaults to None, which
            takes them as Net Change in Cash minus Forex Changes on Cash of the translated
            statement.

    Returns:
        pd.DataFrame: The cash flow statement with Net Change in Cash and Forex Changes on
        Cash of the ticker reconciled to the translated cash balances.
    """
    items = ["Cash Beginning of Period", "Cash End of Period", "Net Change in Cash"]

    if not all((ticker, item) in cash_flow_statement.index for item in items):
        return cash_flow_statement

    if (ticker, FOREX_CHANGES_ON_CASH) not in cash_flow_statement.index:
        cash_flow_statement.loc[(ticker, FOREX_CHANGES_ON_CASH), :] = float("nan")

    beginning, end, net_change, forex_changes = (
        cash_flow_statement.loc[(ticker, item), :]
        for item in [*items, FOREX_CHANGES_ON_CASH]
    )

    if cash_flows is None:
        # The operating, investing and financing cash flows, all translated at the average rate.
        cash_flows = net_change - forex_changes.fillna(0)

    reconciled_net_change = end - beginning
    reconciled_forex_changes = reconciled_net_change - cash_flows

    cash_flow_statement.loc[(ticker, "Net Change in Cash"), :] = (
        reconciled_net_change.where(reconciled_forex_changes.notna(), net_change)
    ).to_numpy()
    cash_flow_statement.loc[(ticker, FOREX_CHANGES_ON_CASH), :] = (
        reconciled_forex_changes.where(reconciled_forex_changes.notna(), forex_changes)
    ).to_numpy()

    return cash_flow_statement


def convert_currencies(
    financial_statement_data: pd.DataFrame,
    financial_statement_currencies: pd.Series,
    exchange_rate_data: pd.DataFrame,
    items_not_to_adjust: list[str] | None = None,
    financial_statement_name: str | None = None,
    item_exchange_rate_data: dict[str, pd.DataFrame] | None = None,
    unconverted: set[str] | None = None,
):
    """
    Based on the retrieved currency definitions (e.g. EURUSD=X) for each ticker, obtained
    through using the `determine_currencies` function, convert the financial statement data
    to the historical currency.

    Each period is converted at the rate of `exchange_rate_data` for that period. Following
    IAS 21.39-40 and IAS 7.25-28, the caller passes the closing rate (the rate at the end of
    the period) for the balance sheet and the average rate of the period for the income and
    cash flow statements. Items that describe a balance at a moment in time within a flow
    statement, such as the cash at the beginning and the end of the period, take their own
    rate through `item_exchange_rate_data`.

    The function reports the tickers that are converted and the currencies that they are
    converted from and to. If the currency is the same, then no conversion is applied.

    The function will also report the tickers that could not be converted. This is usually
    due to the fact that the currency is not available in the historical data.

    Args:
        financial_statement_data (pd.DataFrame): A DataFrame containing the financial statement data.
        financial_statement_currencies (pd.Series): A Series containing the currency symbols per ticker,
            with the pair of every period in its attrs as determine_currencies sets them (see
            get_period_currencies), so each period is converted from the currency it was reported in.
        exchange_rate_data (pd.DataFrame): The exchange rate per period (index), with as columns either
            the currency pairs (e.g. EURUSD=X) or the tickers, the latter for rates that depend on each
            ticker's fiscal periods (see get_statement_exchange_rates). A ticker column takes precedence
            over the column of its currency pair.
        items_not_to_adjust (list[str]): A list containing the items that should not be adjusted. Defaults to None.
        financial_statement_name (str | None): The name of the statement being converted, used in the log
            message that reports which tickers were converted. Defaults to None.
        item_exchange_rate_data (dict[str, pd.DataFrame] | None): The exchange rate data for specific items,
            as {item: exchange rate data}, used instead of exchange_rate_data for those items, e.g. the closing
            rate of the previous period for Cash Beginning of Period. Defaults to None.
        unconverted (set[str] | None): Where the tickers without an exchange rate, whose statement stays in
            the currency it is reported in, are added. Defaults to None.

    Returns:
        pd.DataFrame: A DataFrame containing the converted financial statement data.
    """
    no_data = []
    no_rate = {}

    # Cast upfront: pandas 3.0 bans silently upcasting int columns on `.loc`.
    financial_statement_data = financial_statement_data.astype("float64")

    periods = financial_statement_data.columns
    tickers = financial_statement_data.index.get_level_values(0).unique()
    currencies: dict[str, list[str]] = {}

    for ticker in tickers:
        try:
            # The pair of each period: a company that changed its reporting currency is
            # translated from the currency of each period (IAS 21.39).
            pairs = get_period_currencies(
                financial_statement_currencies, ticker, periods
            )

            if pairs.isna().all():
                no_data.append(ticker)
                continue

            same_currency = pairs.map(
                lambda pair: pd.isna(pair) or is_same_currency(pair[:3], pair[3:6])
            ).astype(bool)

            if same_currency.all():
                continue

            # The retrieved rate is between major units even when the price is quoted in a fractional one, so it is scaled onto that unit here.  # noqa: E501
            minor_unit_factor = pairs.map(
                lambda pair: (
                    float("nan")
                    if pd.isna(pair)
                    else get_minor_unit_factor(pair[:3], pair[3:6])
                )
            ).astype("float64")

            def period_rates(rate_data: pd.DataFrame) -> pd.Series:
                """The rate of each period, from the ticker's column or else its pair's."""
                if ticker in rate_data.columns:
                    # reindex (not .loc) since older periods can predate the FX pair's own history, e.g. a statement stretching back to 1999 when TWDUSD=X only starts in 2004 — those periods get NaN rather than raising and dropping the whole ticker from conversion.  # noqa: E501
                    rates = rate_data[ticker].reindex(periods)
                else:
                    rates = pd.Series(float("nan"), index=periods, dtype="float64")

                    for pair in pairs.dropna().unique():
                        if pair in rate_data.columns:
                            rates = rates.where(
                                pairs != pair, rate_data[pair].reindex(periods)
                            )

                # The periods reported in the currency of the prices need no conversion.
                return rates.astype("float64").where(~same_currency, 1.0)

            rates = period_rates(exchange_rate_data)

            if rates[~same_currency].isna().all():
                # Column exists (placeholder from a partly-failed batch fetch) but no provider published a rate.
                no_rate[ticker] = ", ".join(
                    f"{pair[:3]} to {pair[3:6]}"
                    for pair in pairs[~same_currency].unique()
                )
                continue

            if items_not_to_adjust is not None:
                items_to_adjust = [
                    item
                    for item in financial_statement_data.index.get_level_values(level=1)
                    if item not in items_not_to_adjust
                ]
            else:
                items_to_adjust = financial_statement_data.index.get_level_values(
                    level=1
                )

            # Items with a rate of their own are converted separately below.
            item_rates = {
                item: period_rates(rate_data)
                for item, rate_data in (item_exchange_rate_data or {}).items()
                if item in items_to_adjust
                and (ticker, item) in financial_statement_data.index
                and (
                    ticker in rate_data.columns
                    or any(pair in rate_data.columns for pair in pairs.dropna())
                )
            }
            items_to_adjust = [
                item for item in items_to_adjust if item not in item_rates
            ]

            # The cash flows without the exchange rate effect, determined before the
            # translation since the convention of the source shows in the local balances.
            local_cash_flows = (
                get_cash_flows_excluding_forex(financial_statement_data, ticker)
                if set(item_rates) >= CASH_BALANCE_ITEMS
                else None
            )

            financial_statement_data.loc[(ticker, items_to_adjust), :] = (
                financial_statement_data.loc[(ticker, items_to_adjust), :].mul(
                    rates * minor_unit_factor,
                    axis=1,
                )
            ).to_numpy()

            for item, item_rate in item_rates.items():
                financial_statement_data.loc[(ticker, item), :] = (
                    financial_statement_data.loc[(ticker, item), :]
                    * item_rate
                    * minor_unit_factor
                ).to_numpy()

            if set(item_rates) >= CASH_BALANCE_ITEMS:
                financial_statement_data = reconcile_cash_translation(
                    financial_statement_data,
                    ticker,
                    cash_flows=(
                        local_cash_flows * rates * minor_unit_factor
                        if local_cash_flows is not None
                        else None
                    ),
                )

            for pair in pairs[~same_currency].unique():
                currencies.setdefault(pair, []).append(ticker)
        except (KeyError, ValueError):
            no_data.append(ticker)
            continue

    if no_data:
        logger.warning(
            "The following tickers could not be verified whether the currency of the "
            "historical data matches with the financial statement data: "
            "%s",
            ", ".join(no_data),
        )

    if no_rate:
        logger.warning(
            "No exchange rate is available for the financial statements of %s, so they stay in "
            "the currency they are reported in: their ratios with a share price or market cap "
            "mix two currencies.",
            ", ".join(f"{ticker} ({pairs})" for ticker, pairs in no_rate.items()),
            extra=logger_model.QUALIFIES_ANSWER,
        )

    if unconverted is not None:
        # A later retrieval can have the rate an earlier one missed.
        unconverted.difference_update(tickers)
        unconverted.update(no_rate)

    currencies_text = []
    for currency, ticker_match in currencies.items():
        base_currency, quote_currency = currency[:3], currency[3:6]

        if not is_same_currency(base_currency, quote_currency):
            for ticker in ticker_match:
                currencies_text.append(
                    f"{ticker} ({base_currency} to {quote_currency})"
                )

    if currencies_text:
        logger.info(
            "Converting %s currency to match OHLC for: %s",
            financial_statement_name or "financial statement",
            ", ".join(currencies_text),
        )

    return financial_statement_data
