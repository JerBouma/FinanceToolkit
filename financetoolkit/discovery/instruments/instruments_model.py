"""Instruments Model"""

__docformat__ = "google"

import difflib
import re

import numpy as np
import pandas as pd

from financetoolkit.cache.cache_controller import Cache
from financetoolkit.discovery.sources import finance_database_model
from financetoolkit.discovery.sources.finance_database_model import (
    ASSET_CLASSES,
    SEARCH_NAME,
)
from financetoolkit.economics.helpers import COUNTRY_CODES
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.error_model import InvalidArgumentError
from financetoolkit.utilities.statistics_model import normalize_country_name

logger = logger_model.get_logger()

# The queries are put together from the column names below, never from what is passed: values are
# always bound as parameters.
# ruff: noqa: S608

# The columns of the Finance Database that are not its name in title case.
COLUMN_NAMES = {
    "mic": "MIC",
    "isin": "ISIN",
    "cusip": "CUSIP",
    "figi": "FIGI",
    "composite_figi": "Composite FIGI",
    "shareclass_figi": "Share Class FIGI",
    "cik": "CIK",
    "lei": "LEI",
    "zipcode": "Zip Code",
    # The size class of a company, not an amount.
    "market_cap": "Market Cap Size",
}

# The columns a list shows; the profile of an instrument has all of them.
LIST_COLUMNS = {
    "stocks": [
        "name",
        "currency",
        "sector",
        "industry_group",
        "industry",
        "country",
        "exchange",
        "market",
        "market_cap",
        "isin",
    ],
    "etfs": [
        "name",
        "currency",
        "category_group",
        "category",
        "family",
        "exchange",
        "isin",
    ],
    "indices": ["name", "currency", "category_group", "category", "exchange"],
    "currencies": ["name", "base_currency", "quote_currency"],
    "cryptocurrencies": ["name", "cryptocurrency", "currency"],
}

# The columns that divide an asset class into groups, which can be counted.
CATEGORIES = {
    "stocks": [
        "sector",
        "industry_group",
        "industry",
        "country",
        "market_cap",
        "exchange",
        "market",
        "currency",
    ],
    "etfs": ["category_group", "category", "family", "exchange", "currency"],
    "indices": ["category_group", "category", "exchange", "currency"],
    "currencies": ["base_currency", "quote_currency"],
    "cryptocurrencies": ["cryptocurrency", "currency"],
}

# From large to small, the order in which companies are listed.
MARKET_CAP_SIZES = [
    "Mega Cap",
    "Large Cap",
    "Mid Cap",
    "Small Cap",
    "Micro Cap",
    "Nano Cap",
]

# The sectors of the stock screener that have another name in the Finance Database.
SECTOR_ALIASES = {
    "basic materials": "Materials",
    "consumer cyclical": "Consumer Discretionary",
    "consumer defensive": "Consumer Staples",
    "financial services": "Financials",
    "healthcare": "Health Care",
    "technology": "Information Technology",
}

# The names of exchanges by their market identifier code (ISO 10383). The Finance Database has the
# name of the market for stocks only, and splits some exchanges over several names.
EXCHANGE_NAMES = {
    "euronext amsterdam": "XAMS",
    "euronext athens": "ASEX",
    "euronext brussels": "XBRU",
    "euronext dublin": "XDUB",
    "euronext lisbon": "XLIS",
    "euronext oslo børs": "XOSL",
    "euronext oslo": "XOSL",
    "euronext paris": "XPAR",
    "nasdaq": "XNAS",
    "nyse": "XNYS",
    "new york stock exchange": "XNYS",
    "amex": "XASE",
    "nyse american": "XASE",
    "nyse arca": "ARCX",
    "cboe bzx exchange": "BATS",
    "otc markets": "OTCM",
    "toronto stock exchange": "XTSE",
    "tsx": "XTSE",
    "tsx venture exchange": "XTSX",
    "cboe canada": "NEOE",
    "canadian securities exchange": "XCNQ",
    "mexico stock exchange": "XMEX",
    "b3": "BVMF",
    "bolsas y mercados argentinos": "XBUE",
    "bolsa de comercio de santiago de chile": "XSGO",
    "bolsa de valores de colombia": "XBOG",
    "bolsa de valores de caracas": "BVCA",
    "lse": "XLON",
    "london stock exchange": "XLON",
    "aquis exchange": "AQXE",
    "xetra": "XETR",
    "frankfurt stock exchange": "XFRA",
    "berlin stock exchange": "XBER",
    "dusseldorf stock exchange": "XDUS",
    "hamburg stock exchange": "XHAM",
    "hanover stock exchange": "XHAN",
    "munich stock exchange": "XMUN",
    "stuttgart stock exchange": "XSTU",
    "six swiss exchange": "XSWX",
    "vienna stock exchange": "XWBO",
    "borsa italiana": "XMIL",
    "bolsa de madrid": "XMAD",
    "warsaw stock exchange": "XWAR",
    "prague stock exchange": "XPRA",
    "budapest stock exchange": "XBUD",
    "nasdaq copenhagen": "XCSE",
    "nasdaq helsinki": "XHEL",
    "nasdaq iceland": "XICE",
    "nasdaq stockholm": "XSTO",
    "nasdaq riga": "XRIS",
    "nasdaq tallinn": "XTAL",
    "nasdaq vilnius": "XLIT",
    "borsa istanbul": "XIST",
    "moscow exchange": "MISX",
    "tel aviv stock exchange": "XTAE",
    "saudi arabian stock exchange": "XSAU",
    "qatar stock exchange": "DSMD",
    "egyptian exchange": "XCAI",
    "johannesburg stock exchange": "XJSE",
    "tokyo stock exchange": "XJPX",
    "osaka exchange": "XOSE",
    "hong kong stock exchange": "XHKG",
    "shanghai stock exchange": "XSHG",
    "shenzhen stock exchange": "XSHE",
    "taiwan stock exchange": "XTAI",
    "taipei stock exchange": "ROCO",
    "kospi stock market": "XKRX",
    "kosdaq": "XKOS",
    "national stock exchange of india": "XNSE",
    "bse india": "XBOM",
    "singapore exchange": "XSES",
    "bursa malaysia": "XKLS",
    "indonesia stock exchange": "XIDX",
    "the stock exchange of thailand": "XBKK",
    "colombo stock exchange": "XCOL",
    "australian securities exchange": "XASX",
    "new zealand exchange": "XNZE",
}

# The columns that identify a security, with the shape of each, so that a search can tell an ISIN
# from a name.
IDENTIFIERS = {
    "isin": re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]"),
    "lei": re.compile(r"[A-Z0-9]{18}[0-9]{2}"),
    "cusip": re.compile(r"[A-Z0-9]{8}[0-9]"),
    "figi": re.compile(r"BBG[A-Z0-9]{9}"),
    "composite_figi": re.compile(r"BBG[A-Z0-9]{9}"),
    "shareclass_figi": re.compile(r"BBG[A-Z0-9]{9}"),
    "cik": re.compile(r"[0-9]{10}"),
}

# The futures of Yahoo Finance with a daily price history: the symbol, name, category, currency
# and exchange. A price in USX or GBX is in cents or pence.
COMMODITIES = [
    ("CL=F", "Crude Oil (WTI)", "Energy", "USD", "NYMEX"),
    ("BZ=F", "Brent Crude Oil", "Energy", "USD", "NYMEX"),
    ("NG=F", "Natural Gas (Henry Hub)", "Energy", "USD", "NYMEX"),
    ("QG=F", "E-mini Natural Gas", "Energy", "USD", "NYMEX"),
    ("TTF=F", "Natural Gas (Dutch TTF)", "Energy", "EUR", "NYMEX"),
    ("RB=F", "Gasoline (RBOB)", "Energy", "USD", "NYMEX"),
    ("HO=F", "Heating Oil", "Energy", "USD", "NYMEX"),
    ("GC=F", "Gold", "Precious Metals", "USD", "COMEX"),
    ("MGC=F", "Micro Gold", "Precious Metals", "USD", "COMEX"),
    ("SI=F", "Silver", "Precious Metals", "USD", "COMEX"),
    ("SIL=F", "Micro Silver", "Precious Metals", "USD", "COMEX"),
    ("PL=F", "Platinum", "Precious Metals", "USD", "NYMEX"),
    ("PA=F", "Palladium", "Precious Metals", "USD", "NYMEX"),
    ("HG=F", "Copper", "Industrial Metals", "USD", "COMEX"),
    ("ALI=F", "Aluminum", "Industrial Metals", "USD", "COMEX"),
    ("AEP=F", "Aluminium European Premium", "Industrial Metals", "USD", "COMEX"),
    ("HRC=F", "Hot-Rolled Coil Steel", "Industrial Metals", "USD", "COMEX"),
    ("TIO=F", "Iron Ore (62% Fe)", "Industrial Metals", "USD", "COMEX"),
    ("ZC=F", "Corn", "Grains and Oilseeds", "USX", "CBOT"),
    ("ZW=F", "Wheat (Chicago SRW)", "Grains and Oilseeds", "USX", "CBOT"),
    ("KE=F", "Wheat (Kansas City HRW)", "Grains and Oilseeds", "USX", "CBOT"),
    ("ZS=F", "Soybeans", "Grains and Oilseeds", "USX", "CBOT"),
    ("ZM=F", "Soybean Meal", "Grains and Oilseeds", "USD", "CBOT"),
    ("ZL=F", "Soybean Oil", "Grains and Oilseeds", "USX", "CBOT"),
    ("ZO=F", "Oats", "Grains and Oilseeds", "USX", "CBOT"),
    ("ZR=F", "Rough Rice", "Grains and Oilseeds", "USD", "CBOT"),
    ("KC=F", "Coffee", "Softs", "USX", "ICE US"),
    ("SB=F", "Sugar", "Softs", "USX", "ICE US"),
    ("OJ=F", "Orange Juice", "Softs", "USX", "ICE US"),
    ("LBR=F", "Lumber", "Softs", "USD", "CME"),
    ("LE=F", "Live Cattle", "Livestock", "USX", "CME"),
    ("GF=F", "Feeder Cattle", "Livestock", "USX", "CME"),
    ("HE=F", "Lean Hogs", "Livestock", "USX", "CME"),
    ("DC=F", "Class III Milk", "Dairy", "USD", "CME"),
    ("CB=F", "Butter", "Dairy", "USX", "CME"),
    ("CSC=F", "Cheese", "Dairy", "USD", "CME"),
    ("GNF=F", "Nonfat Dry Milk", "Dairy", "USX", "CME"),
]


def get_column_name(column: str) -> str:
    """
    The name a column of the Finance Database has in a result, such as "Industry Group": words
    with capitals instead of underscores.

    Args:
        column (str): The column, as the Finance Database names it.

    Returns:
        str: The name.
    """
    return COLUMN_NAMES.get(column, column.replace("_", " ").title())


def _escape(text: str) -> str:
    """The text with the wildcards of SQL's LIKE made literal, with "!" as escape character."""
    return re.sub(r"([!%_])", r"!\1", text)


def _format_instruments(instruments: pd.DataFrame) -> pd.DataFrame:
    """The instruments by their symbol, with the names of the columns written out."""
    instruments = instruments.rename(columns=get_column_name)
    for column in ("Delisted", "Primary Listing"):
        if column in instruments.columns:
            instruments[column] = instruments[column] == "True"
    if "Listings" in instruments.columns:
        instruments["Listings"] = pd.to_numeric(instruments["Listings"])

    return instruments.set_index("Symbol")


def _get_order(columns: list[str], primary_first: bool = False) -> str:
    """
    The SQL order of instruments: the largest companies first, and within a size the primary
    listings, those on most exchanges, those with an LEI (which depositary receipts tend to
    miss) and the shortest names and symbols. A search and the listings of one security put the
    primary listing before the size.
    """
    order = []
    if "market_cap" in columns:
        sizes = " ".join(
            f"WHEN '{size}' THEN {rank}" for rank, size in enumerate(MARKET_CAP_SIZES)
        )
        order.append(f"CASE market_cap {sizes} ELSE {len(MARKET_CAP_SIZES)} END")
    if "primary_listing" in columns:
        order.insert(
            0 if primary_first else len(order), "primary_listing = 'True' DESC"
        )
    if "listings" in columns:
        order.append("CAST(listings AS INTEGER) DESC")
    if "lei" in columns:
        order.append("lei IS NULL")

    return ", ".join([*order, "LENGTH(name)", "LENGTH(symbol)", "symbol"])


def _find_category(options: pd.DataFrame, column: str, value: str) -> list[str]:
    """The values of a category that a name stands for, see `resolve_category`."""
    text = value.strip()
    if column == "country":
        text = COUNTRY_CODES.get(text.upper(), text)
        text = str(normalize_country_name(text, options[column].dropna()))
    elif column == "sector":
        text = SECTOR_ALIASES.get(text.lower(), text)
    elif column == "market_cap" and not text.lower().endswith("cap"):
        text = f"{text} Cap"
    elif column == "exchange":
        text = EXCHANGE_NAMES.get(text.lower(), text)

    names = options.astype("string").apply(lambda known: known.str.lower())
    for name in (text.lower(), value.strip().lower()):
        found = (names == name).fillna(False).any(axis=1)
        if found.any():
            return sorted(options.loc[found, column].unique())

    return []


def resolve_category(
    asset_class: str, column: str, value: str | list[str], cache: Cache | None = None
) -> list[str]:
    """
    Find the values of a category that an argument names, in any casing: a country also by its
    short name ("USA") or code ("US"), a sector also by its name in the stock screener
    ("Technology") and an exchange by its code ("AMS"), market identifier code ("XAMS") or name
    ("Euronext Amsterdam").

    Args:
        asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
            "cryptocurrencies".
        column (str): The column, as the Finance Database names it.
        value (str | list[str]): The value or values to find. A value with commas can be split over
            several items ("Oil", "Gas & Fuels"), as a list written as text is.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        list[str]: The values as the Finance Database writes them. An exchange can have several:
        "NASDAQ" covers its three market tiers.

    Raises:
        InvalidArgumentError: If the category does not have a value, naming the closest ones.
    """
    names = [column]
    if column == "exchange":
        available = finance_database_model.get_columns(asset_class, cache)
        names += [name for name in ("mic", "market") if name in available]

    options = finance_database_model.run_query(
        asset_class,
        f"SELECT DISTINCT {', '.join(names)} FROM instruments WHERE {column} IS NOT NULL",
        cache=cache,
    )
    remaining = [value] if isinstance(value, str) else [str(item) for item in value]
    found: list[str] = []
    while remaining:
        # The most items that form a value together, down to the first one by itself.
        for count in range(len(remaining), 0, -1):
            if matches := _find_category(options, column, ", ".join(remaining[:count])):
                break
        else:
            raise InvalidArgumentError(
                _describe_unknown_category(asset_class, column, remaining[0], options)
            )
        found += matches
        remaining = remaining[count:]

    return list(dict.fromkeys(found))


def _describe_unknown_category(
    asset_class: str, column: str, value: str, options: pd.DataFrame
) -> str:
    """The message for a value a category does not have, naming the closest or all values."""
    known = sorted({str(name) for name in options.stack()})
    message = f"The {asset_class} of the Finance Database have no {column.replace('_', ' ')} {value!r}. "
    # A name is close as a whole or by one of its words ("Vangard", "Euronext").
    spellings: dict[str, list[str]] = {}
    for name in known:
        for spelling in {name.lower(), *name.lower().split()}:
            spellings.setdefault(spelling, []).append(name)
    closest = list(
        dict.fromkeys(
            name
            for match in difflib.get_close_matches(
                value.strip().lower(), spellings, n=5, cutoff=0.7
            )
            for name in spellings[match]
        )
    )[:5]
    if len(known) <= 15:  # noqa: PLR2004
        message += f"Please pass one of {', '.join(map(repr, known))}. "
    elif closest:
        message += f"Did you mean {' or '.join(map(repr, closest))}? "

    category = column.replace("market_cap", "market_cap_size")

    return f"{message}get_instrument_categories('{asset_class}', '{category}') lists every value."


def _get_conditions(
    asset_class: str,
    filters: dict[str, str | list[str] | None],
    description: str | None,
    primary_only: bool,
    include_delisted: bool,
    cache: Cache | None,
) -> tuple[str, list[str]]:
    """
    The SQL conditions of a selection and their values.

    Raises:
        InvalidArgumentError: If a filter has a value the category does not have.
    """
    columns = finance_database_model.get_columns(asset_class, cache)
    conditions, parameters = ["1 = 1"], []

    for column, wanted in filters.items():
        if not wanted:
            continue
        values = resolve_category(asset_class, column, wanted, cache)
        conditions.append(f"{column} IN ({', '.join('?' * len(values))})")
        parameters += values

    # Every word has to be in the description or the name, in any order.
    for word in (description or "").split():
        conditions.append("(summary LIKE ? ESCAPE '!' OR name LIKE ? ESCAPE '!')")
        parameters += [f"%{_escape(word)}%"] * 2

    if not include_delisted and "delisted" in columns:
        conditions.append("delisted IS NOT 'True'")
    if primary_only and "primary_listing" in columns:
        conditions.append("primary_listing = 'True'")
    elif primary_only:
        logger.warning(
            "The Finance Database does not say which of the %s are primary listings, so every "
            "listing is included.",
            asset_class,
            extra=logger_model.QUALIFIES_ANSWER,
        )

    return " AND ".join(conditions), parameters


def get_instruments(
    asset_class: str,
    filters: dict[str, str | list[str] | None] | None = None,
    description: str | None = None,
    primary_only: bool = False,
    include_delisted: bool = False,
    cache: Cache | None = None,
) -> pd.DataFrame:
    """
    List the instruments of an asset class that match every filter, the largest companies first.

    Args:
        asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
            "cryptocurrencies".
        filters (dict[str, str | list[str] | None] | None): The value or values to keep per column
            of the Finance Database, see `resolve_category`. Defaults to None, which keeps all.
        description (str | None): Words that all have to be in the description or name. Defaults
            to None.
        primary_only (bool): Whether to keep only the primary listings of every instrument. Defaults
            to False.
        include_delisted (bool): Whether to include instruments that no longer trade. Defaults to
            False.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The instruments by symbol, with the columns in `LIST_COLUMNS`.

    Raises:
        InvalidArgumentError: If a filter has a value the category does not have.
    """
    conditions, parameters = _get_conditions(
        asset_class, filters or {}, description, primary_only, include_delisted, cache
    )
    columns = LIST_COLUMNS[asset_class] + (["delisted"] if include_delisted else [])
    order = _get_order(finance_database_model.get_columns(asset_class, cache))

    instruments = finance_database_model.run_query(
        asset_class,
        f"SELECT symbol, {', '.join(columns)} FROM instruments "
        f"WHERE {conditions} ORDER BY {order}",
        parameters,
        cache,
    )
    if instruments.empty:
        logger.warning(
            "None of the %s in the Finance Database matches every filter.",
            asset_class,
            extra=logger_model.QUALIFIES_ANSWER,
        )

    return _format_instruments(instruments)


def _search_commodities(symbol: str, words: str) -> pd.DataFrame:
    """The commodities that match a search, with the same ranks as `search_instruments`."""
    commodities = get_commodity_list().reset_index()
    commodities.columns = commodities.columns.str.lower()
    names = commodities["name"].map(finance_database_model.normalize_text)
    ranks = pd.Series(np.nan, index=commodities.index)
    if words:
        padded = " " + names
        ranks[
            [all(f" {word}" in name for word in words.split()) for name in padded]
        ] = 7
        ranks[names.str.startswith(words)] = 6
        ranks[names.str.startswith(f"{words} ")] = 4
        ranks[names == words] = 3
    ranks[commodities["symbol"].isin([symbol, f"{symbol}=F"])] = 0

    return (
        commodities.assign(asset_class="commodities", match=ranks)
        .dropna(subset="match")
        .sort_values("match", kind="stable", ignore_index=True)[
            ["symbol", "name", "asset_class", "currency", "exchange", "match"]
        ]
    )


def search_instruments(
    query: str,
    asset_classes: list[str],
    limit: int = 25,
    primary_only: bool = False,
    include_delisted: bool = False,
    cache: Cache | None = None,
) -> pd.DataFrame:
    """
    Search instruments by symbol, name or identifier, the best match first.

    An ISIN, CUSIP, FIGI, LEI or CIK is recognised by its shape and finds the securities that have it.
    Anything else is compared with the symbols and names: an exact symbol comes first, then an
    exact name, a name that starts with the query, a symbol that does, and names that have its
    words. A share class can be written as in "BRK.B", "BRK/B" and "BRK-B", the last being the
    symbol. Instruments that match equally well are in the order of `get_instruments`.

    Args:
        query (str): The symbol, name or identifier.
        asset_classes (list[str]): The asset classes to search. Options are: "stocks", "etfs",
            "indices", "currencies", "cryptocurrencies", "commodities".
        limit (int): The most instruments to return. Defaults to 25.
        primary_only (bool): Whether to keep only the primary listings of every instrument. Defaults
            to False.
        include_delisted (bool): Whether to include instruments that no longer trade. Defaults to
            False.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The Name, Asset Class, Currency and Exchange by symbol.
    """
    symbol = query.strip().upper()
    words = finance_database_model.normalize_text(query)
    identifiers = [
        name for name, shape in IDENTIFIERS.items() if shape.fullmatch(symbol)
    ]
    # A CIK is written with and without its leading zeros.
    is_number = symbol.isdigit() and len(symbol) <= 10  # noqa: PLR2004
    results = []

    for asset_class in asset_classes:
        if asset_class == "commodities":
            results.append(_search_commodities(symbol, words))
            continue
        columns = finance_database_model.get_columns(asset_class, cache)
        conditions, parameters = _get_conditions(
            asset_class, {}, None, primary_only, include_delisted, cache
        )
        matches = [
            "WHEN symbol = ? THEN 0",
            "WHEN symbol IN (?, ?) THEN 1",
        ]
        values = [symbol, f"^{symbol}", re.sub(r"[./](?=[A-Z]$)", "-", symbol)]
        for column in identifiers:
            if column in columns:
                matches.append(f"WHEN {column} = ? THEN 2")
                values.append(symbol)
        if is_number and "cik" in columns:
            matches.append("WHEN cik = ? THEN 2")
            values.append(symbol.zfill(10))
        if words:
            matches += [
                f"WHEN {SEARCH_NAME} = ? THEN 3",
                f"WHEN {SEARCH_NAME} LIKE ? ESCAPE '!' THEN 4",
            ]
            values += [words, f"{words} %"]
        matches.append("WHEN symbol LIKE ? ESCAPE '!' THEN 5")
        values.append(f"{_escape(symbol)}%")
        if words:
            matches.append(f"WHEN {SEARCH_NAME} LIKE ? ESCAPE '!' THEN 6")
            values.append(f"{words}%")
            every_word = " AND ".join(
                [f"' ' || {SEARCH_NAME} LIKE ? ESCAPE '!'"] * len(words.split())
            )
            matches.append(f"WHEN {every_word} THEN 7")
            values += [f"% {word}%" for word in words.split()]

        exchange = "exchange" if "exchange" in columns else "NULL AS exchange"
        currency = (
            "quote_currency AS currency" if "quote_currency" in columns else "currency"
        )
        order = _get_order(columns, primary_first=True)
        results.append(
            finance_database_model.run_query(
                asset_class,
                f"SELECT symbol, name, '{asset_class}' AS asset_class, {currency}, {exchange}, "
                f"CASE {' '.join(matches)} END AS match FROM instruments "
                f"WHERE match IS NOT NULL AND {conditions} ORDER BY match, {order} LIMIT ?",
                [*values, *parameters, limit],
                cache,
            )
        )

    found = pd.concat([result for result in results if not result.empty] or results[:1])
    if found.empty:
        logger.warning(
            "The Finance Database has no stock, ETF, index, currency or cryptocurrency that "
            "matches %r (mutual funds are not in it)%s",
            query,
            (
                "."
                if include_delisted
                else ". Those that no longer trade are found with include_delisted=True."
            ),
            extra=logger_model.QUALIFIES_ANSWER,
        )

    # The place within the asset class decides between equal matches, so that the thousands of
    # stocks do not push a cryptocurrency or index of the same name out of sight.
    return _format_instruments(
        found.assign(place=found.index)
        .sort_values(["match", "place"], kind="stable")
        .head(limit)
        .drop(columns=["match", "place"])
    )


def get_instrument_categories(
    asset_class: str,
    category: str,
    filters: dict[str, str | list[str] | None] | None = None,
    primary_only: bool = False,
    include_delisted: bool = False,
    cache: Cache | None = None,
) -> pd.DataFrame:
    """
    Count the instruments of an asset class per value of a category, such as the number of stocks
    per industry.

    The formula is as follows:

    - Share = Instruments / sum(Instruments)

    Args:
        asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
            "cryptocurrencies".
        category (str): The column to count by, as the Finance Database names it.
        filters (dict[str, str | list[str] | None] | None): The value or values to keep per column
            before counting. Defaults to None, which counts all.
        primary_only (bool): Whether to count only the primary listings of every instrument.
            Defaults to False.
        include_delisted (bool): Whether to count instruments that no longer trade. Defaults to
            False.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The number of Instruments and their Share per value, the most first.
        Instruments without a value are not counted.
    """
    conditions, parameters = _get_conditions(
        asset_class, filters or {}, None, primary_only, include_delisted, cache
    )
    counts = finance_database_model.run_query(
        asset_class,
        f"SELECT {category}, COUNT(*) AS instruments FROM instruments WHERE {conditions} "
        f"AND {category} IS NOT NULL GROUP BY {category} ORDER BY instruments DESC, {category}",
        parameters,
        cache,
    ).rename(columns=get_column_name)
    counts["Share"] = counts["Instruments"] / counts["Instruments"].sum()

    return counts.set_index(get_column_name(category))


def _find_asset_class(symbol: str, cache: Cache | None) -> str | None:
    """The asset class of a symbol, None when the Finance Database does not have it."""
    for asset_class in ASSET_CLASSES:
        if len(
            finance_database_model.run_query(
                asset_class,
                "SELECT symbol FROM instruments WHERE symbol = ?",
                [symbol],
                cache,
            )
        ):
            return asset_class

    return None


def get_instrument_profile(
    symbols: list[str], cache: Cache | None = None
) -> pd.DataFrame:
    """
    Get everything the Finance Database has on instruments: their description, classification,
    listing and identifiers.

    Args:
        symbols (list[str]): The symbols, of any asset class.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The fields as rows, with a column per symbol. A field that an asset class
        does not have is NaN, and one that none of the symbols has is left out.
    """
    profiles = {}
    for symbol in map(str.upper, symbols):
        asset_class = _find_asset_class(symbol, cache)
        if asset_class is None:
            logger.warning(
                "The Finance Database does not have %s.",
                symbol,
                extra=logger_model.QUALIFIES_ANSWER,
            )
            continue
        profile = finance_database_model.run_query(
            asset_class,
            "SELECT * FROM instruments WHERE symbol = ?",
            [symbol],
            cache,
        ).drop(columns=SEARCH_NAME)
        profile.insert(1, "asset_class", asset_class)
        profiles[symbol] = _format_instruments(profile).iloc[0]

    # Concatenated in the order of the fields of the first instrument that has them.
    return (
        pd.DataFrame(profiles)
        .reindex(
            dict.fromkeys(
                field for profile in profiles.values() for field in profile.index
            )
        )
        .dropna(how="all")
    )


def get_listings(
    symbol: str, include_delisted: bool = False, cache: Cache | None = None
) -> pd.DataFrame:
    """
    List every listing of a stock or ETF: the same security on other exchanges and in other
    currencies.

    Two listings are of the same security when they share an ISIN or a share class FIGI. An ISIN of
    a depositary receipt can be that of the share it stands for, so receipts can be among them.

    Args:
        symbol (str): One of the listings.
        include_delisted (bool): Whether to include listings that no longer trade. Defaults to
            False.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The Name, Currency, Exchange and identifiers by symbol, the listing asked for
        first. Empty when the Finance Database does not have the symbol.
    """
    symbol = symbol.upper()
    asset_class = _find_asset_class(symbol, cache)
    if asset_class not in ("stocks", "etfs"):
        logger.warning(
            "The Finance Database has no listings of %s: it has them for stocks and ETFs.",
            symbol,
            extra=logger_model.QUALIFIES_ANSWER,
        )
        return pd.DataFrame()

    columns = finance_database_model.get_columns(asset_class, cache)
    keys = [column for column in ("isin", "shareclass_figi") if column in columns]
    shown = [
        column
        for column in ("name", "currency", "exchange", "market", *keys)
        if column in columns
    ]
    same = " OR ".join(
        f"{key} IN (SELECT {key} FROM instruments WHERE symbol = ?)" for key in keys
    )
    conditions, _ = _get_conditions(
        asset_class, {}, None, False, include_delisted, cache
    )

    return _format_instruments(
        finance_database_model.run_query(
            asset_class,
            f"SELECT symbol, {', '.join(shown)} FROM instruments WHERE symbol = ? "
            f"OR (({same}) AND {conditions}) "
            f"ORDER BY symbol != ?, {_get_order(columns, primary_first=True)}",
            [symbol] * (len(keys) + 2),
            cache,
        )
    )


def _get_company_keys(stocks: pd.DataFrame) -> list[set[tuple[str, str]]]:
    """
    What identifies the company of every stock: its name, SEC and LEI number, ISIN and website.
    The website tells that a depositary receipt with an ISIN and name of its own, such as
    "Apple CDR (CAD Hedged)", is of the same company. Its whole address counts, as companies can
    share a domain, such as the SpareBank 1 banks.
    """
    stocks = stocks[[SEARCH_NAME, "cik", "lei", "isin", "website"]].copy()
    stocks["website"] = stocks["website"].str.replace(
        r"^(https?://)?(www\.)?|/+$", "", regex=True
    )

    return [
        {(column, value) for column, value in row.items() if not pd.isna(value)}
        for row in stocks.to_dict("records")
    ]


def get_similar_stocks(
    symbol: str,
    same_country: bool = False,
    limit: int = 10,
    cache: Cache | None = None,
) -> pd.DataFrame:
    """
    Find the companies most like a company: in the same industry and closest in size, those of
    its own country first among companies of an equal size.

    Every company appears once, by its first listing in the order of `get_instruments`. A stock
    without any identifier or website is left out, as it can be a receipt of another company.

    Args:
        symbol (str): One of the listings of the company.
        same_country (bool): Whether to keep only companies of the same country. Defaults to
            False.
        limit (int): The most companies to return. Defaults to 10.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The companies by symbol, with the columns in `LIST_COLUMNS`. Empty when the
        Finance Database does not have the stock or its industry, or its country when that has
        to be the same.
    """
    symbol = symbol.upper()
    stock = finance_database_model.run_query(
        "stocks", "SELECT * FROM instruments WHERE symbol = ?", [symbol], cache
    )
    required = ["industry", "country"] if same_country else ["industry"]
    if stock.empty or stock[required].isna().any(axis=None):
        logger.warning(
            "The Finance Database has no stock %s with an %s, so nothing to compare it on.",
            symbol,
            " and a ".join(required),
            extra=logger_model.QUALIFIES_ANSWER,
        )
        return pd.DataFrame()

    own = stock.iloc[0]
    conditions, parameters = _get_conditions(
        "stocks",
        {column: own[column] for column in required},
        None,
        False,
        False,
        cache,
    )
    order = _get_order(list(stock.columns), primary_first=True)
    similar = finance_database_model.run_query(
        "stocks",
        f"SELECT * FROM instruments WHERE {conditions} ORDER BY {order}",
        parameters,
        cache,
    )

    known = _get_company_keys(stock)[0]
    companies = []
    for position, keys in enumerate(_get_company_keys(similar)):
        if len(keys) > 1 and not keys & known:
            companies.append(position)
        known |= keys
    similar = similar.iloc[companies]

    sizes = {size: rank for rank, size in enumerate(MARKET_CAP_SIZES)}
    ranking = pd.DataFrame(
        {
            # A company without a size comes after all others, also when the stock has none.
            "distance": (
                similar["market_cap"].map(sizes) - sizes.get(own["market_cap"], 0)
            )
            .abs()
            .fillna(len(sizes)),
            "abroad": similar["country"] != own["country"],
        }
    ).sort_values(["distance", "abroad"], kind="stable")

    return _format_instruments(
        similar.loc[ranking.index, ["symbol", *LIST_COLUMNS["stocks"]]].head(limit)
    )


def get_commodity_list(category: str | None = None) -> pd.DataFrame:
    """
    List the commodity futures with a daily price history on Yahoo Finance.

    Args:
        category (str | None): The category to keep. Defaults to None, which keeps all.

    Returns:
        pd.DataFrame: The Name, Category, Currency and Exchange by symbol. A Currency of USX means
        that prices are in US cents.

    Raises:
        InvalidArgumentError: If there is no such category.
    """
    commodities = pd.DataFrame(
        COMMODITIES, columns=["Symbol", "Name", "Category", "Currency", "Exchange"]
    ).set_index("Symbol")
    if category is None:
        return commodities

    selected = commodities["Category"].str.lower() == category.strip().lower()
    if not selected.any():
        options = ", ".join(map(repr, commodities["Category"].unique()))
        raise InvalidArgumentError(
            f"category must be one of {options}, not {category!r}."
        )

    return commodities[selected]
