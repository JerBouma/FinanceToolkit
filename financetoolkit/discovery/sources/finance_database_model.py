"""Finance Database Source Model"""

__docformat__ = "google"

import bz2
import csv
import io
import os
import re
import sqlite3
import tempfile
import threading
import time
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import closing, suppress
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from financetoolkit.cache import cache_controller, policy_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.requests_model import get_request
from financetoolkit.utilities.sources_model import record_source, without_sources

logger = logger_model.get_logger()

FINANCE_DATABASE_URL = "https://raw.githubusercontent.com/JerBouma/FinanceDatabase/main/compression/{file}.bz2"

# The file of every asset class.
ASSET_CLASSES = {
    "stocks": "equities",
    "etfs": "etfs",
    "indices": "indices",
    "currencies": "currencies",
    "cryptocurrencies": "cryptos",
}

# The files with the primary listing of every instrument and the number of exchanges it is on.
LISTINGS = {"stocks": "equities_listings", "etfs": "etfs_listings"}

# The name in lowercase words without accents or punctuation, which a search is matched on.
SEARCH_NAME = "search_name"

_LOCKS = {
    file: threading.Lock() for file in [*ASSET_CLASSES.values(), *LISTINGS.values()]
}

# Raised when what is stored changes (such as how SEARCH_NAME is written), so that a database an
# earlier release made is built again.
_FORMAT = 1

# Until when a file that could not be retrieved is not asked for again, and why it could not.
_FAILURES: dict[Path, tuple[float, str]] = {}

# Set once a background thread keeps the databases current, see `keep_databases_ready`.
_KEPT_READY = threading.Event()

_SESSION_LOCK = threading.Lock()


# Letters that are no combination of a letter and an accent, so Unicode does not take them apart.
_LETTERS = str.maketrans(
    {
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "ı": "i",
        "æ": "ae",
        "œ": "oe",
        "ß": "ss",
        "þ": "th",
    }
)


def normalize_text(text: str | None) -> str:
    """
    Write a text in lowercase words separated by single spaces, without accents or
    punctuation, so that "L'Oréal S.A." and "loreal sa" are the same name.

    Args:
        text (str | None): The text.

    Returns:
        str: The words, an empty string without a text.
    """
    if not text:
        return ""
    text = text.lower()
    if not text.isascii():
        text = text.translate(_LETTERS)
        text = "".join(
            character
            for character in unicodedata.normalize("NFKD", text)
            if not unicodedata.combining(character)
        )

    return " ".join(re.sub(r"[\W_]", " ", re.sub(r"['’.]", "", text)).split())


@lru_cache(maxsize=1)
def _get_session_directory() -> tempfile.TemporaryDirectory:
    """
    The folder that keeps the databases for this session when nothing is cached, as downloading
    20 MB for every question would make them unusable. It is removed when Python stops.
    """
    return tempfile.TemporaryDirectory(
        prefix="financetoolkit_", ignore_cleanup_errors=True
    )


def _get_location(file: str, cache: cache_controller.Cache | None) -> Path:
    """
    The local database of a file: next to the cache, or in a folder of this session when nothing
    is cached.
    """
    directory = cache.location.parent if cache is not None and cache.enabled else None
    if directory is None:
        # Two threads that ask for it at the same time get the same folder.
        with _SESSION_LOCK:
            directory = Path(_get_session_directory().name)

    return directory / f"finance_database_{file}.db"


def _read_instruments(
    rows: Iterable[list[str]], columns: list[str]
) -> Iterator[list[str | None]]:
    """
    The rows of a file with their search name, without the blank lines. A row that does not fit
    the header means the file was cut short or changed shape, so the file is refused as a whole
    and the earlier copy stays in use.

    Args:
        rows (Iterable[list[str]]): The rows below the header.
        columns (list[str]): The header.

    Yields:
        list[str | None]: The values of an instrument, None where the file has none.

    Raises:
        ValueError: When a row has more or fewer values than the header.
    """
    # A file without names, such as that of the listings, has nothing to search on.
    name = columns.index("name") if "name" in columns else None

    for row in rows:
        if not row:
            continue
        if len(row) != len(columns):
            raise ValueError(
                f"The Finance Database file has a row with {len(row)} values where its "
                f"header has {len(columns)}."
            )
        yield [value or None for value in row] + [
            None if name is None else normalize_text(row[name])
        ]


def _build_database(content: bytes, etag: str, location: Path) -> None:
    """
    Write a compressed CSV file to a local database, read and written row by row so that the
    memory it takes does not grow with the file. It replaces the previous database at once,
    so another process never reads half of it.

    Args:
        content (bytes): The bz2-compressed CSV file, the symbol in its first column.
        etag (str): The version of the file, as the server names it.
        location (Path): The database to write.
    """
    location.parent.mkdir(parents=True, exist_ok=True)
    # A process stopped halfway leaves its unfinished database behind.
    for unfinished in location.parent.glob(f"{location.name}.*.tmp"):
        with suppress(OSError):
            if time.time() - unfinished.stat().st_mtime > 3600:  # noqa: PLR2004
                unfinished.unlink()
    handle, temporary = tempfile.mkstemp(
        dir=location.parent, prefix=f"{location.name}.", suffix=".tmp"
    )
    os.close(handle)

    try:
        with (
            closing(sqlite3.connect(temporary)) as connection,
            io.TextIOWrapper(
                bz2.open(io.BytesIO(content)), encoding="utf-8", newline=""
            ) as file,
        ):
            rows = csv.reader(file)
            # A blank line holds no instrument, wherever it stands in the file.
            columns = next((row for row in rows if row), [""])
            if columns[0] != "symbol":
                raise ValueError(
                    "The Finance Database file does not start with symbols."
                )

            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute(f"PRAGMA user_version = {_FORMAT}")
            names = ", ".join(f'"{column}"' for column in [*columns, SEARCH_NAME])
            connection.execute(f"CREATE TABLE instruments ({names})")
            connection.executemany(
                f"INSERT INTO instruments VALUES ({', '.join('?' * (len(columns) + 1))})",  # noqa: S608
                _read_instruments(rows, columns),
            )
            connection.execute("CREATE INDEX symbols ON instruments (symbol)")
            connection.execute("CREATE TABLE version (etag)")
            connection.execute("INSERT INTO version VALUES (?)", (etag,))
            connection.commit()
        os.replace(temporary, location)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _read_version(location: Path) -> str | None:
    """The version a local database holds, None when there is none that can be used."""
    if not location.exists():
        return None
    try:
        with closing(sqlite3.connect(location)) as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] != _FORMAT:
                return None
            return connection.execute("SELECT etag FROM version").fetchone()[0]
    except (sqlite3.Error, TypeError):
        return None


def get_database(
    file: str,
    cache: cache_controller.Cache | None = None,
    maximum_age: int | None = None,
) -> Path:
    """
    The local database with a file of the Finance Database, downloaded on first use. Once a day
    the source is asked whether the file changed, and only a changed file is downloaded again.
    While that happens, the other threads keep using the earlier copy, as every request does when
    the databases are refreshed in the background.

    Args:
        file (str): The file, one of `ASSET_CLASSES` or `LISTINGS`.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None, which
            keeps it for this session only, as a disabled cache does.
        maximum_age (int | None): The seconds after which the source is asked again. Defaults to
            None, which is a day.

    Returns:
        Path: The SQLite database, whose table "instruments" has the columns of the file.

    Raises:
        ValueError: If the file cannot be retrieved and there is no local copy.
    """
    location = _get_location(file, cache)
    if maximum_age is None:
        if _KEPT_READY.is_set() and _read_version(location) is not None:
            return location
        policy = policy_model.get_policy(policy_model.FINANCE_DATABASE, "instruments")
        maximum_age = policy.ttl_seconds

    if _is_recent(location, maximum_age):
        return location
    # Without a copy to use in the meantime, a thread waits for the one that downloads it.
    if not _LOCKS[file].acquire(blocking=_read_version(location) is None):
        return location
    try:
        if not _is_recent(location, maximum_age):
            _update_database(file, location, maximum_age)
    finally:
        _LOCKS[file].release()

    return location


def _is_recent(location: Path, maximum_age: int) -> bool:
    """Whether there is a usable local database that was checked within the maximum age."""
    return (
        _read_version(location) is not None
        and time.time() - location.stat().st_mtime < maximum_age
    )


def _update_database(file: str, location: Path, maximum_age: int) -> None:
    """
    Download a file when it changed since the local database was made.

    Raises:
        ValueError: If the file cannot be retrieved and there is no local copy.
    """
    version = _read_version(location)
    if version is None:
        # The threads that waited for a download that failed do not each try it again.
        retry_at, reason = _FAILURES.get(location, (0, ""))
        if time.time() < retry_at:
            raise ValueError(reason)
        if file in ASSET_CLASSES.values():
            logger.info(
                "Retrieving the %s of the Finance Database, which are kept locally from then on.%s",
                file,
                " This can take up to half a minute." if file == "equities" else "",
            )
    try:
        # The source is recorded by name with every query instead of by its host.
        with without_sources():
            response = get_request(
                FINANCE_DATABASE_URL.format(file=file),
                extra_headers={"If-None-Match": version} if version else None,
            )
        if response.status_code != requests.codes.not_modified:
            _build_database(
                response.content, response.headers.get("ETag") or "", location
            )
    except (
        requests.RequestException,
        sqlite3.Error,
        OSError,
        EOFError,
        ValueError,
    ) as error:
        # Read again, as another process may have made the database in the meantime.
        if _read_version(location) is None:
            reason = (
                f"The {file} of the Finance Database could not be retrieved: {error}"
            )
            _FAILURES[location] = (time.time() + _get_retry_time(file, error), reason)
            raise ValueError(reason) from error
        logger.warning(
            "The %s of the Finance Database could not be updated, so the earlier copy is used: %s",
            file.replace("_", " "),
            error,
        )
        # Old enough to be asked for again after an hour.
        checked = time.time() - maximum_age + 3600
        os.utime(location, (checked, checked))
        return
    # The time of the file is that of the last check, also when nothing changed.
    os.utime(location)


def _get_retry_time(file: str, error: Exception) -> int:
    """
    The seconds a file without a local copy is not asked for again. The instruments are complete
    without the listings, only not ordered by them, so those can wait: a day when the file does
    not exist and five minutes otherwise, against a minute for the instruments.
    """
    if file not in LISTINGS.values():
        return 60
    response = getattr(error, "response", None)
    is_absent = (
        response is not None and response.status_code == requests.codes.not_found
    )

    return policy_model.DAY if is_absent else 300


def refresh_databases(cache: cache_controller.Cache | None = None) -> bool:
    """
    Download every file that is missing, or that was last checked more than half a day ago.

    Args:
        cache (Cache | None): The cache whose folder keeps the databases. Defaults to None.

    Returns:
        bool: Whether there is a local copy of every asset class.
    """
    complete = True
    for asset_class, file in ASSET_CLASSES.items():
        try:
            get_database(file, cache, maximum_age=policy_model.DAY // 2)
        except ValueError as error:
            logger.warning("%s", error)
            complete = False
        _get_listings(asset_class, cache, maximum_age=policy_model.DAY // 2)

    return complete


def _keep_refreshing(cache: cache_controller.Cache | None) -> None:
    """Refresh the databases for as long as the process runs, see `keep_databases_ready`."""
    while True:
        try:
            complete = refresh_databases(cache)
        except Exception:
            # Whatever goes wrong, the next round tries again instead of ending the thread.
            logger.exception("The Finance Database could not be refreshed.")
            complete = False
        time.sleep(3600 if complete else 300)


def keep_databases_ready(cache: cache_controller.Cache | None = None) -> None:
    """
    Keep a current copy of every file in the background, so that no request has to wait for a
    download once there is a copy. Meant for a process that keeps running, such as the MCP server:
    it checks every hour which files are half a day old, and after five minutes when a file is
    still missing.

    Args:
        cache (Cache | None): The cache whose folder keeps the databases. Defaults to None.
    """
    _KEPT_READY.set()
    threading.Thread(
        target=_keep_refreshing, args=(cache,), name="finance-database", daemon=True
    ).start()


def _get_listings(
    asset_class: str,
    cache: cache_controller.Cache | None,
    maximum_age: int | None = None,
) -> Path | None:
    """The local database with the listings of an asset class, None when it has none."""
    file = LISTINGS.get(asset_class)
    if file is None:
        return None
    if maximum_age is None and _KEPT_READY.is_set():
        # The background thread retrieves them; a request does not wait for what it can do without.
        location = _get_location(file, cache)
        return location if _read_version(location) is not None else None
    try:
        return get_database(file, cache, maximum_age)
    except ValueError as error:
        logger.debug("%s", error)
        return None


def run_query(
    asset_class: str,
    query: str,
    parameters: list | tuple = (),
    cache: cache_controller.Cache | None = None,
) -> pd.DataFrame:
    """
    Run an SQL query on the instruments of an asset class of the Finance Database.

    Args:
        asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
            "cryptocurrencies".
        query (str): The query on the table "instruments", with a question mark for every value.
        parameters (list | tuple): The values. Defaults to none.
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        pd.DataFrame: The rows the query selects.
    """
    location = get_database(ASSET_CLASSES[asset_class], cache)
    listings = _get_listings(asset_class, cache)
    record_source(policy_model.FINANCE_DATABASE)

    with closing(sqlite3.connect(location)) as connection:
        if listings is not None:
            connection.execute("ATTACH DATABASE ? AS ranking", (str(listings),))
            # A temporary view goes before the table of the same name.
            connection.execute(
                "CREATE TEMP VIEW instruments AS SELECT instrument.*, "
                "listing.primary_listing, listing.listings FROM main.instruments AS instrument "
                "LEFT JOIN ranking.instruments AS listing ON listing.symbol = instrument.symbol"
            )
        cursor = connection.execute(query, parameters)
        columns = [column[0] for column in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=columns).fillna(np.nan)


def get_columns(
    asset_class: str, cache: cache_controller.Cache | None = None
) -> list[str]:
    """
    The columns the Finance Database has for an asset class, as named in its file.

    Args:
        asset_class (str): The asset class. Options are: "stocks", "etfs", "indices", "currencies",
            "cryptocurrencies".
        cache (Cache | None): The cache whose folder keeps the database. Defaults to None.

    Returns:
        list[str]: The columns.
    """
    columns = run_query(asset_class, "SELECT * FROM instruments LIMIT 0", cache=cache)

    return [column for column in columns.columns if column != SEARCH_NAME]
