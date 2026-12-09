"""Cache Module"""

__docformat__ = "google"

import contextlib
import functools
import os
import platform
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

from financetoolkit.cache import (
    coverage_model,
    frame_model,
    policy_model,
    serialization_model,
)
from financetoolkit.cache.sqlite_model import SCHEMA_VERSION, SQLiteBackend
from financetoolkit.utilities import logger_model, sources_model

logger = logger_model.get_logger()

DATABASE_FILE_NAME = "financetoolkit_cache.db"

# Compacted into merged intervals past this many rows, to bound table growth.
COVERAGE_COMPACTION_THRESHOLD = 16

# Point-in-time entries are kept at least this long after they were written, also past their
# time-to-live, since an expired entry still answers when its source cannot be reached.
STALE_ENTRY_RETENTION_SECONDS = 90 * policy_model.DAY

# How often the entries nobody asks for any more are removed.
EVICTION_INTERVAL_SECONDS = policy_model.DAY

_CACHE_REGISTRY: dict[str, "Cache"] = {}
_REGISTRY_LOCK = Lock()

# Published once per process: OECD/FRED/ECB/Fed reach the cache via free functions.
_ACTIVE_CACHE: "Cache | None" = None


def set_active_cache(cache: "Cache | None") -> None:
    """
    Publish the cache that free functions across the toolkit should use.

    The active cache is the one cache that functions outside a controller read from and write
    to. A disabled cache never replaces an enabled one: controllers are constructed freely and
    often, including inside a long running server that set up caching once at startup, and one
    of them opting out must not silently switch caching off for everything else in the process.
    Withdrawing the active cache is a separate, deliberate step.

    Args:
        cache (Cache | None): The cache to make active. None, or a disabled cache,
            leaves any previously published cache in place.
    """
    global _ACTIVE_CACHE  # noqa: PLW0603

    if cache is None or not cache.enabled:
        return

    _ACTIVE_CACHE = cache


def clear_active_cache() -> None:
    """
    Withdraw the published cache so free functions stop caching.

    Withdrawing the active cache stops the functions outside a controller from caching. It is
    separate from publishing a cache so that withdrawing is always deliberate.
    """
    global _ACTIVE_CACHE  # noqa: PLW0603
    _ACTIVE_CACHE = None


def get_active_cache() -> "Cache | None":
    """
    Return the cache published by the most recently initialized controller.

    The active cache is the cache the most recently initialized controller published, which the
    functions outside a controller use. A disabled cache is never returned.

    Returns:
        Cache | None: The active cache, or None when caching is disabled or when no
            controller has published one yet.
    """
    if _ACTIVE_CACHE is not None and _ACTIVE_CACHE.enabled:
        return _ACTIVE_CACHE

    return None


def get_default_cache_location() -> Path:
    """
    Return the platform-specific path of the shared cache database.

    The shared cache database lives in the same user configuration directory the MCP server
    already uses for its global .env file, so a Toolkit run and a running MCP server warm the
    same cache instead of each maintaining their own copy:

    * Windows: `%APPDATA%\\financetoolkit\\financetoolkit_cache.db`
    * macOS / Linux: `$XDG_CONFIG_HOME/financetoolkit/financetoolkit_cache.db`
      (falling back to ~/.config/financetoolkit/ when the variable is unset)

    The `FINANCE_TOOLKIT_CACHE_DB` environment variable overrides the location.

    Returns:
        Path: Absolute path to the cache database file.
    """
    override = os.environ.get("FINANCE_TOOLKIT_CACHE_DB")

    if override:
        return Path(override).expanduser().absolute()

    if platform.system() == "Windows":
        base = Path(
            os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        )
    else:
        xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg_config_home) if xdg_config_home else Path.home() / ".config"

    return (base / "financetoolkit" / DATABASE_FILE_NAME).absolute()


def resolve_cache_location(location: str | Path | None) -> Path:
    """
    Turn a user supplied cache location into a database file path.

    A cache location can be given in three ways: as None for the shared default, as a directory,
    in which the database is placed (what a folder name for `use_cached_data` means), or as a
    direct path to a .db file.

    Args:
        location (str | Path | None): The requested location.

    Returns:
        Path: Absolute path to the cache database file.
    """
    if location is None:
        return get_default_cache_location()

    # Absolute, so a relative folder keeps pointing at the same database after a change of
    # working directory and caches opened from different directories are told apart.
    path = Path(location).expanduser().absolute()

    if path.suffix in (".db", ".sqlite", ".sqlite3"):
        return path

    return path / DATABASE_FILE_NAME


@dataclass
class CachePlan:
    """
    The result of asking the cache what still has to be fetched.

    Attributes:
        key (str): The dataset key the plan was computed for.
        cached (dict[str, pd.DataFrame | pd.Series]): Per entity, the data already
            held by the cache, restricted to the requested window.
        missing (dict[str, list[coverage_model.Interval]]): Per entity, the date
            ranges that still have to be requested from the source. An entity
            absent from this mapping is fully cached.
    """

    key: str
    cached: dict[str, pd.DataFrame | pd.Series] = field(default_factory=dict)
    missing: dict[str, list[coverage_model.Interval]] = field(default_factory=dict)

    @property
    def entities_to_fetch(self) -> list[str]:
        """
        Return the entities that still need at least one call to the external source.

        An entity, such as a ticker or a country, needs a call when part of the requested range
        is not cached or has expired.

        Returns:
            list[str]: Entity identifiers with outstanding gaps.
        """
        return [entity for entity, gaps in self.missing.items() if gaps]

    def cached_frame(self, entity: str) -> pd.DataFrame | None:
        """
        Return the cached data for an entity narrowed to a DataFrame, for the datasets that
        only ever store frames; None when nothing is cached for it.

        A dataset that only ever stores frames holds a DataFrame per entity. A cached Series
        instead means that the code paths writing and reading the dataset disagree on its shape.

        Args:
            entity (str): The entity (ticker, series id, country) to look up.

        Returns:
            pd.DataFrame | None: The cached frame, or None when absent.

        Raises:
            TypeError: If the cached entry is a Series, which means the dataset is
                written by one code path and read by another that disagree on shape.
        """
        cached = self.cached.get(entity)

        if cached is not None and not isinstance(cached, pd.DataFrame):
            raise TypeError(
                f"The cached entry for {entity!r} is a {type(cached).__name__}, but a "
                "DataFrame was expected."
            )

        return cached

    @property
    def fully_cached(self) -> bool:
        """
        Return whether the request can be served entirely from the cache.

        A request is fully cached when no entity has a gap or an expired range left to fetch.

        Returns:
            bool: True when no entity has an outstanding gap.
        """
        return not self.entities_to_fetch

    def get_fetch_span(self, entity: str) -> coverage_model.Interval | None:
        """
        Return a single interval covering every gap for an entity.

        The fetch span is the hull of the gaps that are still missing for an entity. Most
        financial APIs accept one date range per request, so fetching the hull of the
        outstanding gaps in one call is cheaper than issuing a separate request per gap. Any
        already cached data inside that hull is simply overwritten by the fresher response when
        it is merged back in.

        Args:
            entity (str): The entity to compute the span for.

        Returns:
            coverage_model.Interval | None: The covering interval, or None when
                the entity is fully cached.
        """
        gaps = self.missing.get(entity, [])

        if not gaps:
            return None

        return (min(start for start, _ in gaps), max(end for _, end in gaps))


class Cache:
    """
    Incremental, per entity cache for data retrieved from external sources.

    Every dataset is identified by its source, its name and the parameters that
    change the shape of the response. Within a dataset, data is stored per entity
    (a ticker, a country, a series identifier) together with the date ranges that
    have actually been requested. Widening a date range, adding a ticker or
    changing an unrelated parameter therefore reuses everything already stored
    instead of triggering a full refetch.

    The cache only ever holds data obtained from an external source. Anything the
    toolkit computes itself is derived from that data on demand and is never
    written here.
    """

    def __init__(
        self,
        location: str | Path | None = None,
        enabled: bool = True,
        excluded_sources: frozenset[str] | set[str] | None = None,
    ):
        """
        Initialize the cache against a database location.

        Args:
            location (str | Path | None): Directory or database file to use. None
                selects the shared, platform-specific default location.
            enabled (bool): When False every read misses and every write is a
                no-op, so callers do not need to branch on whether caching is on.
            excluded_sources (frozenset[str] | set[str] | None): Sources that are
                never read from or written to the cache, e.g. FinancialModelingPrep
                on a hosted MCP server, where its data belongs to each subscriber
                rather than to every user of the server. Defaults to None.
        """
        self._excluded_sources: frozenset[str] = frozenset(excluded_sources or ())
        self._enabled = enabled
        self._location = resolve_cache_location(location)
        self._backend = None

        if enabled:
            try:
                self._backend = SQLiteBackend(self._location)
            except Exception as error:
                # A cache is an optimization, so a database that cannot be opened just disables it.
                self._enabled = False

                logger.warning(
                    "Could not open the cache at %s (%s). Continuing without caching. "
                    "Remove or relocate the file to restore it.",
                    self._location,
                    error,
                )

        self._warn_on_schema_mismatch()
        self._remove_stale_entries()

    def _remove_stale_entries(self) -> None:
        """
        Remove the point-in-time entries of every source that have not been refreshed for
        longer than their time-to-live and the retention for unreachable sources, at most
        once a day. The MCP server's responses are left to the server, which evicts them
        on its own time-to-live.
        """
        try:
            # A database of another schema version is left exactly as it is.
            if (
                self._backend is None
                or self._backend.get_schema_version() != SCHEMA_VERSION
            ):
                return

            evicted = self._backend.remove_stale_blobs(
                lambda source, dataset: max(
                    policy_model.get_policy(source, dataset).ttl_seconds,
                    STALE_ENTRY_RETENTION_SECONDS,
                ),
                EVICTION_INTERVAL_SECONDS,
                excluded_sources=frozenset({policy_model.MCP}),
            )
        except Exception as error:
            # Eviction is housekeeping, so a failure here is not surfaced.
            logger.debug("Could not evict stale cache entries: %s", error)
            return

        if evicted:
            logger.debug("Removed %s stale cache entries.", evicted)

    def _warn_on_schema_mismatch(self) -> None:
        """
        Report a cache written by a different schema version without touching it.

        Structural changes must never silently discard a cache: a user may have
        spent a long time and a large part of an API quota filling it. The
        mismatch is therefore only reported, and clearing stays an explicit act.
        """
        if self._backend is None:
            return

        stored_version = self._backend.get_schema_version()

        if stored_version is not None and stored_version != SCHEMA_VERSION:
            logger.warning(
                "The cache at %s was written by schema version %s while this version "
                "of the Finance Toolkit expects %s. Nothing has been removed. If you "
                "run into unexpected results, clear it with "
                "Toolkit.clear_cache(confirm=True).",
                self._location,
                stored_version,
                SCHEMA_VERSION,
            )

    @property
    def enabled(self) -> bool:
        """
        Return whether this cache actually reads from and writes to storage.

        A disabled cache passes every request through to the source and stores nothing.

        Returns:
            bool: True when caching is active.
        """
        return self._enabled

    @property
    def location(self) -> Path:
        """
        Return the database file this cache is backed by.

        Every cache is a single SQLite database file, shared by every part of the toolkit that
        uses the same location.

        Returns:
            Path: Absolute path to the cache database.
        """
        return self._location

    def serves(self, source: str) -> bool:
        """
        Return whether data from a source is read from and written to this cache.

        A cache can be limited to some sources, so that data of the others is always fetched
        afresh.

        Args:
            source (str): The external data source.

        Returns:
            bool: False when the cache is disabled or the source is excluded.
        """
        return (
            self._enabled
            and self._backend is not None
            and source not in self._excluded_sources
        )

    def create_key(
        self, source: str, dataset: str, parameters: dict[str, Any] | None = None
    ) -> str:
        """
        Build the key identifying a dataset variant.

        A dataset variant is a dataset of a source with one combination of the parameters that
        change the returned data, so that each variant is cached on its own. Entities and date
        ranges are not part of the key.

        Args:
            source (str): The external data source, e.g. "fmp".
            dataset (str): The dataset within that source, e.g. "historical".
            parameters (dict[str, Any] | None): Parameters that change the returned
                data. Entities and date ranges must not be included here. Defaults to None, no parameters.

        Returns:
            str: The dataset key.
        """
        return serialization_model.create_cache_key(source, dataset, parameters or {})

    def plan(
        self,
        source: str,
        dataset: str,
        entities: list[str] | str,
        start: str | date | None = None,
        end: str | date | None = None,
        parameters: dict[str, Any] | None = None,
        date_axis: int = 0,
        reference_date: date | None = None,
    ) -> CachePlan:
        """
        Work out what is already cached and what still has to be fetched.

        A cache plan splits a request into what is cached and what has to be requested. Two
        things make a range worth requesting. It was never fetched at all, or it was fetched so
        long ago that the dataset's time-to-live has lapsed. The first always has to be
        requested; the second is narrowed to the dataset's revision window, the days before
        today a source still revises, so a daily rerun asks for the volatile tail rather than the
        whole history and a closed range that ends before the window is not asked for again. A
        rerun inside the time-to-live makes no request at all.

        Args:
            source (str): The external data source.
            dataset (str): The dataset within that source.
            entities (list[str] | str): The entities being requested.
            start (str | date | None): Inclusive start of the requested range. Defaults to None, an open start.
            end (str | date | None): Inclusive end of the requested range. Defaults to None, an open end.
            parameters (dict[str, Any] | None): Parameters that change the data. Defaults to None, no parameters.
            date_axis (int): 0 when the index holds the dates, 1 when the columns do. Defaults to 0.
            reference_date (date | None): The date the revision window is measured
                back from, and the end of a requested range without an end or ending after it.
                Defaults to None, which uses today; mainly useful for testing.

        Returns:
            CachePlan: The cached data per entity and the gaps still to be fetched.
        """
        entity_list = [entities] if isinstance(entities, str) else list(entities)
        key = self.create_key(source, dataset, parameters)
        plan = CachePlan(key=key)

        reference = reference_date or date.today()  # noqa: DTZ011
        requested_start = (
            coverage_model.normalize_date(start) if start else date(1900, 1, 1)
        )
        requested_end = coverage_model.normalize_date(end) if end else reference
        # Nothing after today has been published yet, so a range that runs into the future is
        # covered up to today and its revision window ends today, as an open range's does.
        if requested_start <= reference < requested_end:
            requested_end = reference

        if not self.serves(source):
            plan.missing = {
                entity: [(requested_start, requested_end)] for entity in entity_list
            }

            return plan

        policy = policy_model.get_policy(source, dataset)
        minimum_fetched_at = time.time() - policy.ttl_seconds
        request = (requested_start, requested_end)

        # Sources revise the days before today, so the revision window runs back from today:
        # a closed range that ends before it holds no volatile days and stays fresh, while an
        # open range refetches its tail. A window that starts after the requested end
        # overlaps no gap. A revision window of 0 means the source takes no sub-range, so
        # the stale range is refetched whole.
        revision_tail = (
            (
                max(requested_start, reference - timedelta(policy.revision_days)),
                requested_end,
            )
            if policy.revision_days > 0
            else request
        )

        for entity in entity_list:
            try:
                # One snapshot, so the coverage always describes the payload beside it.
                ever_covered, fresh_covered, payload = self._backend.read_entity_state(
                    key, entity, minimum_fetched_at
                )
            except Exception as error:
                # A read that fails mid-session is a cache miss, not a failed call.
                logger.debug(
                    "Could not read cached %s.%s for %s: %s",
                    source,
                    dataset,
                    entity,
                    error,
                )
                plan.missing[entity] = [request]

                continue

            gaps = coverage_model.subtract_intervals(request, ever_covered)

            for stale_gap in coverage_model.subtract_intervals(request, fresh_covered):
                overlap = coverage_model.intersect_intervals(stale_gap, revision_tail)

                if overlap is not None:
                    gaps.append(overlap)

            gaps = coverage_model.merge_intervals(gaps)

            if gaps:
                plan.missing[entity] = gaps

            if payload is not None:
                try:
                    stored = frame_model.tidy_date_axis(
                        serialization_model.decode_dataframe(payload), date_axis
                    )
                    plan.cached[entity] = frame_model.slice_frame(
                        stored, start, end, date_axis
                    )
                except Exception as error:
                    # An unreadable payload (one in another format, such as a pickle, is never read) is a miss: ask the source for the lot.  # noqa: E501
                    logger.debug(
                        "Could not decode cached %s.%s for %s: %s",
                        source,
                        dataset,
                        entity,
                        error,
                    )
                    plan.missing[entity] = [request]

                    # Removed with its coverage, so the rows fetched now are not recorded as merged with ranges that are no longer held.  # noqa: E501
                    with contextlib.suppress(Exception):
                        self._backend.delete_entity(key, entity)

        if plan.cached:
            sources_model.record_source(source)

        return plan

    def store(
        self,
        source: str,
        dataset: str,
        entity: str,
        data: pd.DataFrame | pd.Series,
        start: str | date | None = None,
        end: str | date | None = None,
        parameters: dict[str, Any] | None = None,
        date_axis: int = 0,
    ) -> None:
        """
        Merge a freshly fetched frame into the cache and record its coverage.

        Storing a frame merges it with what is cached and records which range was answered. The
        requested range rather than the returned range is recorded, so that a window in which the
        source genuinely has no observations (before a listing, after a delisting, or a reporting
        gap) is remembered as answered and is not requested over and over again.

        Args:
            source (str): The external data source.
            dataset (str): The dataset within that source.
            entity (str): The entity the data belongs to.
            data (pd.DataFrame | pd.Series): The freshly fetched data.
            start (str | date | None): Inclusive start of the range that was requested. Defaults to None, an open start.
            end (str | date | None): Inclusive end of the range that was requested. Defaults to None, an open end.
            parameters (dict[str, Any] | None): Parameters that change the data. Defaults to None, no parameters.
            date_axis (int): 0 when the index holds the dates, 1 when the columns do. Defaults to 0.
        """
        if not self.serves(source):
            return

        key = self.create_key(source, dataset, parameters)
        bounds = frame_model.get_date_bounds(data, date_axis)

        coverage_start = (
            coverage_model.normalize_date(start)
            if start
            else (bounds[0] if bounds else None)
        )
        # A request that runs into the future holds what was published up to today; claiming the
        # future as well would never ask for those days once they have passed.
        coverage_end = (
            min(coverage_model.normalize_date(end), date.today())  # noqa: DTZ011
            if end
            else (bounds[1] if bounds else None)
        )

        coverage: coverage_model.Interval | None = None

        if coverage_start is not None and coverage_end is not None:
            # Sources over-fetch (prices by a year either side); claim what is genuinely held.
            if bounds is not None:
                coverage_start = min(coverage_start, bounds[0])
                coverage_end = max(coverage_end, bounds[1])

            # A bar of a session that has not closed is a snapshot: the day stays uncovered, so the next call asks for it again.  # noqa: E501
            if policy_model.get_policy(source, dataset).settles_at_close:
                coverage_end = min(coverage_end, policy_model.get_last_closed_session())

            if coverage_start <= coverage_end:
                coverage = (coverage_start, coverage_end)

        try:
            # The payload and the range it covers are only true together, so they are written in a single transaction that another writer has to wait for.  # noqa: E501
            self._backend.store_series_and_coverage(
                key,
                entity,
                functools.partial(
                    frame_model.merge_payload,
                    data=data,
                    date_axis=date_axis,
                    coverage=coverage,
                    source=source,
                    dataset=dataset,
                    entity=entity,
                ),
                coverage=coverage,
                source=source,
                dataset=dataset,
                compaction_threshold=COVERAGE_COMPACTION_THRESHOLD,
            )
        except Exception as error:
            # A cache write must never break the call that produced the data.
            logger.debug(
                "Could not cache %s.%s for %s: %s", source, dataset, entity, error
            )

    def get(
        self,
        source: str,
        dataset: str,
        entity: str,
        parameters: dict[str, Any] | None = None,
        ttl: int | None = None,
    ) -> Any | None:
        """
        Read a cached value that has no date dimension.

        Values without a date dimension are point-in-time data such as company profiles, quotes
        and ratings, and the small pieces of metadata a fetch produces as a side effect. There is
        nothing to append to, so only the time-to-live applies.

        Args:
            source (str): The external data source.
            dataset (str): The dataset within that source.
            entity (str): The entity to read.
            parameters (dict[str, Any] | None): Parameters that change the data. Defaults to None, no parameters.
            ttl (int | None): Overrides the dataset's registered time-to-live for
                this read. Used where the lifetime is configured by the caller
                rather than by the nature of the data, such as the MCP server's
                configurable response cache. Defaults to None (use the policy).

        Returns:
            Any | None: The cached value, or None when absent or expired.
        """
        if not self.serves(source):
            return None

        key = self.create_key(source, dataset, parameters)

        try:
            record = self._backend.read_blob(key, entity)

            if record is None:
                return None

            payload, updated_at = record
            effective_ttl = (
                ttl
                if ttl is not None
                else policy_model.get_policy(source, dataset).ttl_seconds
            )

            if time.time() - updated_at > effective_ttl:
                return None

            value = serialization_model.decode_object(payload)
            # A cached MCP answer names the sources it was computed from itself.
            if source != policy_model.MCP:
                sources_model.record_source(source)

            return value
        except Exception as error:
            # Any read failure is reported as a miss, so the caller falls back to the source.
            logger.debug(
                "Could not read cached %s.%s for %s: %s", source, dataset, entity, error
            )

            return None

    def set(
        self,
        source: str,
        dataset: str,
        entity: str,
        data: Any,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        """
        Write a cached value that has no date dimension.

        Values without a date dimension, such as company profiles, quotes and ratings, are
        replaced as a whole rather than merged by date.

        Args:
            source (str): The external data source.
            dataset (str): The dataset within that source.
            entity (str): The entity the data belongs to.
            data (Any): The value to store: a DataFrame, Series or Index, a scalar, or a
                list, tuple or dictionary of these (see serialization_model.encode_object).
            parameters (dict[str, Any] | None): Parameters that change the data. Defaults to None, no parameters.
        """
        if not self.serves(source):
            return

        key = self.create_key(source, dataset, parameters)

        try:
            self._backend.write_blob(
                key,
                entity,
                serialization_model.encode_object(data),
                source=source,
                dataset=dataset,
            )
        except Exception as error:
            logger.debug(
                "Could not cache %s.%s for %s: %s", source, dataset, entity, error
            )

    def invalidate(
        self,
        source: str,
        dataset: str,
        entity: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> int:
        """
        Drop cached data for a dataset, optionally for a single entity.

        Invalidating a dataset makes the next request fetch it again from the source.

        Args:
            source (str): The external data source.
            dataset (str): The dataset within that source.
            entity (str | None): The entity to drop, or None for the whole dataset. Defaults to None.
            parameters (dict[str, Any] | None): Parameters that change the data. Defaults to None, no parameters.

        Returns:
            int: The number of stored payloads removed.
        """
        if not self.serves(source):
            return 0

        return self._backend.delete_entity(
            self.create_key(source, dataset, parameters), entity
        )

    def remove(
        self,
        source: str | None = None,
        dataset: str | None = None,
        entity: str | None = None,
    ) -> int:
        """
        Remove cached data by source, dataset and entity.

        Removal narrows by source, dataset and entity: every argument left as None widens the
        scope, so calling this with no arguments at all removes everything. Nothing here is ever
        triggered automatically; removal is always something the caller asked for.

        Args:
            source (str | None): Only remove entries from this source, e.g. "oecd". Defaults to None, every source.
            dataset (str | None): Only remove entries from this dataset, e.g. "historical".
                Defaults to None, every dataset.
            entity (str | None): Only remove entries for this entity, e.g. "AAPL". Defaults to None, every entity.

        Returns:
            int: The number of stored payloads removed.
        """
        if not self._enabled or self._backend is None:
            return 0

        return self._backend.delete_scope(source=source, dataset=dataset, entity=entity)

    def clear(self) -> int:
        """
        Remove every entry from the cache.

        Clearing the cache empties the database, so every next request is fetched from its
        source.

        Returns:
            int: The number of rows removed across all tables.
        """
        if not self._enabled or self._backend is None:
            return 0

        return self._backend.clear_all()

    def get_contents(self) -> list[dict]:
        """
        List what the cache holds, grouped by source and dataset.

        The contents of the cache are listed per source and dataset, which shows what a run can
        serve without calling a source.

        Returns:
            list[dict]: One entry per source and dataset combination.
        """
        if not self._enabled or self._backend is None:
            return []

        try:
            return self._backend.get_contents()
        except Exception as error:
            logger.warning("Could not read the cache contents: %s", error)

            return []

    def remove_expired_entries(
        self, ttl: int, source: str | None = None, dataset: str | None = None
    ) -> int:
        """
        Delete entries older than a given age, regardless of their dataset policy.

        Expired entries take up space without being served. Removing them by age frees that
        space whatever time-to-live their dataset has.

        Args:
            ttl (int): Maximum age in seconds.
            source (str | None): Only evict entries from this source. None evicts
                across every source, which is rarely what a caller that owns just
                one part of a shared cache wants. Defaults to None.
            dataset (str | None): Only evict entries from this dataset. Defaults to None, every dataset.

        Returns:
            int: The number of rows removed.
        """
        if not self._enabled or self._backend is None:
            return 0

        try:
            return self._backend.remove_expired_entries(
                ttl, source=source, dataset=dataset
            )
        except Exception as error:
            # Eviction is housekeeping on a timer, so a failure here is not surfaced.
            logger.debug("Could not evict expired cache entries: %s", error)

            return 0

    def get_statistics(self) -> dict[str, Any]:
        """
        Summarize the contents of the cache.

        The statistics of the cache are its row counts, the size of the database in bytes and the
        location of the database file: how much the cache holds at a glance.

        Returns:
            dict[str, Any]: Row counts, database size in bytes and the location of
                the database file.
        """
        if not self._enabled or self._backend is None:
            return {"enabled": False, "location": str(self._location)}

        # The backend only reports row counts; the flags added here widen the value type.
        statistics: dict[str, Any] = dict(self._backend.get_statistics())
        statistics["enabled"] = True
        statistics["location"] = str(self._location)

        return statistics


def get_cache(
    location: str | Path | None = None,
    enabled: bool = True,
    excluded_sources: frozenset[str] | set[str] | None = None,
) -> Cache:
    """
    Return the shared cache instance for a location.

    Cache instances are reused per resolved database path, so that every part of the toolkit,
    and a co-located MCP server, talk to the same cache rather than each opening their own.

    Args:
        location (str | Path | None): Directory or database file to use. None
            selects the shared default location.
        enabled (bool): When False a disabled cache is returned, which misses on
            every read and ignores every write. Defaults to True.
        excluded_sources (frozenset[str] | set[str] | None): Sources this cache never
            reads or writes, see Cache. Defaults to None.

    Returns:
        Cache: The cache instance for this location.
    """
    if not enabled:
        return Cache(location=location, enabled=False)

    excluded = frozenset(excluded_sources or ())
    resolved = str(resolve_cache_location(location))
    # One instance per location and per set of excluded sources.
    registry_key = f"{resolved}|{','.join(sorted(excluded))}"

    with _REGISTRY_LOCK:
        cache = _CACHE_REGISTRY.get(registry_key)
    if cache is not None:
        return cache

    # Opened outside the lock: opening evicts stale entries once a day, which can wait for another process's write lock, and that would hold up every other caller meanwhile. When two threads open the same location at once, the first instance registered is kept.  # noqa: E501
    cache = Cache(location=location, enabled=True, excluded_sources=excluded)
    with _REGISTRY_LOCK:
        return _CACHE_REGISTRY.setdefault(registry_key, cache)


def reset_cache_registry() -> None:
    """
    Forget every cached instance, forcing the next call to reopen the database.

    The registry holds one cache instance per database path. Clearing it is mainly useful in
    tests, where each test points the cache at its own temporary database file.
    """
    with _REGISTRY_LOCK:
        _CACHE_REGISTRY.clear()


# Data retrieved from an external source is cached by default. Setting this variable to
# 0 (or false, no, off) turns that default off for every Toolkit, Economics, Fixed Income,
# Discovery and Portfolio instance that does not pass use_cached_data itself, which suits
# environments where nothing should be written, such as a continuous integration job. The
# MCP server reads the same variable to decide whether it caches.
CACHE_ENVIRONMENT_VARIABLE = "FINANCE_TOOLKIT_CACHE_ENABLED"


def is_cached_by_default() -> bool:
    """
    Return whether external data is cached when `use_cached_data` is not given.

    By default external data is cached, unless the `FINANCE_TOOLKIT_CACHE_ENABLED` environment
    variable turns the default off.

    Returns:
        bool: False when FINANCE_TOOLKIT_CACHE_ENABLED is 0, false, no or off, otherwise True.
    """
    return os.environ.get(CACHE_ENVIRONMENT_VARIABLE, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def parse_use_cached_data(
    use_cached_data: bool | str | None = None,
) -> tuple[bool, str | None]:
    """
    Interpret the `use_cached_data` argument of the Toolkit and the other modules.

    The `use_cached_data` argument chooses whether and where data is cached. None, the default,
    caches in the shared location unless `FINANCE_TOOLKIT_CACHE_ENABLED` turns the default off,
    True and False switch caching on or off and a string caches in that directory or database
    file.

    Args:
        use_cached_data (bool | str | None): The value passed to the Toolkit.

    Returns:
        tuple[bool, str | None]: Whether caching is enabled, and the location to
            use (None for the shared default).
    """
    if isinstance(use_cached_data, str):
        return True, use_cached_data

    if use_cached_data is None:
        return is_cached_by_default(), None

    return bool(use_cached_data), None


def resolve_cache(
    use_cached_data: "bool | str | Cache | None" = None, cache: "Cache | None" = None
) -> "Cache":
    """
    Return the cache a module uses: the one passed to it, or the one `use_cached_data` selects.

    A module either receives a cache to use as is or selects one from its `use_cached_data`
    argument; a cache passed in takes precedence.

    Args:
        use_cached_data (bool | str | Cache | None): See parse_use_cached_data. A Cache
            is used as is, such as the MCP server's, which may exclude sources.
        cache (Cache | None): A cache to use as is, which takes precedence.

    Returns:
        Cache: The cache, disabled when caching is switched off.
    """
    if cache is not None:
        return cache

    if isinstance(use_cached_data, Cache):
        return use_cached_data

    enabled, location = parse_use_cached_data(use_cached_data)

    return get_cache(location=location, enabled=enabled)


def format_timestamp(timestamp: float) -> str:
    """
    Render a Unix timestamp as a readable local time.

    A Unix timestamp counts the seconds since 1 January 1970. Written as a local date and time
    (YYYY-MM-DD HH:MM:SS), it can be read at a glance.

    Args:
        timestamp (float): The Unix timestamp to format.

    Returns:
        str: The timestamp formatted as "YYYY-MM-DD HH:MM:SS".
    """
    return datetime.fromtimestamp(timestamp).strftime(  # noqa: DTZ006
        "%Y-%m-%d %H:%M:%S"
    )
