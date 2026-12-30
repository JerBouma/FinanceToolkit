"""Analytics Module

A small usage counter for a hosted MCP server: how often each tool is called and by
roughly how many different people, with the totals published at ``/stats``.

It is off unless ``FT_MCP_ANALYTICS=1`` is set, so a local installation never writes a
statistics file or exposes a ``/stats`` page. Nothing here depends on the Finance
Toolkit itself, so another MCP server (such as the Finance Database's) can use it with
its own name.

People are told apart by their API key, which is never stored: a user is the HMAC of
the key under the server's secret, so an identifier cannot be derived from a key by
anyone who lacks that secret. The counts live in one process; several worker processes
would each keep their own and overwrite each other's file.
"""

__docformat__ = "google"

import atexit
import functools
import hashlib
import hmac
import inspect
import json
import os
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
from anyio.lowlevel import RunVar
from mcp.server.fastmcp.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse

from financetoolkit.mcp_server.analytics import stats_page_model
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()

ENABLED_ENVIRONMENT_VARIABLE = "FT_MCP_ANALYTICS"
LOCATION_ENVIRONMENT_VARIABLE = "FT_MCP_STATS_FILE"
SERVER_NAME_ENVIRONMENT_VARIABLE = "FT_MCP_SERVER_NAME"

ANONYMOUS = "anonymous"
# The app of a call made without a sign-in that names one (an API key in a header).
OTHER_CLIENT = "Other"
SAVE_EVERY_CALLS = 5
DAILY_SERIES_DAYS = 30
TOP_TOOLS = 15

# The most tool calls that run at the same time; the others wait their turn. A data
# collection can take hundreds of megabytes, and the hosted server has 1.5 GB.
MAXIMUM_TOOL_THREADS = 6
# A call that waits for an instance another call is using gives up its work slot meanwhile
# (see hold_lock), so the worker threads get a wider cap than the work slots. That way calls
# queued on one Toolkit can't take every slot and hold up the other users.
MAXIMUM_WAITING_THREADS = 4 * MAXIMUM_TOOL_THREADS
_WORK_SLOTS = threading.BoundedSemaphore(MAXIMUM_TOOL_THREADS)
# Whether the current worker thread holds a work slot.
_SLOT = threading.local()
# One limiter per event loop (a limiter belongs to the loop it was first used in).
_TOOL_LIMITER: RunVar[anyio.CapacityLimiter] = RunVar("financetoolkit_tool_limiter")

# The limits of a hosted server, see limit_calls; a local server has none.
_call_timeout: float | None = None
_calls_per_user: int | None = None
_identify_user: Callable[[], str] = str
# The calls of each user (a hash of their API key) that have not finished, including
# those answered with a timeout whose work is still running in its thread.
_running_calls: dict[str, int] = {}
_running_calls_lock = threading.Lock()

# How a call ended, per indicator: "data" (an answer with data), "cut" (one cut to the size
# limit), "empty" (no data for the request), "invalid" (refused before calculating) and
# "error" (the tool raised, or an unexpected exception became its answer).
OUTCOMES = ("data", "cut", "empty", "invalid", "error")
# The key of a name that is no indicator of the tool: what was typed is never stored.
UNKNOWN_INDICATOR = "(unknown)"
# The outcomes the tool reports while it runs, as (tool, indicator, outcome): a list per
# call, set by counted. The worker thread of run_in_thread runs in a copy of the context,
# which holds the same list, so its appends are seen.
_CALL_OUTCOMES: ContextVar[list[tuple[str | None, str | None, str]] | None] = (
    ContextVar("financetoolkit_call_outcomes", default=None)
)


def record_outcome(
    outcome: str, tool: str | None = None, indicator: str | None = None
) -> None:
    """
    Report how a call (or one indicator of it) ended, for the usage statistics of a call
    that counted wraps; outside one it does nothing.

    Args:
        outcome (str): One of OUTCOMES.
        tool (str | None): The tool that answered, when another than the one called (an
            indicator of another tool is answered by that tool). Defaults to None.
        indicator (str | None): The indicator, only ever a name the tool knows (else
            UNKNOWN_INDICATOR); None for an outcome of the call as a whole. Defaults to None.
    """
    try:
        outcomes = _CALL_OUTCOMES.get()
        if outcomes is not None and outcome in OUTCOMES:
            outcomes.append((tool, indicator, outcome))
    except Exception as error:  # noqa: BLE001
        logger.debug("Could not note how the call of %s ended: %s", tool, error)


def is_enabled() -> bool:
    """
    Whether usage analytics are switched on, which they are only explicitly.

    Returns:
        bool: True when FT_MCP_ANALYTICS is 1, true, yes or on.
    """
    return os.environ.get(ENABLED_ENVIRONMENT_VARIABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _today() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d")


class UsageAnalytics:
    """
    Counts the tool calls of an MCP server and keeps the counts in a JSON file.

    Every method catches its own errors: counting must never break a tool call.
    """

    def __init__(
        self,
        server_name: str,
        location: str | Path,
        secret: bytes,
        resolve_api_key: Callable[[], str] = lambda: "",
        resolve_client: Callable[[], str] = lambda: "",
    ):
        """
        Initialize the counter. The stored counts are read with ``load``.

        Args:
            server_name (str): The name shown on the ``/stats`` page.
            location (str | Path): The JSON file the counts are kept in.
            secret (bytes): The secret the API keys are hashed with.
            resolve_api_key (Callable[[], str]): Returns the API key of the request
                being handled, empty without one.
            resolve_client (Callable[[], str]): Returns the app the request comes from
                (Claude, ChatGPT, ...), empty when it is not known.
        """
        self.server_name = server_name
        self._resolve_api_key = resolve_api_key
        self._resolve_client = resolve_client
        self.location = Path(location)
        self._secret = secret
        self._lock = threading.Lock()
        self._started = time.time()
        self._unsaved_calls = 0

        self.total_calls = 0
        self.failed_calls = 0
        self.calls_per_tool: dict[str, int] = {}
        self.failures_per_tool: dict[str, int] = {}
        self.seconds_per_tool: dict[str, float] = {}
        self.calls_per_day: dict[str, int] = {}
        self.calls_per_user: dict[str, int] = {}
        self.first_seen: dict[str, str] = {}
        # The calls per app, counted from the day in calls_per_client_since.
        self.calls_per_client: dict[str, int] = {}
        self.calls_per_client_since: str | None = None
        # "<tool>:<indicator>" (or "<tool>" for a call as a whole) to the count per outcome.
        self.outcomes_per_indicator: dict[str, dict[str, int]] = {}

    # ── Identity ──────────────────────────────────────────────────────────────
    def user_id(self, api_key: str) -> str:
        """
        The anonymous identifier of the person behind an API key.

        Args:
            api_key (str): The key the call was made with, empty without one.

        Returns:
            str: "u_" and 12 characters of the key's HMAC, or "anonymous".
        """
        if not api_key:
            return ANONYMOUS

        digest = hmac.new(self._secret, api_key.encode(), hashlib.sha256).hexdigest()

        return f"u_{digest[:12]}"

    def _adopt_unkeyed_identifier(self, api_key: str, user: str) -> None:
        """
        Moves the counts of a user stored under the unkeyed SHA-256 identifier of the key
        to the keyed one, so nobody counts twice.
        """
        legacy = f"u_{hashlib.sha256(api_key.encode()).hexdigest()[:12]}"

        if legacy == user or legacy not in self.calls_per_user:
            return

        self.calls_per_user[user] = self.calls_per_user.get(
            user, 0
        ) + self.calls_per_user.pop(legacy)
        legacy_first_seen = self.first_seen.pop(legacy, None)

        if legacy_first_seen:
            self.first_seen[user] = min(
                legacy_first_seen, self.first_seen.get(user, legacy_first_seen)
            )

    # ── Counting ──────────────────────────────────────────────────────────────
    def record_call(
        self,
        tool: str,
        api_key: str,
        succeeded: bool = True,
        seconds: float = 0.0,
        calls: int = 1,
        outcomes: list[tuple[str | None, str | None, str]] | None = None,
        client: str = "",
    ) -> None:
        """
        Count a call of a tool, and save every few calls.

        Args:
            tool (str): The tool's name.
            api_key (str): The key the call was made with, empty without one.
            succeeded (bool): Whether the tool returned rather than raised.
            seconds (float): How long the call took.
            calls (int): The calls it counts as: one per indicator of a call that asks for
                several. Defaults to 1.
            outcomes (list[tuple[str | None, str | None, str]] | None): How the call ended
                per indicator, as record_outcome reported it. A call without any ended in
                "data" when it returned and in "error" when it raised; a call that raised
                after some of its indicators were answered counts an "error" on top.
                Defaults to None.
            client (str): The app the call came from, empty when it is not known.
                Defaults to "".
        """
        try:
            ended = list(outcomes or [])
            if not succeeded or not ended:
                ended.append((None, None, "data" if succeeded else "error"))
            user = self.user_id(api_key)
            today = _today()

            with self._lock:
                if api_key:
                    self._adopt_unkeyed_identifier(api_key, user)

                self.total_calls += calls
                self.calls_per_tool[tool] = self.calls_per_tool.get(tool, 0) + calls
                self.seconds_per_tool[tool] = (
                    self.seconds_per_tool.get(tool, 0.0) + seconds
                )
                self.calls_per_day[today] = self.calls_per_day.get(today, 0) + calls
                self.calls_per_user[user] = self.calls_per_user.get(user, 0) + calls
                self.first_seen.setdefault(user, today)
                app = client or OTHER_CLIENT
                self.calls_per_client[app] = self.calls_per_client.get(app, 0) + calls
                if self.calls_per_client_since is None:
                    self.calls_per_client_since = today

                if not succeeded:
                    self.failed_calls += calls
                    self.failures_per_tool[tool] = (
                        self.failures_per_tool.get(tool, 0) + calls
                    )

                for answering_tool, indicator, outcome in ended:
                    name = answering_tool or tool
                    counts = self.outcomes_per_indicator.setdefault(
                        f"{name}:{indicator}" if indicator else name, {}
                    )
                    counts[outcome] = counts.get(outcome, 0) + 1

                self._unsaved_calls += 1
                due = self._unsaved_calls >= SAVE_EVERY_CALLS

            if due:
                self.save()
        except Exception as error:  # noqa: BLE001
            logger.debug("Could not count the call of %s: %s", tool, error)

    def counted(
        self,
        tool: str,
        function: Callable,
        calls: Callable[[dict[str, Any]], int] = lambda arguments: 1,
    ) -> Any:
        """
        Wrap a tool so every call is counted, keeping the signature and annotations
        FastMCP builds the tool's input schema from.

        Args:
            tool (str): The tool's name.
            function (Callable): The tool, synchronous or asynchronous.
            calls (Callable[[dict[str, Any]], int]): The calls a call counts as, from its
                arguments (one per indicator it asks for). Defaults to one.

        Returns:
            Any: The counting tool.
        """

        def count(arguments: dict[str, Any]) -> int:
            try:
                return max(1, int(calls(arguments)))
            except Exception:  # noqa: BLE001
                return 1

        def key() -> str:
            try:
                return self._resolve_api_key() or ""
            except Exception:  # noqa: BLE001
                return ""

        def client() -> str:
            try:
                return self._resolve_client() or ""
            except Exception:  # noqa: BLE001
                return ""

        if inspect.iscoroutinefunction(function):

            @functools.wraps(function)
            async def counting_coroutine(*args, **kwargs):
                started, succeeded = time.perf_counter(), False
                outcomes: list[tuple[str | None, str | None, str]] = []
                token = _CALL_OUTCOMES.set(outcomes)
                try:
                    result = await function(*args, **kwargs)
                    succeeded = True
                    return result
                except ToolError:
                    # A refused call is answered (with the reason, flagged as an error to the
                    # client) and counted by the outcome it recorded, not as a failure.
                    succeeded = True
                    raise
                finally:
                    _CALL_OUTCOMES.reset(token)
                    self.record_call(
                        tool,
                        key(),
                        succeeded,
                        time.perf_counter() - started,
                        count(kwargs),
                        # A copy: the thread of a call answered with a timeout can still
                        # report outcomes, which then belong to no call.
                        list(outcomes),
                        client(),
                    )

            wrapper: Any = counting_coroutine
        else:

            @functools.wraps(function)
            def counting_function(*args, **kwargs):
                started, succeeded = time.perf_counter(), False
                outcomes: list[tuple[str | None, str | None, str]] = []
                token = _CALL_OUTCOMES.set(outcomes)
                try:
                    result = function(*args, **kwargs)
                    succeeded = True
                    return result
                except ToolError:
                    # A refused call is answered (with the reason, flagged as an error to the
                    # client) and counted by the outcome it recorded, not as a failure.
                    succeeded = True
                    raise
                finally:
                    _CALL_OUTCOMES.reset(token)
                    self.record_call(
                        tool,
                        key(),
                        succeeded,
                        time.perf_counter() - started,
                        count(kwargs),
                        list(outcomes),
                        client(),
                    )

            wrapper = counting_function

        return keep_signature(wrapper, function)

    # ── Storage ───────────────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        """
        The counts as stored in the file.

        Returns:
            dict[str, Any]: The counts.
        """
        return {
            "server": self.server_name,
            "total_calls": self.total_calls,
            "failed_calls": self.failed_calls,
            "calls_per_tool": self.calls_per_tool,
            "failures_per_tool": self.failures_per_tool,
            "seconds_per_tool": self.seconds_per_tool,
            "calls_per_day": self.calls_per_day,
            "calls_per_user": self.calls_per_user,
            "first_seen": self.first_seen,
            "outcomes_per_indicator": self.outcomes_per_indicator,
            "calls_per_client": self.calls_per_client,
            "calls_per_client_since": self.calls_per_client_since,
        }

    def load(self) -> None:
        """Read the counts back from the file, if there is one."""
        try:
            if not self.location.exists():
                return

            stored = json.loads(self.location.read_text(encoding="utf-8"))

            def first(*names: str, default: Any) -> Any:
                # A stats file can hold a total under another name ("total"), so each
                # total is read from the first of its names that is present.
                return next((stored[name] for name in names if name in stored), default)

            with self._lock:
                self.total_calls = int(first("total_calls", "total", default=0))
                self.failed_calls = int(first("failed_calls", default=0))
                self.calls_per_tool = dict(
                    first("calls_per_tool", "tools", "tool_calls", default={})
                )
                self.failures_per_tool = dict(first("failures_per_tool", default={}))
                self.seconds_per_tool = dict(first("seconds_per_tool", default={}))
                self.calls_per_day = dict(
                    first("calls_per_day", "days", "daily", default={})
                )
                self.calls_per_user = dict(
                    first("calls_per_user", "users", "user_calls", default={})
                )
                self.first_seen = dict(
                    first("first_seen", "users_first_seen", default={})
                )
                self.calls_per_client = {
                    app: int(count)
                    for app, count in dict(
                        first("calls_per_client", default={})
                    ).items()
                }
                self.calls_per_client_since = first(
                    "calls_per_client_since", default=None
                )
                self.outcomes_per_indicator = {
                    name: {outcome: int(count) for outcome, count in counts.items()}
                    for name, counts in dict(
                        first("outcomes_per_indicator", default={})
                    ).items()
                }
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Could not read the usage statistics at %s: %s", self.location, error
            )

    def save(self) -> None:
        """Write the counts to the file, through a temporary file so it is never torn."""
        try:
            with self._lock:
                content = json.dumps(self.to_dict(), indent=1, sort_keys=True)
                self._unsaved_calls = 0

            self.location.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.location.with_suffix(".tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(self.location)
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Could not save the usage statistics at %s: %s", self.location, error
            )

    # ── Publishing ────────────────────────────────────────────────────────────
    def summary(self) -> dict[str, Any]:
        """
        The totals published at ``/stats``, without any per-user figures.

        Returns:
            dict[str, Any]: The totals.
        """
        with self._lock:
            today = datetime.now(tz=UTC).date()
            days = [
                (today - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in range(DAILY_SERIES_DAYS - 1, -1, -1)
            ]
            identified_users = [
                user for user in self.calls_per_user if user != ANONYMOUS
            ]
            identified_calls = sum(
                self.calls_per_user[user] for user in identified_users
            )
            top_tools = sorted(
                self.calls_per_tool.items(), key=lambda item: item[1], reverse=True
            )[:TOP_TOOLS]

            # The full history, one entry per day since the first call: the calls, the
            # users seen for the first time and the users so far. Totals only.
            new_per_day: dict[str, int] = {}
            for user, day in self.first_seen.items():
                if user != ANONYMOUS:
                    new_per_day[day] = new_per_day.get(day, 0) + 1
            known_days = list(self.calls_per_day) + list(new_per_day)
            start = (
                datetime.strptime(min(known_days), "%Y-%m-%d").date()
                if known_days
                else today
            )
            history, users_so_far = [], 0
            for offset in range((today - start).days + 1):
                day = (start + timedelta(days=offset)).strftime("%Y-%m-%d")
                users_so_far += new_per_day.get(day, 0)
                history.append(
                    {
                        "date": day,
                        "calls": self.calls_per_day.get(day, 0),
                        "new_users": new_per_day.get(day, 0),
                        "users": users_so_far,
                    }
                )
            counts = sorted(self.calls_per_user[user] for user in identified_users)
            median_calls = (
                (counts[(len(counts) - 1) // 2] + counts[len(counts) // 2]) / 2
                if counts
                else 0
            )
            total_seconds = sum(self.seconds_per_tool.values())
            # Totals per outcome only: which indicators fail stays in the file.
            outcome_totals = {
                outcome: sum(
                    counts.get(outcome, 0)
                    for counts in self.outcomes_per_indicator.values()
                )
                for outcome in OUTCOMES
            }

            return {
                "server": self.server_name,
                "total_calls": self.total_calls,
                "unique_users": len(identified_users),
                "anonymous_calls": self.calls_per_user.get(ANONYMOUS, 0),
                "average_calls_per_user": (
                    round(identified_calls / len(identified_users), 1)
                    if identified_users
                    else 0
                ),
                "success_rate": (
                    round(1 - self.failed_calls / self.total_calls, 4)
                    if self.total_calls
                    else None
                ),
                "calls_today": self.calls_per_day.get(days[-1], 0),
                "calls_last_7_days": sum(
                    self.calls_per_day.get(day, 0) for day in days[-7:]
                ),
                "daily_calls": [
                    {"date": day, "calls": self.calls_per_day.get(day, 0)}
                    for day in days
                ],
                "top_tools": [
                    {
                        "tool": tool,
                        "calls": calls,
                        "average_seconds": round(
                            self.seconds_per_tool.get(tool, 0.0) / calls, 2
                        ),
                    }
                    for tool, calls in top_tools
                ],
                "uptime_seconds": int(time.time() - self._started),
                "since": history[0]["date"] if history else None,
                "new_users_last_7_days": sum(
                    new_per_day.get(day, 0) for day in days[-7:]
                ),
                "median_calls_per_user": median_calls,
                "average_seconds": (
                    round(total_seconds / self.total_calls, 2)
                    if self.total_calls
                    else None
                ),
                "history": history,
                "outcomes": outcome_totals,
                "calls_per_client": [
                    {"client": app, "calls": calls}
                    for app, calls in sorted(
                        self.calls_per_client.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                ],
                "calls_per_client_since": self.calls_per_client_since,
            }

    def register_route(self, mcp: Any, path: str = "/stats") -> None:
        """
        Publish the totals at a public route of the server.

        Args:
            mcp (Any): The FastMCP server.
            path (str): The route. Defaults to "/stats".
        """
        if not hasattr(mcp, "custom_route"):
            return

        @mcp.custom_route(path, methods=["GET"])
        async def stats(request: Request) -> JSONResponse | HTMLResponse:
            # A browser gets a dashboard of the same totals; everything else the JSON.
            accept = request.headers.get("accept", "")
            if "text/html" in accept and "application/json" not in accept:
                return HTMLResponse(stats_page_model.render(self.summary()))
            return JSONResponse(self.summary())


def keep_signature(wrapper: Any, function: Callable) -> Any:
    """
    Give a wrapper the signature and annotations of the function it wraps, which FastMCP
    builds the tool's input schema from.

    Args:
        wrapper (Any): The wrapper, made with functools.wraps.
        function (Callable): The wrapped tool.

    Returns:
        Any: The wrapper.
    """
    # The annotations are resolved here, against the tool's own module: FastMCP would
    # otherwise look string annotations up in the wrapper's module and fail.
    signature = inspect.signature(function, eval_str=True)
    wrapper.__signature__ = signature
    wrapper.__annotations__ = {
        name: parameter.annotation
        for name, parameter in signature.parameters.items()
        if parameter.annotation is not inspect.Parameter.empty
    }

    if signature.return_annotation is not inspect.Signature.empty:
        wrapper.__annotations__["return"] = signature.return_annotation

    # The wrapper is described by __signature__, so FastMCP must not unwrap it.
    del wrapper.__wrapped__

    return wrapper


def limit_calls(
    timeout_seconds: float | None,
    calls_per_user: int | None,
    identify_user: Callable[[], str],
) -> None:
    """
    Limit the calls of a hosted server, which shares its work slots among everyone: a
    call is answered with a timeout after timeout_seconds, and a user has at most
    calls_per_user calls running at a time. A thread cannot be stopped, so the work of a
    call that timed out runs on, and counts for its user until it ends; a call that had
    not started yet is dropped.

    Args:
        timeout_seconds (float | None): The time a call may take, None for no limit.
        calls_per_user (int | None): The calls a user may have running, None for no limit.
        identify_user (Callable[[], str]): Returns the API key of the request being
            handled, which tells the users apart.
    """
    global _call_timeout, _calls_per_user, _identify_user  # noqa: PLW0603

    _call_timeout = timeout_seconds or None
    _calls_per_user = calls_per_user or None
    _identify_user = identify_user


def _finish_call(call: dict[str, Any]) -> None:
    """Count a call as finished for its user, once (its thread and the caller both may)."""
    with _running_calls_lock:
        if not call["counted"]:
            return
        call["counted"] = False
        _running_calls[call["user"]] -= 1
        if not _running_calls[call["user"]]:
            del _running_calls[call["user"]]


def run_in_thread(function: Callable) -> Any:
    """
    Turn a synchronous tool into one that runs in a worker thread.

    FastMCP calls a synchronous tool on the event loop itself, so one slow data collection
    would hold up every other request (other users, /health, the OAuth pages) until it
    finishes. The worker thread starts with a copy of the request's context, so the API key
    and the notes collected for the answer stay with the call. At most
    MAXIMUM_TOOL_THREADS calls run at once (each holds a work slot), so a burst of heavy
    calls queues instead of running the server out of memory.
    On a hosted server, limit_calls adds a time limit per call and a limit on the calls
    each user has running.

    Args:
        function (Callable): The synchronous tool.

    Returns:
        Any: An asynchronous tool with the same signature.
    """

    def work(call: dict[str, Any], *args, **kwargs):
        call["started"] = True
        try:
            with _WORK_SLOTS:
                # A call answered with a timeout while it waited for a slot is not run.
                if call["abandoned"]:
                    return None
                _SLOT.held = True
                try:
                    return function(*args, **kwargs)
                finally:
                    _SLOT.held = False
        finally:
            _finish_call(call)

    @functools.wraps(function)
    async def threaded(*args, **kwargs):
        try:
            limiter = _TOOL_LIMITER.get()
        except LookupError:
            limiter = anyio.CapacityLimiter(MAXIMUM_WAITING_THREADS)
            _TOOL_LIMITER.set(limiter)

        call = {
            "user": hashlib.sha256(_identify_user().encode()).hexdigest(),
            "counted": bool(_calls_per_user),
            "started": False,
            "abandoned": False,
        }
        if _calls_per_user:
            with _running_calls_lock:
                if _running_calls.get(call["user"], 0) >= _calls_per_user:
                    record_outcome("invalid")
                    raise ToolError(
                        f"You have {_calls_per_user} calls running on this server, the most "
                        "it runs at a time for one user. Please wait for them to finish "
                        "before making another call."
                    )
                _running_calls[call["user"]] = _running_calls.get(call["user"], 0) + 1

        try:
            with anyio.fail_after(_call_timeout):
                return await anyio.to_thread.run_sync(
                    functools.partial(work, call, *args, **kwargs),
                    limiter=limiter,
                    abandon_on_cancel=True,
                )
        except TimeoutError:
            record_outcome("error")
            raise ToolError(
                f"The call took longer than the {_call_timeout:g} seconds this server allows "
                "and was stopped. Please narrow it: fewer tickers or countries, a shorter "
                "date range, or smaller simulation or window sizes."
            )
        finally:
            # A call given up (a timeout, a client that went away) leaves its thread to
            # finish the work it started, which then counts it as finished; one that never
            # started is counted as finished here.
            call["abandoned"] = True
            if not call["started"]:
                _finish_call(call)

    return keep_signature(threaded, function)


@contextmanager
def hold_lock(lock: threading.RLock) -> Generator[None]:
    """
    Hold a lock, giving up the thread's work slot while waiting for it.

    A slot is only held by a call that runs, never by one waiting for a lock, so the calls
    queued on one busy instance leave the slots to everyone else. This can't deadlock: a
    slot holder never waits for a lock, so it always finishes and frees its slot for the
    call that took the lock and waits for a slot again.

    Args:
        lock (threading.RLock): The lock to hold.
    """
    if not lock.acquire(blocking=False):
        if getattr(_SLOT, "held", False):
            _WORK_SLOTS.release()
            _SLOT.held = False
            try:
                lock.acquire()
            finally:
                _WORK_SLOTS.acquire()
                _SLOT.held = True
        else:
            lock.acquire()
    try:
        yield
    finally:
        lock.release()


def create_from_environment(
    default_server_name: str,
    default_location: Path,
    secret: bytes,
    resolve_api_key: Callable[[], str],
    resolve_client: Callable[[], str] = lambda: "",
) -> UsageAnalytics | None:
    """
    Set up the counter when FT_MCP_ANALYTICS is on: read the stored counts back and
    save them once more when the server stops.

    Args:
        default_server_name (str): The server name, unless FT_MCP_SERVER_NAME is set.
        default_location (Path): The statistics file, unless FT_MCP_STATS_FILE is set.
        secret (bytes): The secret the API keys are hashed with.
        resolve_api_key (Callable[[], str]): Returns the API key of the request being
            handled, empty without one.
        resolve_client (Callable[[], str]): Returns the app the request comes from, empty
            when it is not known. Defaults to one that knows none.

    Returns:
        UsageAnalytics | None: The counter, or None when analytics are off.
    """
    if not is_enabled():
        return None

    analytics = UsageAnalytics(
        server_name=os.environ.get(SERVER_NAME_ENVIRONMENT_VARIABLE)
        or default_server_name,
        location=os.environ.get(LOCATION_ENVIRONMENT_VARIABLE) or default_location,
        secret=secret,
        resolve_api_key=resolve_api_key,
        resolve_client=resolve_client,
    )
    analytics.load()
    atexit.register(analytics.save)
    logger.info(
        "Usage analytics are on and kept at %s (%d calls so far).",
        analytics.location,
        analytics.total_calls,
    )

    return analytics
