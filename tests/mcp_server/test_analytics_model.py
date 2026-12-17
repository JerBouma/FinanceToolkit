"""Usage Analytics Tests"""

import asyncio
import hashlib
import json

import pytest
from mcp.server.fastmcp import FastMCP
from starlette.testclient import TestClient

from financetoolkit.mcp_server.analytics import analytics_model


def make_analytics(tmp_path, key="KEY") -> analytics_model.UsageAnalytics:
    return analytics_model.UsageAnalytics(
        server_name="Test Server",
        location=tmp_path / "mcp_stats.json",
        secret=b"secret",
        resolve_api_key=lambda: key,
    )


def get_ratio(ticker: str, period: str = "yearly", rounding: int | None = 4) -> str:
    """Return a ratio."""
    return f"{ticker} {period} {rounding}"


def test_analytics_are_off_unless_switched_on(tmp_path, monkeypatch):
    monkeypatch.delenv(analytics_model.ENABLED_ENVIRONMENT_VARIABLE, raising=False)

    assert (
        analytics_model.create_from_environment(
            "Test Server", tmp_path / "mcp_stats.json", b"secret", lambda: ""
        )
        is None
    )
    assert not (tmp_path / "mcp_stats.json").exists()


def test_a_counted_tool_keeps_its_input_schema(tmp_path):
    mcp = FastMCP("test")
    analytics = make_analytics(tmp_path)

    mcp.add_tool(get_ratio, name="plain")
    mcp.add_tool(analytics.counted("counted", get_ratio), name="counted")
    tools = {tool.name: tool for tool in asyncio.run(mcp.list_tools())}

    assert tools["counted"].inputSchema == tools["plain"].inputSchema
    assert tools["counted"].description == tools["plain"].description


def test_calls_are_counted_per_tool_day_and_user(tmp_path):
    analytics = make_analytics(tmp_path)
    tool = analytics.counted("ratios", get_ratio)

    def failing_tool(ticker: str) -> str:
        raise ValueError(ticker)

    tool("AAPL")
    tool("MSFT")
    with pytest.raises(ValueError, match="AAPL"):
        analytics.counted("failing", failing_tool)("AAPL")

    assert analytics.total_calls == 3  # noqa: PLR2004
    assert analytics.calls_per_tool == {"ratios": 2, "failing": 1}
    assert analytics.failures_per_tool == {"failing": 1}
    # The key itself is never stored, only its HMAC under the server's secret.
    assert list(analytics.calls_per_user) == [analytics.user_id("KEY")]
    assert "KEY" not in json.dumps(analytics.to_dict())
    assert analytics.user_id("KEY") != f"u_{hashlib.sha256(b'KEY').hexdigest()[:12]}"


def test_an_async_tool_is_counted(tmp_path):
    analytics = make_analytics(tmp_path, key="")

    async def get_quote(ticker: str) -> str:
        return ticker

    assert asyncio.run(analytics.counted("quote", get_quote)("AAPL")) == "AAPL"
    assert analytics.calls_per_user == {"anonymous": 1}


def test_counts_survive_a_restart(tmp_path):
    analytics = make_analytics(tmp_path)
    tool = analytics.counted("ratios", get_ratio)

    for _ in range(analytics_model.SAVE_EVERY_CALLS):
        tool("AAPL")

    restarted = make_analytics(tmp_path)
    restarted.load()

    assert restarted.total_calls == analytics_model.SAVE_EVERY_CALLS
    assert restarted.calls_per_tool == {"ratios": analytics_model.SAVE_EVERY_CALLS}


def test_users_counted_with_an_unkeyed_hash_are_not_counted_twice(tmp_path):
    legacy = f"u_{hashlib.sha256(b'KEY').hexdigest()[:12]}"
    (tmp_path / "mcp_stats.json").write_text(
        json.dumps(
            {
                "total_calls": 7,
                "calls_per_user": {legacy: 7},
                "first_seen": {legacy: "2026-10-01"},
            }
        )
    )
    analytics = make_analytics(tmp_path)
    analytics.load()

    analytics.counted("ratios", get_ratio)("AAPL")

    assert analytics.calls_per_user == {analytics.user_id("KEY"): 8}
    assert analytics.first_seen == {analytics.user_id("KEY"): "2026-10-01"}


def test_the_stats_page_shows_totals_only(tmp_path):
    mcp = FastMCP("test")
    analytics = make_analytics(tmp_path)
    analytics.counted("ratios", get_ratio)("AAPL")
    analytics.register_route(mcp)

    stats = TestClient(mcp.streamable_http_app()).get("/stats").json()

    assert stats["total_calls"] == 1
    assert stats["unique_users"] == 1
    assert stats["top_tools"][0]["tool"] == "ratios"
    assert len(stats["daily_calls"]) == analytics_model.DAILY_SERIES_DAYS
    assert "calls_per_user" not in stats


def test_a_browser_gets_a_dashboard_of_the_same_totals(tmp_path):
    mcp = FastMCP("test")
    analytics = make_analytics(tmp_path)
    analytics.counted("ratios", get_ratio)("AAPL")
    analytics.register_route(mcp)
    client = TestClient(mcp.streamable_http_app())

    page = client.get(
        "/stats", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
    )
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "Calls per tool" in page.text and "ratios" in page.text

    # Programs keep getting the JSON, now with the full daily history.
    stats = client.get("/stats", headers={"Accept": "application/json"}).json()
    assert stats["history"][-1]["calls"] == 1
    assert stats["history"][-1]["users"] == 1
    assert stats["new_users_last_7_days"] == 1
    assert stats["median_calls_per_user"] == 1


def test_the_dashboard_renders_without_any_calls(tmp_path):
    from financetoolkit.mcp_server.analytics import stats_page_model  # noqa: PLC0415

    page = stats_page_model.render(make_analytics(tmp_path).summary())

    assert "No calls yet." in page


def test_a_threaded_tool_runs_off_the_event_loop_and_keeps_its_signature():
    import inspect
    import threading

    from financetoolkit.mcp_server import mcp_controller
    from financetoolkit.mcp_server.analytics.analytics_model import run_in_thread

    def tool(query: str, limit: int = 5) -> str:
        return (
            f"{query}:{limit}:{threading.current_thread() is threading.main_thread()}"
        )

    threaded = run_in_thread(tool)

    assert inspect.iscoroutinefunction(threaded)
    assert list(inspect.signature(threaded).parameters) == ["query", "limit"]
    assert asyncio.run(threaded("debt", limit=2)) == "debt:2:False"
    assert all(
        tool.is_async
        for tool in mcp_controller.mcp._tool_manager.list_tools()
        if tool.name in ("valuation", "search_metrics")
    )


def test_threaded_tools_run_a_limited_number_at_a_time():
    import threading
    import time

    import anyio

    from financetoolkit.mcp_server.analytics.analytics_model import (
        MAXIMUM_TOOL_THREADS,
        run_in_thread,
    )

    running, peak, lock = [0], [0], threading.Lock()

    def tool() -> None:
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1

    threaded = run_in_thread(tool)

    async def burst():
        async with anyio.create_task_group() as group:
            for _ in range(MAXIMUM_TOOL_THREADS * 3):
                group.start_soon(threaded)

    anyio.run(burst)
    assert peak[0] == MAXIMUM_TOOL_THREADS


def test_calls_waiting_for_a_busy_instance_leave_the_work_slots_to_others():
    import threading
    import time

    import anyio

    from financetoolkit.mcp_server.analytics.analytics_model import (
        MAXIMUM_TOOL_THREADS,
        hold_lock,
        run_in_thread,
    )

    instance_lock = threading.RLock()
    release = threading.Event()
    other_done = threading.Event()

    def busy_instance() -> None:
        # Every call on the same instance queues on its lock; the first holds it until the
        # other user's call has finished.
        with hold_lock(instance_lock):
            release.wait(5)

    def other_user() -> None:
        other_done.set()
        release.set()

    async def burst():
        async with anyio.create_task_group() as group:
            for _ in range(MAXIMUM_TOOL_THREADS * 2):
                group.start_soon(run_in_thread(busy_instance))
            await anyio.sleep(0.2)
            started = time.monotonic()
            await run_in_thread(other_user)()
            assert time.monotonic() - started < 2  # noqa: PLR2004

    anyio.run(burst)
    assert other_done.is_set()


def test_a_reentrant_hold_does_not_give_up_the_slot():
    import threading

    from financetoolkit.mcp_server.analytics.analytics_model import hold_lock

    lock = threading.RLock()
    with hold_lock(lock), hold_lock(lock):
        assert lock._is_owned()  # noqa: SLF001
    assert not lock._is_owned()  # noqa: SLF001


def test_calls_are_counted_per_app(tmp_path):
    mcp = FastMCP("test")
    apps = iter(["Claude", "Claude", "ChatGPT", ""])
    analytics = analytics_model.UsageAnalytics(
        server_name="Test Server",
        location=tmp_path / "mcp_stats.json",
        secret=b"secret",
        resolve_api_key=lambda: "KEY",
        resolve_client=lambda: next(apps),
    )
    tool = analytics.counted("ratios", get_ratio)
    for _ in range(4):
        tool("AAPL")
    analytics.register_route(mcp)

    # A call without an app it can be told from counts as "Other".
    assert analytics.calls_per_client == {"Claude": 2, "ChatGPT": 1, "Other": 1}

    analytics.save()
    restarted = make_analytics(tmp_path)
    restarted.load()
    assert restarted.calls_per_client == analytics.calls_per_client

    client = TestClient(mcp.streamable_http_app())
    stats = client.get("/stats").json()
    assert stats["calls_per_client"][0] == {"client": "Claude", "calls": 2}
    assert stats["calls_per_client_since"] == analytics.calls_per_client_since
    page = client.get("/stats", headers={"accept": "text/html"}).text
    assert "Calls per app" in page
    assert "ChatGPT" in page


def test_the_day_labels_need_no_platform_specific_format():
    import inspect  # noqa: PLC0415

    from financetoolkit.mcp_server.analytics import stats_page_model  # noqa: PLC0415

    # strftime has no code for a day without a leading zero that Windows takes.
    assert stats_page_model._month_day("2026-12-05") == "5 Dec"
    assert "%-" not in inspect.getsource(stats_page_model)
