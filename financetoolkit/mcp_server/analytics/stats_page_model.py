"""
The usage dashboard a browser gets at ``/stats``.

Renders the totals of ``Analytics.summary`` as one self-contained HTML page: key figures,
a few generated observations and inline SVG charts of the daily calls, the user growth
and the most used tools. No scripts and nothing loaded from elsewhere, so it works behind
any proxy. It shows the same aggregate figures as the JSON, never anything per user.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

from financetoolkit.mcp_server.auth.auth_model import framed_page

STATS_URL = "https://financetoolkit.jeroenbouma.com/stats"
ACCENT = "#38bdf8"
# Two weeks of history are needed to compare the last week with the one before.
TWO_WEEKS = 14
# The page's own styles on top of the frame every page of the server shares.
PAGE_STYLE = """
main { max-width: 60rem; margin: 0 auto; padding: 2rem 16px 3rem; }
h1 { margin: 0; font-size: 1.8rem; letter-spacing: -0.01em; }
.sub { margin: 6px 0 1.4rem; color: var(--muted); }
.sub code { color: var(--text-2); overflow-wrap: anywhere; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr)); gap: 10px; }
.card, section, .notes { border: 1px solid var(--border); border-radius: 16px; background: var(--card); }
.card { padding: 14px 16px; }
.label { color: var(--muted); font-size: 0.82rem; }
.value { margin-top: 4px; font-size: 1.7rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.notes { margin: 12px 0; padding: 14px 18px; } .notes ul { margin: 0; padding-left: 1.1rem; color: var(--text-2);
    line-height: 1.8; }
section { margin-top: 12px; padding: 18px 20px; } section h2 { margin: 0 0 12px; font-size: 1.05rem; }
.muted { color: var(--muted); font-weight: 400; font-size: 0.85rem; }
.legend { margin: -4px 0 8px; color: var(--muted); font-size: 0.85rem; }
.legend i { display: inline-block; width: 0.8rem; height: 0.8rem; margin: 0 0.35rem 0 0.8rem; border-radius: 0.2rem;
    vertical-align: -0.1rem; }
.legend i:first-child { margin-left: 0; }
.axis { fill: var(--muted); }
.tool { display: grid; grid-template-columns: 10rem 1fr 4.5rem 4rem 4.5rem; gap: 12px; align-items: center;
    padding: 5px 0; font-size: 0.9rem; }
.tool.head { color: var(--muted); font-size: 0.8rem; }
.tool .name { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.84rem;
    color: var(--text-2); }
.bar { height: 8px; border-radius: 999px; background: var(--chip); overflow: hidden; }
.bar i { display: block; height: 100%; border-radius: 999px; background: var(--accent); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.tool b { font-weight: 700; }
svg { width: 100%; height: auto; display: block; }
@media (max-width: 600px) { .tool { grid-template-columns: 7rem 1fr 3.5rem 3.4rem;
    } .tool > :last-child { display: none; } }
"""


def _number(value: float) -> str:
    return f"{value:,.0f}"


def _month_day(day: str) -> str:
    # The day as a number: strftime has no code for a day without a leading zero that
    # works on every platform (Windows refuses the one of Linux and macOS).
    date = datetime.strptime(day, "%Y-%m-%d")
    return f"{date.day} {date:%b}"


def _rolling_mean(values: list[float], window: int = 7) -> list[float]:
    """The trailing mean over `window` days, over fewer at the start."""
    return [
        sum(values[max(0, i - window + 1) : i + 1]) / (i - max(0, i - window + 1) + 1)
        for i in range(len(values))
    ]


def _axis_labels(history: list[dict[str, Any]], width: float, height: float) -> str:
    """About six evenly spread date labels under a chart."""
    count = len(history)
    step = max(1, count // 6)
    labels = []
    for i in range(0, count, step):
        x = (i + 0.5) / count * width
        anchor = "start" if i == 0 else "middle"
        labels.append(
            f'<text x="{x:.1f}" y="{height + 22}" class="axis" font-size="12" '
            f'text-anchor="{anchor}">{_month_day(history[i]["date"])}</text>'
        )
    return "".join(labels)


def _calls_chart(history: list[dict[str, Any]]) -> str:
    """Daily calls as bars with the 7-day average as a line."""
    width, height = 900, 220
    calls = [entry["calls"] for entry in history]
    top = max(calls) * 1.08 if calls and max(calls) else 1
    count = len(calls)
    slot = width / count
    bars = "".join(
        f'<rect x="{i * slot + slot * 0.15:.1f}" y="{height - value / top * height:.1f}" '
        f'width="{slot * 0.7:.1f}" height="{value / top * height:.1f}" rx="1.5" '
        f'fill="rgba(56,189,248,0.45)"><title>{entry["date"]}: {_number(value)} calls</title></rect>'
        for i, (entry, value) in enumerate(zip(history, calls, strict=True))
    )
    average = _rolling_mean(calls)
    points = " ".join(
        f"{(i + 0.5) * slot:.1f},{height - value / top * height:.1f}"
        for i, value in enumerate(average)
    )
    line = (
        f'<polyline points="{points}" fill="none" stroke="#fbbf24" stroke-width="2.5" '
        'stroke-linejoin="round"/>'
    )
    return (
        f'<svg viewBox="0 -10 {width} {height + 40}" role="img" aria-label="Daily calls">'
        f"{bars}{line}{_axis_labels(history, width, height)}</svg>"
    )


def _users_chart(history: list[dict[str, Any]]) -> str:
    """The number of users so far, as an area."""
    width, height = 900, 160
    users = [entry["users"] for entry in history]
    top = max(users) * 1.1 if users and max(users) else 1
    count = len(users)
    points = [
        (
            (i + 0.5) / count * width,
            height - value / top * height,
        )
        for i, value in enumerate(users)
    ]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area = (
        f"{points[0][0]:.1f},{height} {path} {points[-1][0]:.1f},{height}"
        if points
        else ""
    )
    return (
        f'<svg viewBox="0 -10 {width} {height + 40}" role="img" aria-label="Users over time">'
        '<defs><linearGradient id="u" x1="0" x2="0" y1="0" y2="1">'
        f'<stop offset="0" stop-color="{ACCENT}" stop-opacity="0.35"/>'
        f'<stop offset="1" stop-color="{ACCENT}" stop-opacity="0"/></linearGradient></defs>'
        f'<polygon points="{area}" fill="url(#u)"/>'
        f'<polyline points="{path}" fill="none" stroke="{ACCENT}" stroke-width="2.5" stroke-linejoin="round"/>'
        f"{_axis_labels(history, width, height)}</svg>"
    )


def _tools_table(tools: list[dict[str, Any]], total: int) -> str:
    """The most used tools with their share of all calls and their response time."""
    if not tools:
        return '<p class="muted">No calls yet.</p>'
    top = tools[0]["calls"]
    rows = "".join(
        f'<div class="tool"><span class="name">{html.escape(str(tool["tool"]))}</span>'
        f'<span class="bar"><i style="width:{tool["calls"] / top * 100:.1f}%"></i></span>'
        f'<span class="num">{_number(tool["calls"])}</span>'
        f'<span class="num muted">{tool["calls"] / total * 100:.1f}%</span>'
        f'<span class="num muted">{tool["average_seconds"]:.2f}s</span></div>'
        for tool in tools
    )
    head = (
        '<div class="tool head"><span>Tool</span><span></span><span class="num">Calls</span>'
        '<span class="num">Share</span><span class="num">Avg. time</span></div>'
    )
    return head + rows


def _clients_table(clients: list[dict[str, Any]]) -> str:
    """The calls per app, with their share of the calls counted per app."""
    if not clients:
        return '<p class="muted">No calls yet.</p>'
    top = clients[0]["calls"]
    total = sum(client["calls"] for client in clients) or 1
    return "".join(
        f'<div class="tool"><span class="name">{html.escape(str(client["client"]))}</span>'
        f'<span class="bar"><i style="width:{client["calls"] / top * 100:.1f}%"></i></span>'
        f'<span class="num">{_number(client["calls"])}</span>'
        f'<span class="num muted">{client["calls"] / total * 100:.1f}%</span><span></span></div>'
        for client in clients
    )


def _observations(summary: dict[str, Any]) -> list[str]:
    """A few plain-language observations drawn from the totals."""
    history = summary.get("history") or []
    notes = []
    if len(history) >= TWO_WEEKS:
        last = sum(entry["calls"] for entry in history[-7:])
        before = sum(entry["calls"] for entry in history[-14:-7])
        if before:
            change = (last - before) / before * 100
            direction = "up" if change >= 0 else "down"
            notes.append(
                f"Calls over the last 7 days are {direction} {abs(change):.0f}% on the 7 days before."
            )
    if history:
        busiest = max(history, key=lambda entry: entry["calls"])
        if busiest["calls"]:
            notes.append(
                f"The busiest day so far was {_month_day(busiest['date'])} "
                f"{busiest['date'][:4]}, with {_number(busiest['calls'])} calls."
            )
    tools = summary.get("top_tools") or []
    total = summary.get("total_calls") or 0
    if tools and total:
        notes.append(
            f"<code>{html.escape(str(tools[0]['tool']))}</code> answers "
            f"{tools[0]['calls'] / total * 100:.0f}% of all calls."
        )
    if summary.get("median_calls_per_user"):
        notes.append(
            f"Half of the users made at least {_number(summary['median_calls_per_user'])} calls; "
            f"the average is {_number(summary['average_calls_per_user'])}, pulled up by a few heavy users."
        )
    if summary.get("new_users_last_7_days"):
        notes.append(
            f"{summary['new_users_last_7_days']} new users joined in the last 7 days."
        )
    return notes


def render(summary: dict[str, Any]) -> str:
    """
    Render the usage totals as an HTML dashboard.

    Args:
        summary (dict[str, Any]): The totals as returned by ``Analytics.summary``.

    Returns:
        str: The page.
    """
    history = summary.get("history") or []
    total = summary.get("total_calls") or 0
    success = summary.get("success_rate")
    seconds = summary.get("average_seconds")
    since = summary.get("since")
    cards = [
        ("Total calls", _number(total)),
        ("Users", _number(summary.get("unique_users") or 0)),
        ("Calls, last 7 days", _number(summary.get("calls_last_7_days") or 0)),
        ("New users, last 7 days", _number(summary.get("new_users_last_7_days") or 0)),
        ("Success rate", f"{success * 100:.1f}%" if success is not None else "–"),
        ("Avg. response", f"{seconds:.2f}s" if seconds is not None else "–"),
    ]
    card_html = "".join(
        f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div></div>'
        for label, value in cards
    )
    notes = "".join(f"<li>{note}</li>" for note in _observations(summary))
    since_text = f" since {_month_day(since)} {since[:4]}" if since else ""
    clients_from = summary.get("calls_per_client_since")
    # The apps are counted from a later day than the rest.
    clients_since = (
        f' <span class="muted">since {_month_day(clients_from)} {clients_from[:4]}</span>'
        if clients_from
        else ""
    )
    charts = ""
    if history:
        charts = (
            f'<section><h2>Daily calls <span class="muted">{since_text.strip()}</span></h2>'
            f'<p class="legend"><i style="background:rgba(56,189,248,0.6)"></i>Calls '
            '<i style="background:#fbbf24"></i>7-day average</p>'
            f"{_calls_chart(history)}</section>\n"
            f"<section><h2>Users over time</h2>{_users_chart(history)}</section>\n"
        )
    tools = _tools_table(summary.get("top_tools") or [], total or 1)
    apps = _clients_table(summary.get("calls_per_client") or [])
    body = (
        "<main>\n<h1>Usage</h1>\n"
        '<p class="sub">Calls to the hosted server, counted without arguments or other user input; '
        "users are counted by a one-way hash of their key, and no per-user figures are published. "
        "Refreshes every five minutes. The same figures come as JSON with "
        f"<code>curl {html.escape(STATS_URL)}</code>.</p>\n"
        f'<div class="cards">{card_html}</div>\n'
        + (f'<div class="notes"><ul>{notes}</ul></div>\n' if notes else "")
        + charts
        + f"<section><h2>Calls per tool</h2>{tools}</section>\n"
        + f"<section><h2>Calls per app{clients_since}</h2>{apps}</section>\n"
        + "</main>"
    )
    return (
        framed_page(
            "Usage &middot; Finance Toolkit MCP",
            "Usage of the hosted Finance Toolkit MCP server.",
            PAGE_STYLE,
            body,
            extra_head='<meta http-equiv="refresh" content="300">\n',
        )
        + "</body>\n</html>\n"
    )
